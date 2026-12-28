//! A profile's per-mode sampling defaults (`--sampling-defaults`) over HTTP on the CPU mock, with the Qwen3.8 chat template (thinking
//! on with `enable_thinking: true`, off by the server's default): a chat reply takes the defaults of its mode for every field its request
//! leaves out, a request's own value (an explicit neutral one included) wins, plain completions take none of them, `/v1/models` reports
//! what applies, and a profile whose defaults set a penalty refuses to boot on a runtime that cannot apply penalties.

mod common;

use common::{http, start, Opts, Server};
use gb_engine::mock::MockOptions;
use gb_server::api::ModeDefaults;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

/// The Qwen fixture with an end-of-turn id the mock never produces (a reply runs to its `max_tokens`) and the pack values 1.0 / 0.95 / 20.
fn qwen_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let src = common::qwen_fixture_dir();
        let dir = std::env::temp_dir().join(format!("rexl3-mock-qwen-defaults-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["tokenizer.json", "chat_template.jinja", "config.json"] {
            std::fs::copy(src.join(f), dir.join(f)).unwrap();
        }
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id": [100000], "temperature": 1.0, "top_p": 0.95, "top_k": 20}"#,
        )
        .unwrap();
        dir
    })
    .clone()
}

/// A card's two lines, with the thinking line set apart from the pack's values so that each mode's test can fail.
fn card() -> ModeDefaults {
    ModeDefaults::parse(
        &json!({
            "schema": "rexl3.sampling-defaults.v1",
            "source": {"repo": "Example/Card", "revision": "0123456789abcdef0123456789abcdef01234567", "quote": "test"},
            "thinking": {"temperature": 0.6, "repetition_penalty": 1.1},
            "non_thinking": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}
        })
        .to_string(),
    )
    .unwrap()
}

fn server(full_rows: bool, defaults: Option<ModeDefaults>) -> Server {
    start(Opts {
        dir: Some(qwen_dir()),
        mock: MockOptions { vocab: 4096, full_rows, ..Default::default() },
        sampling_defaults: defaults,
        ..Default::default()
    })
}

/// A sampled chat request (keyed: the same request is the same reply) with `extra` merged in; no sampling field unless `extra` has one.
fn body(thinking: bool, extra: Value) -> Value {
    // shorter than the 64 messages a reply may have waiting: the mock takes no time per token, so on a busy machine a longer reply can
    // fill that queue before it is read and end as a 503
    let mut b = json!({"model": "mock", "max_tokens": 48, "seed": 11, "return_token_ids": true,
        "messages": [{"role": "user", "content": "say it again and again"}],
        "chat_template_kwargs": {"enable_thinking": thinking}});
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

fn ids(s: &Server, b: Value) -> Vec<u64> {
    let (st, r) = http(s.port, "POST", "/v1/chat/completions", Some(&b));
    assert_eq!(st, 200, "{r}");
    let v: Value = serde_json::from_str(&r).unwrap();
    v["choices"][0]["token_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect()
}

#[test]
fn a_chat_reply_takes_its_modes_defaults_for_what_the_request_leaves_out() {
    // mutation: pass `None` as the reply mode in the chat handler (no profile default), or swap `thinking`/`non_thinking` in `for_reply`
    let with = server(true, Some(card()));
    let without = server(true, None);
    // thinking off: the card's non-thinking line
    let defaulted = ids(&with, body(false, json!({})));
    let explicit = ids(&without, body(false, json!({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})));
    assert_eq!(defaulted, explicit, "thinking off takes the non_thinking defaults");
    assert_ne!(defaulted, ids(&without, body(false, json!({}))), "the defaults changed nothing: the test would be vacuous");
    // thinking on: the card's thinking line, the pack's values for what it leaves out (top_p 0.95, top_k 20)
    let defaulted = ids(&with, body(true, json!({})));
    let explicit = ids(&without, body(true, json!({"temperature": 0.6, "repetition_penalty": 1.1})));
    assert_eq!(defaulted, explicit, "thinking on takes the thinking defaults");
    assert_ne!(defaulted, ids(&without, body(true, json!({}))), "the defaults changed nothing: the test would be vacuous");
}

#[test]
fn a_requests_own_values_win_an_explicit_neutral_one_included() {
    // mutation: let the profile default win over a request field (`m.temperature.or(f.temperature)`), or treat an explicit 0 as absent
    let with = server(true, Some(card()));
    let without = server(true, None);
    let own =
        json!({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0, "repetition_penalty": 1});
    assert_eq!(ids(&with, body(false, own.clone())), ids(&without, body(false, own.clone())));
    assert_eq!(ids(&with, body(true, own.clone())), ids(&without, body(true, own)));
    // one field sent, the others still from the mode: presence 0 sent, temperature 0.7 / top_p 0.8 from the card
    let mixed = ids(&with, body(false, json!({"presence_penalty": 0})));
    assert_eq!(mixed, ids(&without, body(false, json!({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 0}))));
}

#[test]
fn plain_completions_take_no_mode_defaults() {
    // mutation: resolve completions with a reply mode (`penalty_default(Some(false))` or `sampling(.., Some(false))`)
    let with = server(true, Some(card()));
    let without = server(true, None);
    let req = json!({"model": "mock", "prompt": "hello hello hello", "max_tokens": 32, "seed": 5});
    let text = |s: &Server| {
        let (st, r) = http(s.port, "POST", "/v1/completions", Some(&req));
        assert_eq!(st, 200, "{r}");
        serde_json::from_str::<Value>(&r).unwrap()["choices"][0]["text"].clone()
    };
    assert_eq!(text(&with), text(&without));
    // the text alone may not move under a small penalty: no penalised row may have been sampled at all
    let (_, metrics) = http(with.port, "GET", "/metrics", None);
    assert!(!metrics.contains("rexl3_penalty_rows_total"), "completions sampled a penalised row: {metrics}");
}

/// The Qwen fixture as a pack whose `generation_config.json` carries a card's single set of values: temperature 1.0, top_p 1.0, no
/// top-k cutoff (written 0) and min_p 0.005.
fn min_p_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let src = common::qwen_fixture_dir();
        let dir = std::env::temp_dir().join(format!("rexl3-mock-qwen-pack-min-p-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["tokenizer.json", "chat_template.jinja", "config.json"] {
            std::fs::copy(src.join(f), dir.join(f)).unwrap();
        }
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id": [100000], "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005}"#,
        )
        .unwrap();
        dir
    })
    .clone()
}

/// A pack's `generation_config.json` gives the default `min_p`, and its `top_k` of 0 is served as a request's 0 is: `/v1/models`
/// reports both for every reply kind, and a request that names no sampling field gets the reply of one that spells the same values out.
#[test]
fn a_packs_generation_config_sets_min_p_and_a_served_top_k() {
    // mutation: leave `min_p` at 0.0 in `GenDefaults::sampling`, or take the file's `top_k` unserved in `from_generation_config`
    let s = start(Opts {
        dir: Some(min_p_dir()),
        mock: MockOptions { vocab: 4096, full_rows: true, ..Default::default() },
        ..Default::default()
    });
    let (st, b) = http(s.port, "GET", "/v1/models", None);
    assert_eq!(st, 200, "{b}");
    let d = serde_json::from_str::<Value>(&b).unwrap()["data"][0]["sampling_defaults"].clone();
    for kind in ["thinking", "non_thinking", "completions"] {
        assert_eq!(d[kind]["min_p"], json!(0.005), "{kind}: {d}");
        assert_eq!(d[kind]["top_k"], json!(gb_server::api::TOP_K_CAP), "{kind}: {d}");
        assert_eq!((d[kind]["temperature"].clone(), d[kind]["top_p"].clone()), (json!(1.0), json!(1.0)), "{kind}: {d}");
    }
    for thinking in [false, true] {
        let silent = ids(&s, body(thinking, json!({})));
        let spelled = ids(&s, body(thinking, json!({"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005})));
        assert_eq!(silent, spelled, "thinking {thinking}: the pack's values are the defaults");
        assert_eq!(silent.len(), 48);
    }
}

#[test]
fn the_models_list_reports_the_defaults_that_apply_and_their_source() {
    let with = server(true, Some(card()));
    let (st, b) = http(with.port, "GET", "/v1/models", None);
    assert_eq!(st, 200, "{b}");
    let d = serde_json::from_str::<Value>(&b).unwrap()["data"][0]["sampling_defaults"].clone();
    assert_eq!(d["non_thinking"]["temperature"], json!(0.7), "{d}");
    assert_eq!(d["non_thinking"]["top_p"], json!(0.8), "{d}");
    assert_eq!(d["non_thinking"]["presence_penalty"], json!(1.5), "{d}");
    assert_eq!(d["thinking"]["temperature"], json!(0.6), "{d}");
    assert_eq!(d["thinking"]["top_p"], json!(0.95), "the pack fills what the card leaves out: {d}");
    assert_eq!(d["thinking"]["repetition_penalty"], json!(1.1), "{d}");
    assert_eq!(d["completions"]["temperature"], json!(1.0), "{d}");
    assert_eq!(d["completions"]["presence_penalty"], json!(0.0), "{d}");
    assert_eq!(d["source"]["repo"], json!("Example/Card"), "{d}");
    let without = server(true, None);
    let (_, b) = http(without.port, "GET", "/v1/models", None);
    let d = serde_json::from_str::<Value>(&b).unwrap()["data"][0]["sampling_defaults"].clone();
    assert_eq!((d["source"].clone(), d["non_thinking"]["temperature"].clone()), (Value::Null, json!(1.0)), "{d}");
}

#[test]
fn a_penalty_default_refuses_the_boot_on_a_runtime_without_penalties() {
    // mutation: drop the `require_penalties` check from the engine thread's boot
    let s = start(Opts {
        dir: Some(qwen_dir()),
        mock: MockOptions { vocab: 4096, full_rows: false, ..Default::default() },
        sampling_defaults: Some(card()),
        boot_may_fail: true,
        ..Default::default()
    });
    s.wait(Duration::from_secs(30), "the boot refusal", |s| !s.fatal.lock().unwrap().is_empty());
    let f = s.fatal.lock().unwrap()[0].clone();
    assert!(f.boot_refused, "{f:?}");
    assert!(
        f.reason.contains("sets a sampling penalty default") && f.reason.contains("does not apply sampling penalties"),
        "{f:?}"
    );
    assert!(!s.state.handle.metrics.ready(), "a refused boot never turns ready");
    // defaults without a penalty boot on such a runtime and apply
    let mut neutral = card();
    neutral.thinking.repetition = None;
    neutral.non_thinking.presence = None;
    let s = server(false, Some(neutral));
    let without = server(false, None);
    assert_eq!(
        ids(&s, body(false, json!({}))),
        ids(&without, body(false, json!({"temperature": 0.7, "top_p": 0.8, "top_k": 20})))
    );
    assert!(s.fatal.lock().unwrap().is_empty());
}
