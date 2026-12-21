//! `prompt_logprobs` on /v1/completions, against the real Axum server over the mock backend (whose logits are a pure function
//! of the context, `gb_engine::mock::mock_logits`). The readout follows vLLM's prompt-logprobs convention: entry 0 is null (no
//! prefix to condition on), and entry `i` scores prompt token `i` from the logits after tokens `0..i`.
mod common;
use common::{http_timeout, start, Opts};
use gb_engine::mock::mock_logits;
use serde_json::{json, Value};
use std::time::Duration;

fn post(s: &common::Server, body: Value) -> common::Reply {
    http_timeout(s.port, "POST", "/v1/completions", Some(&body), Duration::from_secs(20))
}

fn readout(s: &common::Server, ids: &[u32], k: usize) -> Value {
    let r = post(s, json!({"model": "mock", "prompt": ids, "max_tokens": 1, "prompt_logprobs": k}));
    assert_eq!(r.status, 200, "{}", r.body);
    r.json()
}

// The test server's mock backend has its own vocabulary (`Opts::default()` sets one; `MockOptions::build` falls back to the
// tokenizer's when it is 0), so the expected rows use it; the prompt ids stay below the tokenizer's vocabulary.

/// The exact log-softmax of `token` under `row`, in f64.
fn log_softmax(row: &[f32], token: u32) -> f64 {
    let peak = row.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v as f64));
    let z: f64 = row.iter().map(|&v| (v as f64 - peak).exp()).sum();
    row[token as usize] as f64 - peak - z.ln()
}

fn argmax(row: &[f32]) -> u32 {
    (0..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b]).then(b.cmp(&a))).unwrap() as u32
}

#[test]
fn each_prompt_token_is_scored_from_the_logits_before_it() {
    let o = Opts::default();
    let mock = o.mock.vocab;
    let s = start(o);
    let vocab = if mock == 0 { s.state.tok.vocab } else { mock };
    let ids: Vec<u32> = (0..17u32).map(|i| (i * 97 + 13) % s.state.tok.vocab as u32).collect();
    let k = 4;
    let v = readout(&s, &ids, k);
    let entries = v["prompt_logprobs"].as_array().unwrap();
    let lp = &v["choices"][0]["logprobs"];
    assert_eq!(entries.len(), ids.len(), "one entry per prompt token");
    assert_eq!(lp["token_logprobs"].as_array().unwrap().len(), ids.len());
    assert!(entries[0]["logprob"].is_null() && entries[0]["token_id"].is_null() && lp["token_logprobs"][0].is_null());
    let mut outside_top_k = 0;
    for i in 1..ids.len() {
        let row = mock_logits(&ids[..i], vocab);
        let e = &entries[i];
        assert_eq!((&e["position"], &e["token_id"]), (&json!(i), &json!(ids[i])), "entry {i}");
        let want = log_softmax(&row, ids[i]);
        let got = e["logprob"].as_f64().unwrap();
        assert!((got - want).abs() < 1e-5, "entry {i}: logprob {got}, the row after tokens 0..{i} gives {want}");
        assert_eq!(lp["token_logprobs"][i], e["logprob"]);
        let top: Vec<u32> = e["top_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
        assert_eq!(top.len(), k);
        assert_eq!(top[0], argmax(&row), "entry {i}: the top ids are the row's after tokens 0..{i}");
        if !top.contains(&ids[i]) {
            outside_top_k += 1;
            assert!(
                got < e["top_logprobs"][k - 1].as_f64().unwrap(),
                "entry {i}: a token outside the top k has its own, lower value"
            );
        }
    }
    assert!(outside_top_k > 0, "the prompt exercises tokens outside the top {k}");
}

#[test]
fn appending_a_token_adds_one_entry_and_changes_none_before_it() {
    // the last logits row predicts past the prompt and is not part of the readout
    let o = Opts::default();
    let mock = o.mock.vocab;
    let s = start(o);
    let vocab = if mock == 0 { s.state.tok.vocab } else { mock };
    let ids: Vec<u32> = (0..9u32).map(|i| (i * 53 + 7) % s.state.tok.vocab as u32).collect();
    let short = readout(&s, &ids[..8], 3);
    let long = readout(&s, &ids, 3);
    let (a, b) = (short["prompt_logprobs"].as_array().unwrap(), long["prompt_logprobs"].as_array().unwrap());
    assert_eq!((a.len(), b.len()), (8, 9));
    assert_eq!(&b[..8], &a[..]);
    let want = log_softmax(&mock_logits(&ids[..8], vocab), ids[8]);
    assert!((b[8]["logprob"].as_f64().unwrap() - want).abs() < 1e-5);
}

/// `logprobs` and `top_logprobs` are the OpenAI names for the log-probabilities of GENERATED tokens, which this server does not
/// serve. Alone, they are refused by name with a pointer to `prompt_logprobs`: an OpenAI client that sets `logprobs: 5` must not get
/// an empty completion with a prompt readout in place of the text it asked for. With an explicit `prompt_logprobs` they are
/// tolerated (the readout's `k` is `prompt_logprobs`), and the neutral values change nothing.
#[test]
fn logprobs_without_an_explicit_prompt_logprobs_is_refused_by_name() {
    let s = start(Opts::default());
    let ids = [5u32, 6, 7, 8];
    for (field, v) in [("logprobs", json!(true)), ("logprobs", json!(1)), ("logprobs", json!(5)), ("top_logprobs", json!(3))] {
        let mut body = json!({"model": "mock", "prompt": ids, "max_tokens": 4});
        body[field] = v.clone();
        let r = post(&s, body);
        assert_eq!(r.status, 400, "{field}={v}: {}", r.body);
        let e = &r.json()["error"];
        assert_eq!(e["param"], field, "{field}={v}: {}", r.body);
        assert!(e["message"].as_str().unwrap().contains("prompt_logprobs"), "{field}={v}: {}", r.body);
    }
    // an explicit prompt_logprobs is the readout, whatever the OpenAI fields beside it say
    let r = post(
        &s,
        json!({"model": "mock", "prompt": ids, "max_tokens": 4, "prompt_logprobs": 2, "logprobs": true, "top_logprobs": 5}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let v = r.json();
    assert_eq!(v["prompt_logprobs"].as_array().unwrap().len(), ids.len());
    assert_eq!(v["prompt_logprobs"][1]["top_ids"].as_array().unwrap().len(), 2, "k is prompt_logprobs: {}", r.body);
    assert_eq!(v["prompt_logprobs"], readout(&s, &ids, 2)["prompt_logprobs"]);
    // the neutral values are a plain completion: text is generated, no readout
    for neutral in [json!({"logprobs": false}), json!({"logprobs": 0}), json!({"logprobs": null}), json!({"top_logprobs": 0})] {
        let mut body = json!({"model": "mock", "prompt": ids, "max_tokens": 4, "temperature": 0.0});
        body.as_object_mut().unwrap().extend(neutral.as_object().unwrap().clone());
        let r = post(&s, body);
        assert_eq!(r.status, 200, "{neutral}: {}", r.body);
        let v = r.json();
        assert!(v.get("prompt_logprobs").is_none(), "{neutral}: {}", r.body);
        assert!(v["usage"]["completion_tokens"].as_u64().unwrap() > 0, "{neutral}: {}", r.body);
    }
    // `false` is neutral for the OpenAI fields but not for `prompt_logprobs`, which takes a count and keeps refusing it
    let r = post(&s, json!({"model": "mock", "prompt": ids, "max_tokens": 4, "prompt_logprobs": false}));
    assert_eq!(r.status, 400, "prompt_logprobs=false: {}", r.body);
    assert_eq!(r.json()["error"]["param"], "prompt_logprobs", "{}", r.body);
}

/// A model family whose engine reads out only the prompt's last row answers `prompt_logprobs` with a 400 that names it, not a
/// 500 after scoring the whole prompt; its plain completions are unaffected.
#[test]
fn a_family_without_the_full_readout_refuses_prompt_logprobs_with_a_400() {
    let mut o = Opts::default();
    o.mock.last_row_only = true;
    let s = start(o);
    for ask in [json!({"prompt_logprobs": 1}), json!({"prompt_logprobs": 2, "logprobs": true})] {
        let mut body = json!({"model": "mock", "prompt": [5, 6, 7, 8], "max_tokens": 1});
        body.as_object_mut().unwrap().extend(ask.as_object().unwrap().clone());
        let r = post(&s, body);
        assert_eq!(r.status, 400, "{ask}: {}", r.body);
        assert!(r.body.contains("prompt_logprobs") && r.body.contains("not supported"), "{ask}: {}", r.body);
    }
    let r = post(&s, json!({"model": "mock", "prompt": [5, 6, 7, 8], "max_tokens": 2}));
    assert_eq!(r.status, 200, "{}", r.body);
}

/// A build whose prefill chunk is below one readout tile refuses `prompt_logprobs` (and what requests it) by name: the 400 names
/// `--prefill-chunk`, not a generic family refusal. Its plain completions are unaffected.
#[test]
fn a_build_below_one_readout_tile_refuses_prompt_logprobs_by_name() {
    let mut o = Opts::default();
    o.mock.small_chunk_readout = true;
    let s = start(o);
    for ask in [
        json!({"prompt_logprobs": 1}),
        // beside an explicit `prompt_logprobs`, the OpenAI names are accepted and change nothing (main's contract)
        json!({"prompt_logprobs": 2, "logprobs": true}),
        json!({"prompt_logprobs": 2, "top_logprobs": 2}),
    ] {
        let mut body = json!({"model": "mock", "prompt": [5, 6, 7, 8], "max_tokens": 1});
        body.as_object_mut().unwrap().extend(ask.as_object().unwrap().clone());
        let r = post(&s, body);
        assert_eq!(r.status, 400, "{ask}: {}", r.body);
        assert!(r.body.contains("--prefill-chunk 64") && r.body.contains("refused"), "{ask}: {}", r.body);
    }
    let r = post(&s, json!({"model": "mock", "prompt": [5, 6, 7, 8], "max_tokens": 2}));
    assert_eq!(r.status, 200, "{}", r.body);
}

/// A backend that answers the readout in the compact form (each row reduced to its normaliser, its next token's logit and its
/// top logits) gives the same response: the same shape, tokens, ids and order as the full-row form, the values to f32 rounding.
/// One that serves the readout only still answers it, and its plain completions are unaffected.
#[test]
fn the_compact_form_of_the_readout_gives_the_same_response_shape() {
    let ids: Vec<u32> = (0..17u32).map(|i| (i * 97 + 13) % 256).collect();
    let k = 4;
    let full = readout(&start(Opts::default()), &ids, k);
    for readout_only in [false, true] {
        let mut o = Opts::default();
        o.mock.compact_rows = true;
        o.mock.readout_only = readout_only;
        let s = start(o);
        let v = readout(&s, &ids, k);
        let near = |a: &Value, b: &Value| (a.as_f64().unwrap() - b.as_f64().unwrap()).abs() < 1e-5;
        let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(&v), keys(&full));
        assert_eq!(keys(&v["choices"][0]), keys(&full["choices"][0]));
        let (lp, flp) = (&v["choices"][0]["logprobs"], &full["choices"][0]["logprobs"]);
        assert_eq!(keys(lp), keys(flp));
        for key in ["tokens", "token_ids", "text_offset"] {
            assert_eq!(lp[key], flp[key], "{key}");
        }
        assert_eq!(v["usage"], full["usage"]);
        let (e, f) = (v["prompt_logprobs"].as_array().unwrap(), full["prompt_logprobs"].as_array().unwrap());
        assert_eq!((e.len(), &e[0]), (ids.len(), &f[0]));
        for i in 1..ids.len() {
            assert_eq!(keys(&e[i]), keys(&f[i]), "entry {i}");
            assert_eq!(
                (&e[i]["position"], &e[i]["token_id"], &e[i]["top_ids"]),
                (&f[i]["position"], &f[i]["token_id"], &f[i]["top_ids"])
            );
            assert!(near(&e[i]["logprob"], &f[i]["logprob"]) && near(&lp["token_logprobs"][i], &flp["token_logprobs"][i]));
            for j in 0..k {
                assert!(near(&e[i]["top_logprobs"][j], &f[i]["top_logprobs"][j]), "entry {i} top {j}");
            }
            assert_eq!(keys(&lp["top_logprobs"][i]), keys(&flp["top_logprobs"][i]), "entry {i}");
        }
        assert_eq!(readout(&s, &ids, k)["prompt_logprobs"], v["prompt_logprobs"], "a repeat is identical");
        let r = post(&s, json!({"model": "mock", "prompt": [5, 6, 7, 8], "max_tokens": 2}));
        assert_eq!(r.status, 200, "{}", r.body);
    }
}
