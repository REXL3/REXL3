//! A forced `tool_choice` on a model whose calls are control tokens and that writes its own reasoning block (the `mistral_v15` format), over
//! HTTP: the reply may reason first, its calls are the model's own (`[TOOL_CALLS]name[ARGS]{...}`), and nothing else is written, drafted as
//! serial. These run in CI without a pack: a small tokenizer file and an engine that emits a script.

mod common;
#[path = "common/scripted.rs"]
mod scripted;
#[path = "common/toy_tekken.rs"]
mod toy_tekken;

use common::http;
use scripted::{control, server, text, Script};
use serde_json::{json, Value};
use toy_tekken::bytes;

const THOUGHT: &str = "It is Paris.";

fn call(name: &str, args: &str) -> Script {
    [control("[TOOL_CALLS]"), text(name), control("[ARGS]"), text(args)].concat()
}

fn thought() -> Script {
    [control("[THINK]"), text(THOUGHT), control("[/THINK]")].concat()
}

fn tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "required": ["city"],
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}},
        {"type": "function", "function": {"name": "now"}}
    ])
}

/// The reply of a fresh server that would write `script`.
fn ask(script: &Script, extra: Value) -> Value {
    let mut b = json!({
        "model": "mock", "messages": [{"role": "user", "content": "Weather in Paris?"}], "max_tokens": 256, "temperature": 0,
        "tools": tools(), "tool_choice": "required",
    });
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    let (status, reply) = http(server(script.clone()).port, "POST", "/v1/chat/completions", Some(&b));
    assert_eq!(status, 200, "{reply}");
    serde_json::from_str(&reply).unwrap()
}

/// (reasoning, content, the calls as (name, arguments), finish reason).
fn parts(v: &Value) -> (String, Option<String>, Vec<(String, String)>, String) {
    let (c, s) = (&v["choices"][0], |v: &Value| v.as_str().unwrap_or_default().to_string());
    let calls = c["message"]["tool_calls"].as_array().cloned().unwrap_or_default();
    (
        s(&c["message"]["reasoning_content"]),
        c["message"]["content"].as_str().map(String::from),
        calls.iter().map(|c| (s(&c["function"]["name"]), s(&c["function"]["arguments"]))).collect(),
        s(&c["finish_reason"]),
    )
}

const PARIS: &str = "{\"city\": \"Paris\", \"days\": 3}";

fn weather() -> (String, String) {
    ("weather".into(), PARIS.into())
}

#[test]
fn a_forced_reply_may_reason_and_then_calls() {
    let script = [thought(), call("weather", PARIS), call("now", "{}")].concat();
    let want = (THOUGHT.to_string(), None, vec![weather(), ("now".into(), "{}".into())], "tool_calls".to_string());
    assert_eq!(parts(&ask(&script, json!({}))), want);
    assert_eq!(parts(&ask(&script, json!({"draft": false}))), want, "drafted != serial");
    let one = parts(&ask(&script, json!({"parallel_tool_calls": false})));
    assert_eq!(one, (THOUGHT.to_string(), None, vec![weather()], "tool_calls".to_string()));
}

/// `script` with these characters as the model's first choice at their positions.
fn preferring(mut script: Script, first: &[(usize, &str)]) -> Script {
    for (at, t) in first {
        script[*at].insert(0, bytes(t)[0]);
    }
    script
}

#[test]
fn a_forced_reply_is_held_to_its_calls() {
    // the model would rather write prose than a call, name another function, and end before its required argument
    let open = "weather".len() + 2;
    let script = preferring(call("weather", PARIS), &[(0, "S"), (1, "x"), (open + 1, "}")]);
    for extra in [json!({}), json!({"draft": false})] {
        assert_eq!(parts(&ask(&script, extra)), (String::new(), None, vec![weather()], "tool_calls".to_string()));
    }
    // the function that is named is the one that is called, whichever the model would call
    let named = json!({"tool_choice": {"type": "function", "function": {"name": "now"}}});
    let script: Script = call("now", "{}").into_iter().zip(call("wea", "{\"")).map(|(a, b)| [b, a].concat()).collect();
    assert_eq!(parts(&ask(&script, named)), (String::new(), None, vec![("now".into(), "{}".into())], "tool_calls".to_string()));
}

#[test]
fn a_forced_reply_that_is_cut_shows_no_text() {
    let script = [thought(), call("weather", PARIS)].concat();
    let cut = |n: usize| parts(&ask(&script, json!({"max_tokens": n})));
    // no call was completed, so the content is empty, as in every reply without one
    let empty = Some(String::new());
    assert_eq!(cut(5), (THOUGHT[..4].to_string(), empty.clone(), vec![], "length".to_string()), "inside its reasoning");
    assert_eq!(cut(THOUGHT.len() + 14), (THOUGHT.to_string(), empty, vec![], "length".to_string()), "inside its call");
}

#[test]
fn a_forced_reply_asked_for_as_raw_text_is_the_text_of_the_call() {
    // with `skip_special_tokens: false` the markers are text and no call is read, as with `auto`: the text is returned, not dropped
    // (and the model's own block is refused: there is no reasoning field to put it in)
    let mut script = [thought(), call("weather", PARIS)].concat();
    for (at, row) in call("now", "{}").into_iter().enumerate() {
        script[at].extend(row);
    }
    let named = json!({"type": "function", "function": {"name": "now"}});
    let (reasoning, content, calls, _) = parts(&ask(&script, json!({"skip_special_tokens": false, "tool_choice": named})));
    let content = content.unwrap();
    assert_eq!((reasoning.as_str(), calls.len()), ("", 0));
    assert_eq!(content.trim_end_matches("</s>"), "[TOOL_CALLS]now[ARGS]{}");
}

#[test]
fn the_forms_are_advertised() {
    let (status, text) = http(server(call("now", "{}")).port, "GET", "/v1/models", None);
    assert_eq!(status, 200);
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["data"][0]["tool_choice"], json!(["auto", "none", "required", "function"]));
}
