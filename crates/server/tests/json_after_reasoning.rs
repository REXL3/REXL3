//! `response_format` on a model that writes its own reasoning block, over HTTP: no prompt ends inside the block, so the reply's first token
//! decides whether it reasons. The reply may reason first (its reasoning goes to `reasoning_content`) and its content is the JSON alone,
//! drafted as serial, streamed as whole. These run in CI without a pack: a small tokenizer file and an engine that emits a script.

mod common;
#[path = "common/scripted.rs"]
mod scripted;
#[path = "common/toy_tekken.rs"]
mod toy_tekken;

use common::{http, sse};
use scripted::{control, server, text, Script};
use serde_json::{json, Value};
use toy_tekken::{bytes, id};

const JSON: &str = "{\"ok\": true}";
const THOUGHT: &str = "The answer is true.";

fn reasoned() -> Script {
    [control("[THINK]"), text(THOUGHT), control("[/THINK]"), text(JSON)].concat()
}

fn body(extra: Value) -> Value {
    let mut b = json!({
        "model": "mock", "messages": [{"role": "user", "content": "Is it so?"}], "max_tokens": 256, "temperature": 0,
        "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {
            "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false}}},
    });
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

/// The reply to a fresh server that emits `script`: (reasoning, content, finish reason, reasoning tokens, completion tokens).
fn ask(script: &Script, extra: Value) -> (String, String, String, u64, u64) {
    let s = server(script.clone());
    let (status, reply) = http(s.port, "POST", "/v1/chat/completions", Some(&body(extra)));
    assert_eq!(status, 200, "{reply}");
    let v: Value = serde_json::from_str(&reply).unwrap();
    let (c, u) = (&v["choices"][0], &v["usage"]);
    let text = |k: &str| c["message"][k].as_str().unwrap_or_default().to_string();
    let count = |v: &Value| v.as_u64().unwrap_or_else(|| panic!("{reply}"));
    (
        text("reasoning_content"),
        text("content"),
        c["finish_reason"].as_str().unwrap_or_default().into(),
        count(&u["completion_tokens_details"]["reasoning_tokens"]),
        count(&u["completion_tokens"]),
    )
}

#[test]
fn a_json_reply_may_reason_first() {
    let script = reasoned();
    let thought = THOUGHT.len() as u64 + 2; // with the block's two markers
    let want = (THOUGHT.to_string(), JSON.to_string(), "stop".to_string(), thought, script.len() as u64 + 1);
    assert_eq!(ask(&script, json!({})), want);
    assert_eq!(ask(&script, json!({"draft": false})), want, "drafted != serial");
    assert_eq!(ask(&script, json!({"response_format": {"type": "json_object"}})), want);

    let s = server(script);
    let (status, reply) = http(s.port, "POST", "/v1/chat/completions", Some(&body(json!({"stream": true}))));
    assert_eq!(status, 200, "{reply}");
    let (drafted, accepted) = (s.metric(|m| &m.drafted), s.metric(|m| &m.accepted));
    assert!(
        0 < accepted && accepted < drafted,
        "{accepted} of {drafted} drafts accepted: nothing was drafted, or nothing refused"
    );
    let joined = |k: &str| -> String {
        sse(&reply).iter().filter_map(|c| c["choices"][0]["delta"][k].as_str().map(String::from)).collect()
    };
    assert_eq!((joined("reasoning_content"), joined("content")), (THOUGHT.to_string(), JSON.to_string()));
}

#[test]
fn a_json_reply_that_does_not_reason_is_held_to_the_json() {
    // the model would rather write prose, then open a block in the middle of its answer: neither is allowed
    let mut script = text(JSON);
    script[0].insert(0, u32::from(b'S') + toy_tekken::SPECIALS.len() as u32);
    script[1].insert(0, id("[THINK]"));
    for extra in [json!({}), json!({"draft": false})] {
        let (reasoning, content, finish, thought, _) = ask(&script, extra);
        assert_eq!((reasoning.as_str(), content.as_str(), finish.as_str(), thought), ("", JSON, "stop", 0));
    }
}

#[test]
fn nothing_from_the_reasoning_reaches_the_answer() {
    // a call inside the block ends it for the reply's reader, and a second block would put more free text after the first: both are the
    // model's first choice here, and neither is written
    let mut script = reasoned();
    script[3].insert(0, id("[TOOL_CALLS]"));
    script[THOUGHT.len() + 2].insert(0, id("[THINK]"));
    for extra in [json!({}), json!({"draft": false})] {
        let (reasoning, content, finish, ..) = ask(&script, extra);
        assert_eq!((reasoning.as_str(), content.as_str(), finish.as_str()), (THOUGHT, JSON, "stop"));
    }
}

#[test]
fn a_reply_asked_for_as_raw_text_is_the_json_alone() {
    // with `skip_special_tokens: false` there is no reasoning field to put a block in: the model's opening is refused
    let mut script = reasoned();
    for (at, b) in bytes(JSON).into_iter().enumerate() {
        script[at].push(b);
    }
    let (reasoning, content, finish, ..) = ask(&script, json!({"skip_special_tokens": false}));
    assert!(reasoning.is_empty(), "{reasoning}");
    assert_eq!((content.trim_end_matches("</s>"), finish.as_str()), (JSON, "stop"));
}

#[test]
fn a_reply_cut_inside_its_reasoning_has_no_answer_and_says_so() {
    let (reasoning, content, finish, ..) = ask(&reasoned(), json!({"max_tokens": 9}));
    assert_eq!((reasoning.as_str(), content.as_str(), finish.as_str()), (&THOUGHT[..8], "", "length"));
}

#[test]
fn a_prompt_format_with_a_place_for_the_schema_names_it_there_alone() {
    let s = server(reasoned());
    let render = |extra: Value| -> Vec<u32> {
        let (status, reply) = http(s.port, "POST", "/v1/chat/completions/render", Some(&body(extra)));
        assert_eq!(status, 200, "{reply}");
        let v: Value = serde_json::from_str(&reply).unwrap();
        v["token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
    };
    let (told, plain) = (render(json!({})), render(json!({"response_format": null})));
    // the prompts differ in the model settings before the first message, not in the message or after it
    let message = |ids: &[u32]| ids[ids.iter().position(|&t| t == id("[INST]")).unwrap()..].to_vec();
    assert_eq!(message(&told), message(&plain));
    assert!(told.len() > plain.len() + 100, "{} against {} tokens: the settings name the schema", told.len(), plain.len());
}
