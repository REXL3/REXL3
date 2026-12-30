//! The line that tells the model about the schema of its reply (`format_line`), over HTTP on the CPU mock: it stands at the end of the
//! conversation, the prompt preview shows it and `usage` counts it, and the conversation's next turn finds as much of the prompt in the
//! cache as it would without it.

mod common;

use common::{chat_body, http, qwen_fixture_dir, start, Opts, Server};
use gb_engine::mock::MockOptions;
use serde_json::{json, Value};

fn server() -> Server {
    start(Opts {
        dir: Some(qwen_fixture_dir()),
        mock: MockOptions { vocab: 4096, prefix_cache: 16, ..Default::default() },
        ..Default::default()
    })
}

fn post(s: &Server, path: &str, body: &Value) -> Value {
    let (status, text) = http(s.port, "POST", path, Some(body));
    assert_eq!(status, 200, "{body}: {text}");
    serde_json::from_str(&text).unwrap()
}

/// The token ids of the prompt a request gets.
fn prompt(s: &Server, body: &Value) -> Vec<u64> {
    let r = post(s, "/v1/chat/completions/render", body);
    r["token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap()).collect()
}

/// A response format whose schema has `n` properties with choices, well over a hundred tokens from a few on.
fn format(n: usize) -> Value {
    let properties: serde_json::Map<String, Value> =
        (0..n).map(|i| (format!("field_{i}"), json!({"type": "string", "enum": ["low", "middle", "high"]}))).collect();
    let schema = json!({"type": "object", "properties": properties, "additionalProperties": false});
    json!({"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}})
}

fn user(content: Value) -> Value {
    json!({"role": "user", "content": content})
}

#[test]
fn the_prompt_ends_with_a_line_that_names_the_schema() {
    let s = server();
    let schema = r#"{"type": "object", "properties": {"field_0": {"type": "string", "enum": ["low", "middle", "high"]}}, "additionalProperties": false}"#;
    let line = format!("Reply only with JSON that fits this schema: {schema}");
    let text = |t: &str| json!({"type": "text", "text": t});
    let talk = [user(json!("How warm is it?")), json!({"role": "assistant", "content": "Warm."})];
    for (sent, typed) in [
        (vec![user(json!("How warm is it?"))], vec![user(json!(format!("How warm is it?\n\n{line}")))]),
        (
            vec![user(json!([text("How warm"), text(" is it?")]))],
            vec![user(json!([text("How warm"), text(&format!(" is it?\n\n{line}"))]))],
        ),
        (talk.to_vec(), [&talk[..], &[user(json!(line))]].concat()),
    ] {
        let body = |messages: &[Value], more: Value| {
            let mut b = chat_body(more);
            b["messages"] = json!(messages);
            b
        };
        let plain = prompt(&s, &body(&sent, json!({})));
        let told = prompt(&s, &body(&sent, json!({"response_format": format(1)})));
        assert_eq!(told, prompt(&s, &body(&typed, json!({}))), "{sent:?}");
        assert!(told.len() > plain.len() + 20, "{sent:?}");
        // what holds no schema leaves the prompt as it was sent
        for none in [json!({"type": "text"}), json!({"type": "json_object"}), Value::Null] {
            assert_eq!(prompt(&s, &body(&sent, json!({"response_format": none}))), plain, "{sent:?} {none}");
        }
        // the reply is given to that prompt
        let reply = post(&s, "/v1/chat/completions", &body(&sent, json!({"response_format": format(1), "max_tokens": 40})));
        assert_eq!(reply["usage"]["prompt_tokens"], told.len(), "{reply}");
    }
}

#[test]
fn the_next_turn_finds_the_conversation_in_the_cache_whatever_schema_it_asks_for() {
    let s = server();
    // each talk starts with its own long text, so that it can only find its own first turn
    let turns = |name: &str, first: Value, second: Value| -> (u64, u64) {
        let text: String = (0..120).map(|i| format!("{name} {i}. ")).collect();
        let ask = |messages: Value, format: Value| {
            let body = chat_body(json!({"messages": messages, "response_format": format, "max_tokens": 60}));
            let usage = post(&s, "/v1/chat/completions", &body)["usage"].clone();
            (usage["prompt_tokens"].as_u64().unwrap(), usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap())
        };
        let (_, cold) = ask(json!([user(json!(text))]), first);
        assert_eq!(cold, 0, "{name}");
        ask(json!([user(json!(text)), {"role": "assistant", "content": "{}"}, user(json!("And now?"))]), second)
    };
    let (total, without) = turns("alpha", Value::Null, Value::Null);
    assert!(without > total / 2, "{without} of {total}: the talk without a schema is found");
    for (name, first, second) in [
        ("bravo", format(12), format(12)),
        ("gamma", format(12), format(3)),
        ("delta", format(12), Value::Null),
        ("omega", Value::Null, format(12)),
    ] {
        let (_, found) = turns(name, first, second);
        assert!(found + 16 >= without && found <= without, "{name}: {found} tokens found, {without} without a schema");
    }
}
