//! A replayed call of a function without parameters may carry `"arguments": ""`: it reads as no arguments.

use gb_server::budget::Limits;
use gb_server::field_policy::validate_chat;
use gb_server::tools::normalize_messages;
use serde_json::{json, Value};

fn history(arguments: Value) -> Value {
    json!([
        {"role": "user", "content": "What time is it?"},
        {"role": "assistant", "content": null, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "now", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "12:00"}
    ])
}

#[test]
fn blank_arguments_are_accepted_and_render_as_an_empty_object() {
    for blank in ["", " ", "\n"] {
        let mut messages = history(json!(blank));
        validate_chat(&json!({"messages": messages}), &Limits::default()).unwrap_or_else(|e| panic!("{blank:?}: {}", e.message));
        normalize_messages(&mut messages).unwrap();
        assert_eq!(messages[1]["tool_calls"][0]["function"]["arguments"], json!({}), "{blank:?}");
    }
}

#[test]
fn arguments_that_are_no_object_are_still_refused() {
    for bad in [json!("not json"), json!("[1]"), json!("{"), json!("null"), json!(1), Value::Null] {
        assert!(validate_chat(&json!({"messages": history(bad.clone())}), &Limits::default()).is_err(), "{bad}");
    }
}
