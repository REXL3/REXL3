//! A function-block argument may contain the text `</function>`: it ends at its own `</parameter>`.

use gb_server::tools::{ToolSchemas, ToolSplitter};
use serde_json::{json, Value};

/// The visible text and the arguments of every call, with the reply fed `step` characters at a time.
fn read(reply: &str, step: usize) -> (String, Vec<Value>) {
    let schemas = ToolSchemas::from_request(&json!({"tools": [{"type": "function", "function": {"name": "write", "parameters": {
        "type": "object", "properties": {"content": {"type": "string"}, "path": {"type": "string"}}}}}]}))
    .unwrap();
    let mut split = ToolSplitter::new(schemas);
    let (mut text, mut calls) = (String::new(), Vec::new());
    let chars: Vec<char> = reply.chars().collect();
    for piece in chars.chunks(step) {
        let (t, c) = split.push(&piece.iter().collect::<String>());
        text.push_str(&t);
        calls.extend(c);
    }
    let (t, c) = split.finish();
    text.push_str(&t);
    calls.extend(c);
    (text, calls.iter().map(|c| serde_json::from_str(&c.arguments).unwrap()).collect())
}

#[test]
fn a_value_holding_the_function_close_tag_is_kept_whole_and_so_is_the_next_parameter() {
    let content = "before </function> after\nsecond line";
    let reply = format!(
        "<tool_call>\n<function=write>\n<parameter=content>\n{content}\n</parameter>\n<parameter=path>\na.md\n</parameter>\n</function>\n</tool_call>"
    );
    for step in [1, 7, reply.len()] {
        assert_eq!(read(&reply, step), (String::new(), vec![json!({"content": content, "path": "a.md"})]), "step {step}");
    }
}

#[test]
fn a_value_without_its_closing_tag_still_ends_at_the_function_close_tag() {
    let reply = "<tool_call>\n<function=write>\n<parameter=content>\nhello\n</function>\n</tool_call>";
    assert_eq!(read(reply, 1), (String::new(), vec![json!({"content": "hello"})]));
}

#[test]
fn what_follows_the_function_close_tag_is_not_an_argument() {
    let reply = "<tool_call>\n<function=write>\n<parameter=path>\na.md\n</parameter>\n</function>\n<parameter=content>\nx\n</parameter>\n</tool_call>";
    assert_eq!(read(reply, 1), (String::new(), vec![json!({"path": "a.md"})]));
}
