//! Every spelling of the DSML calls wrapper that is taken out of a whole reply is taken out of a streamed one too.

use gb_server::tools::{ToolSchemas, ToolSplitter, DSML_TOOL_SYNTAX};
use serde_json::{json, Value};

fn read(reply: &str, step: usize) -> (String, Vec<Value>) {
    let schemas = ToolSchemas::from_request(&json!({"tools": [{"type": "function", "function": {"name": "read", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}}}}]}))
    .unwrap();
    let mut split = ToolSplitter::with_syntax(schemas, DSML_TOOL_SYNTAX);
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
fn the_wrapper_never_reaches_the_text_however_the_reply_is_chunked() {
    for name in [
        "｜DSML｜ calls",
        "｜DSML｜calls",
        "｜DSML｜ tool_calls",
        "｜DSML｜tool_calls",
        "｜DSML｜ function_calls",
        "｜DSML｜function_calls",
        "function_calls",
        "tool calls",
    ] {
        let reply = format!(
            "Hi.\n\n<{name}>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.md</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n</{name}>"
        );
        for step in [1, 2, 3, 7, reply.len()] {
            assert_eq!(read(&reply, step), ("Hi.".to_string(), vec![json!({"path": "a.md"})]), "{name} step {step}");
        }
    }
}

#[test]
fn text_that_only_begins_like_a_wrapper_is_not_lost() {
    for reply in ["a <function_call x", "a <toolbox> b", "a </fun> b", "a < b"] {
        for step in [1, 3, reply.len()] {
            assert_eq!(read(reply, step), (reply.to_string(), vec![]), "{reply} step {step}");
        }
    }
}
