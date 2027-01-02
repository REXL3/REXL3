//! Text inside a DSML argument reaches the client as the model wrote it, also where it looks like another spelling of a DSML tag.

use gb_server::tools::{ToolSchemas, ToolSplitter, DSML_TOOL_SYNTAX};
use serde_json::{json, Value};

fn read(reply: &str, step: usize) -> (String, Vec<Value>) {
    let schemas = ToolSchemas::from_request(&json!({"tools": [{"type": "function", "function": {"name": "write", "parameters": {
        "type": "object", "properties": {"content": {"type": "string"}, "path": {"type": "string"}}}}}]}))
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
fn an_argument_that_mentions_other_tags_is_kept_as_written() {
    for content in [
        "a <tool name='x'>b</tool> c",
        "a </call> b",
        "a <function_calls> b </function_calls> c",
        "a </calls> b",
        "a <invoke name=\"x\">b</invoke> c",
        "a <tool calls> b </tool calls> c",
    ] {
        let reply = format!(
            "Hi.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"content\" string=\"true\">{content}\
             </｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.md</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        for step in [1, 7, reply.len()] {
            assert_eq!(
                read(&reply, step),
                ("Hi.".to_string(), vec![json!({"content": content, "path": "a.md"})]),
                "{content} step {step}"
            );
        }
    }
}

#[test]
fn a_call_written_with_the_other_tag_spellings_is_still_a_call() {
    let reply = "Hi.\n\n<｜DSML｜ calls>\n<invoke name=\"write\">\n<parameter name=\"path\" string=\"true\">a.md</parameter>\n</invoke>\n</｜DSML｜ calls>";
    for step in [1, 7, reply.len()] {
        assert_eq!(read(reply, step), ("Hi.".to_string(), vec![json!({"path": "a.md"})]), "step {step}");
    }
}

#[test]
fn a_calls_block_that_closes_inside_an_unfinished_call_still_ends_the_reply() {
    let reply = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.md</｜DSML｜ parameter>\n</｜DSML｜ calls>";
    for step in [1, 7, reply.len()] {
        assert_eq!(read(reply, step), (String::new(), vec![json!({"path": "a.md"})]), "step {step}");
    }
}

#[test]
fn a_call_after_text_that_mentions_a_parameter_tag_is_still_read() {
    let reply = "Use <｜DSML｜ parameter name=\"x\"> there.\n\n<｜DSML｜ calls>\n<invoke name=\"write\">\n<｜DSML｜parameter name=\"path\" \
                 string=\"true\">a <parameter b</｜DSML｜parameter>\n</invoke>\n</｜DSML｜ calls>";
    let (text, calls) = read(reply, reply.len());
    assert!(text.starts_with("Use <") && text.ends_with("there."), "{text}");
    assert_eq!(calls, [json!({"path": "a <parameter b"})]);
}

#[test]
fn a_value_left_open_still_ends_with_its_call() {
    let reply = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.md</｜DSML｜invoke>\n</｜DSML｜calls>";
    for step in [1, 7, reply.len()] {
        assert_eq!(read(reply, step), (String::new(), vec![json!({"path": "a.md"})]), "step {step}");
    }
}
