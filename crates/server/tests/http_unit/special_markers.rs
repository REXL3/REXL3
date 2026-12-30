//! Unit test for `ReplyText` marker injection: a special-marked reasoning close and tool
//! open/close must still split when `skip_special_tokens=true` strips them to "".
//! Included from `http.rs` as a child module through a `path` attribute, so it reaches the private `ReplyText`.

use super::*;

#[test]
fn special_marked_reasoning_and_tool_tokens_still_split_when_skip_special_is_on() {
    let dir = std::env::temp_dir().join(format!("rexl3-special-split-tok-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fx = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mock_model/tokenizer.json");
    let mut tj: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fx).unwrap()).unwrap();
    let added = tj["added_tokens"].as_array_mut().unwrap();
    let base_id = added.iter().filter_map(|v| v["id"].as_u64()).max().unwrap_or(500) as u32 + 100;
    let close_think_id = base_id;
    let open_tool_id = base_id + 1;
    let close_tool_id = base_id + 2;
    for (id, content) in [(close_think_id, "</think>"), (open_tool_id, "<tool_call>"), (close_tool_id, "</tool_call>")] {
        added.push(serde_json::json!({
            "id": id, "content": content, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false, "special": true
        }));
    }
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_string(&tj).unwrap()).unwrap();
    let tok = Tok::from_dir(&dir).unwrap();
    // Verify skip_special=true actually strips our special marker tokens to empty string.
    assert_eq!(tok.decode(&[close_think_id], true), "");
    assert_eq!(tok.decode(&[open_tool_id], true), "");
    assert_eq!(tok.decode(&[close_tool_id], true), "");

    let mut ids = tok.encode("plan it").unwrap();
    ids.push(close_think_id);
    ids.extend(tok.encode("\n42").unwrap());
    ids.push(open_tool_id);
    ids.extend(tok.encode("\n<function=ping>\n<parameter=host>\nalpha\n</parameter>\n</function>\n").unwrap());
    ids.push(close_tool_id);

    let schemas = crate::tools::ToolSchemas::from_request(&serde_json::json!({
        "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {"host": {"type": "string"}}}}}]
    }))
    .unwrap();

    for round in [1, 2, 5, ids.len()] {
        let mut r = ReplyText {
            dec: StreamDecoder::new(true),
            split: ReasoningSplitter::with_close(true, "</think>"),
            thinking: ReasoningCount::new(true, Some(close_think_id)),
            stop: StopMatcher::new(Vec::new()),
            tools: Some(crate::tools::ToolSplitter::with_syntax(schemas.clone(), crate::tools::FUNCTION_BLOCK_TOOL_SYNTAX)),
            reader: None,
            calls_only: false,
            reasoning_close_marker: Some((close_think_id, "</think>".into())),
            tool_open_marker: Some((open_tool_id, "<tool_call>".into())),
            tool_close_marker: Some((close_tool_id, "</tool_call>".into())),
            calls: 0,
            tokens: 0,
            bytes: 0,
        };
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for m in ids.chunks(round) {
            let t = r.read(&tok, m).unwrap();
            reasoning.push_str(&t.reasoning);
            content.push_str(&t.content);
            calls.extend(t.calls);
        }
        let tail = r.finish(&tok);
        reasoning.push_str(&tail.reasoning);
        content.push_str(&tail.content);
        calls.extend(tail.calls);
        assert_eq!(reasoning, "plan it", "round={round}");
        assert_eq!(content, "42", "round={round}");
        assert_eq!(calls.len(), 1, "round={round}");
        assert_eq!(calls[0].name, "ping", "round={round}");
        assert_eq!(calls[0].arguments, "{\"host\":\"alpha\"}", "round={round}");
    }
}
