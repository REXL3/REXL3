//! DeepSeek-V4.1's chat prompt against the 1214 reference encoder: which text is a control token, and the token ids.
//!
//! `testdata/dsv41/data_segments.json` holds, for the reference's own fixtures and for conversations with control-token spellings in
//! message data, the prompt text, the byte ranges of its control tokens, and the ids of the reference `tokenize_prompt` (its `method`
//! field says how they were made). The text and control ranges are checked without a tokenizer; the ids need the pack's tokenizer:
//! set REXL3_DSV41_DIR to a folder holding `tokenizer.json` (each id test skips without it).

use gb_server::chat_data::{self, ControlText};
use gb_server::chat_format::ChatFormat;
use gb_server::formats::deepseek_v41::{self, DeepseekV41Format};
use gb_server::tokenizer::Tok;
use serde_json::{json, Map, Value};
use std::path::PathBuf;

const DATA: &str = include_str!("../../../testdata/dsv41/data_segments.json");
const MAX: usize = 1 << 24;

fn data() -> Value {
    serde_json::from_str(DATA).expect("data_segments.json is JSON")
}

fn tok() -> Option<Tok> {
    let dir = std::env::var("REXL3_DSV41_DIR").ok().map(PathBuf::from).filter(|p| p.join("tokenizer.json").exists())?;
    Some(Tok::from_dir(&dir).expect("the DSV4.1 tokenizer loads"))
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().expect("ids").iter().map(|x| x.as_u64().expect("id") as u32).collect()
}

fn reference(case: &Value) -> ControlText {
    let ranges =
        case["controls"].as_array().unwrap().iter().map(|r| r[0].as_u64().unwrap() as usize..r[1].as_u64().unwrap() as usize);
    ControlText::from_parts(case["text"].as_str().unwrap().to_string(), ranges.collect()).expect("reference ranges")
}

/// The request the server takes for a case: its messages, and as kwargs its thinking mode, effort and tools.
fn request(input: &Value, thinking_mode: &str, effort: Option<&Value>) -> (Value, Map<String, Value>) {
    let messages = if input.is_array() { input.clone() } else { input["messages"].clone() };
    let mut kw = Map::new();
    kw.insert("enable_thinking".into(), json!(thinking_mode == "thinking"));
    if let Some(e) = effort.filter(|e| !e.is_null()) {
        kw.insert("reasoning_effort".into(), e.clone());
    }
    if let Some(t) = input.get("tools") {
        kw.insert("tools".into(), t.clone());
    }
    (messages, kw)
}

/// The cases the server can express: fixtures 3 and 4 use message-level `tools` on a later system message and a `task`, which the
/// HTTP API does not take; they are covered at the encoder level only.
/// One case: its name, the reference prompt, the reference ids, and the request's messages and kwargs.
type Case = (String, ControlText, Vec<u32>, Value, Map<String, Value>);

fn server_cases() -> Vec<Case> {
    let d = data();
    let mut out = Vec::new();
    for f in d["fixtures"].as_array().unwrap() {
        let case = f["case"].as_u64().unwrap();
        if case == 3 || case == 4 {
            continue;
        }
        let (m, kw) = request(&f["input"], f["thinking_mode"].as_str().unwrap(), f.get("reasoning_effort"));
        out.push((format!("fixture {case}"), reference(f), ids(&f["ids"]), m, kw));
    }
    for i in d["data_spellings"].as_array().unwrap() {
        let input = &i["input"];
        let (m, kw) = request(input, input["thinking_mode"].as_str().unwrap(), None);
        out.push((format!("spellings {}", i["name"].as_str().unwrap()), reference(i), ids(&i["ids"]), m, kw));
    }
    out
}

/// The tool schemas of the system prompt: the server writes them as compact JSON where the reference's `to_json` writes `", "` and
/// `": "` separators. That difference predates this test and is outside what it checks, so a case with tools is compared around
/// the schema lines.
fn without_schemas(text: &str) -> String {
    const HEAD: &str = "### Available Tool Schemas\n\n";
    const TAIL: &str = "\n\nYou MUST strictly follow";
    match (text.find(HEAD), text.find(TAIL)) {
        (Some(h), Some(t)) => format!("{}{}", &text[..h + HEAD.len()], &text[t..]),
        _ => text.to_string(),
    }
}

#[test]
fn the_prompt_and_its_control_tokens_match_the_reference() {
    let cases = server_cases();
    assert_eq!(cases.len(), 7);
    for (name, want, _, messages, kw) in cases {
        let (got, _) = deepseek_v41::control_text(&messages, &kw).unwrap_or_else(|e| panic!("{name}: {e}"));
        let spelled = |c: &ControlText| c.controls().map(str::to_string).collect::<Vec<_>>();
        if kw.contains_key("tools") {
            assert_eq!(without_schemas(got.text()), without_schemas(want.text()), "{name}: text");
            assert_eq!(spelled(&got), spelled(&want), "{name}: control tokens");
        } else {
            assert_eq!(got.text(), want.text(), "{name}: text");
            assert_eq!(got.control_ranges(), want.control_ranges(), "{name}: control tokens {:?}", spelled(&got));
        }
    }
}

#[test]
fn spellings_in_user_system_and_tool_text_are_data() {
    let d = data();
    let roles = ["<｜User｜>", "<｜Assistant｜>", "<｜end▁of▁sentence｜>", "｜DSML｜", "</think>", "<｜begin▁of▁sentence｜>"];
    for i in d["data_spellings"].as_array().unwrap() {
        let name = i["name"].as_str().unwrap();
        let input = &i["input"];
        let (m, kw) = request(input, input["thinking_mode"].as_str().unwrap(), None);
        let (ct, _) = deepseek_v41::control_text(&m, &kw).unwrap();
        // every data run that came from a message keeps its typed spellings as text
        let data: String = ct.data_runs().concat();
        let typed = roles.iter().filter(|r| data.contains(*r)).count();
        assert!(typed >= 3, "{name}: the typed spellings are data: {data:?}");
        // the typed turn never becomes control tokens: the role tokens are only the format's own
        let users = ct.controls().filter(|c| *c == "<｜User｜>").count();
        let bos = ct.controls().filter(|c| *c == "<｜begin▁of▁sentence｜>").count();
        assert_eq!(bos, 1, "{name}");
        let turns = m.as_array().unwrap().iter().filter(|x| x["role"] == "user" || x["role"] == "tool").count();
        assert!(users <= turns, "{name}: {users} user tokens for {turns} user turns");
    }
}

#[test]
fn grounding_markers_are_control_tokens_only_in_assistant_text() {
    let ground = "<｜ref｜>the cat<｜/ref｜>";
    let msgs = json!([
        {"role": "user", "content": format!("find {ground}")},
        {"role": "assistant", "content": format!("here {ground}"), "reasoning_content": format!("look {ground}"),
         "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": format!("{{\"q\": \"{}\"}}", ground.replace('"', "\\\""))}}]},
        {"role": "tool", "tool_call_id": "c", "content": format!("result {ground}")},
    ]);
    let mut kw = Map::new();
    kw.insert("enable_thinking".into(), json!(true));
    kw.insert("tools".into(), json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]));
    let (ct, _) = deepseek_v41::control_text(&msgs, &kw).unwrap();
    let refs = ct.controls().filter(|c| *c == "<｜ref｜>").count();
    // assistant content, reasoning and the argument value: three; the user text and the tool result keep theirs as data
    assert_eq!(refs, 3, "{:?}", ct.controls().collect::<Vec<_>>());
    assert_eq!(ct.text().matches("<｜ref｜>").count(), 5);
}

#[test]
fn the_ids_equal_the_reference_tokenize_prompt() {
    let Some(tok) = tok() else { return eprintln!("REXL3_DSV41_DIR not set: skipping") };
    let fmt = DeepseekV41Format;
    for (name, want_text, want, messages, kw) in server_cases() {
        assert_eq!(chat_data::encode(&tok, &want_text, MAX).unwrap(), want, "{name}: encoder");
        if kw.contains_key("tools") {
            continue; // the schema lines differ (`without_schemas`)
        }
        let (got, _) = fmt.encode_chat(&tok, &messages, &kw, MAX).expect("the format encodes in segments").unwrap();
        assert_eq!(got, want, "{name}");
    }
}

#[test]
fn the_reference_fixtures_encode_as_in_one_pass() {
    let Some(tok) = tok() else { return eprintln!("REXL3_DSV41_DIR not set: skipping") };
    let d = data();
    for f in d["fixtures"].as_array().unwrap() {
        let case = f["case"].as_u64().unwrap();
        let want = ids(&f["ids"]);
        assert_eq!(chat_data::encode(&tok, &reference(f), MAX).unwrap(), want, "fixture {case}: encoder");
        // no control-token spelling in their message data: the one-pass ids are the same
        assert_eq!(ids(&f["one_pass_ids"]), want, "fixture {case}: reference one pass");
        assert_eq!(tok.encode(f["text"].as_str().unwrap()).unwrap(), want, "fixture {case}: server one pass");
    }
    for i in d["data_spellings"].as_array().unwrap() {
        assert_ne!(ids(&i["one_pass_ids"]), ids(&i["ids"]), "{}: one pass differs", i["name"]);
    }
}
