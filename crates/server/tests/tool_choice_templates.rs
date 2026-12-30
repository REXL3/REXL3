//! The forced `tool_choice` grammar against each family's REAL chat template: an assistant tool-call turn is rendered by the family's own
//! template (the text the model is taught to write), and the rendered call block must be a complete reply under that family's grammar, and
//! its parser must read it back as the same call. So the grammar is checked against what the templates write, not hand-typed strings.

mod common;

use gb_engine::TokenConstraint;
use gb_server::chat_format::{ChatFormat, FormatRegistry};
use gb_server::strict_tools::{self, CallRule, Start};
use gb_server::structured::{GrammarEnv, GrammarRule};
use gb_server::tool_choice::{grammar, Layout, Tool};
use gb_server::tools::ToolSchemas;
use llguidance::api::TopLevelGrammar;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// A model folder with `config.json` and `chat_template.jinja` from `testdata/<family>` (or the server's own fixtures) and the mock
/// tokenizer: what `FormatRegistry::open` reads.
fn family_dir(name: &str, config: PathBuf, template: PathBuf) -> PathBuf {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mock_model");
    let dir = std::env::temp_dir().join(format!("rexl3-tool-choice-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(config, dir.join("config.json")).unwrap();
    std::fs::copy(template, dir.join("chat_template.jinja")).unwrap();
    for f in ["tokenizer.json", "generation_config.json"] {
        std::fs::copy(fx.join(f), dir.join(f)).unwrap();
    }
    dir
}

fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather.", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "celsius": {"type": "boolean"}}, "required": ["city"]}}}])
}

/// `text` as bytes, with the markers of `control` as the control tokens from id 257 on.
fn ids(control: &[&str], mut text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    while let Some(c) = text.chars().next() {
        let marker = control.iter().position(|m| text.starts_with(m));
        let n = marker.map_or(c.len_utf8(), |i| control[i].len());
        match marker {
            Some(i) => out.push(257 + i as u32),
            None => out.extend(text.as_bytes()[..n].iter().map(|b| *b as u32)),
        }
        text = &text[n..];
    }
    out
}

/// A complete reply under the grammar of a forced call, and of one the model decides on (`strict_tools`): every token allowed in turn, then the
/// end. `strict`: the function is marked.
fn accepts(layout: Layout, control: &[&str], text: &str, strict: bool) -> bool {
    let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    words.push(b"\xFF<eot>".to_vec());
    words.extend(control.iter().map(|m| [b"\xFF", m.as_bytes()].concat()));
    let env = GrammarEnv::from_words(words, 256).unwrap();
    let params = tools()[0]["function"]["parameters"].clone();
    let mut tool = Tool::new("get_weather", params);
    if strict {
        tool.strict = Some(strict_tools::plan(&tool.name, &tool.params, layout).unwrap_or_else(|e| panic!("{}", e.message)));
    }
    let tools = [tool];
    let compile = |lark| env.compile(TopLevelGrammar::from_lark(lark), "tools").unwrap_or_else(|e| panic!("{}", e.message));
    let forced = GrammarRule::new(compile(grammar(layout, &tools, false)), &env, false, None, vec![256], Default::default());
    let start = Start { in_reasoning: false, close: ("</think>".into(), None), skip_special: true, stops: vec![256] };
    let calls = strict_tools::Calls { layout, tools: tools.to_vec() };
    let free = CallRule::new(compile(strict_tools::grammar(layout, &tools, false)), &env, &calls, start, Default::default());
    let rules: [Box<dyn TokenConstraint>; 2] = [Box::new(forced), Box::new(free)];
    rules.into_iter().all(|r| takes(r, control, text))
}

fn takes(mut r: Box<dyn TokenConstraint>, control: &[&str], text: &str) -> bool {
    for (i, id) in ids(control, text).into_iter().enumerate() {
        if r.valid_prefix(&[id]) != 1 {
            eprintln!("refused at token {i}: {text:?}");
            return false;
        }
        r.commit(id).unwrap();
    }
    r.valid_prefix(&[256]) == 1
}

/// `control`: the markers of its calls that are control tokens in the family's tokenizer.
fn check(name: &str, format: Box<dyn ChatFormat>, control: &[&str]) {
    let syntax = format.tool_syntax();
    let id = |marker: &str| control.iter().position(|m| *m == marker).map(|i| 257 + i as u32);
    let layout = Layout::of(&syntax, &id).unwrap_or_else(|| panic!("{name}: no layout for its tool syntax"));
    let messages = json!([
        {"role": "user", "content": "Weather in Paris for 3 days?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 3, \"celsius\": true}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
    ]);
    let mut kw = Map::new();
    kw.insert("tools".into(), tools());
    let text = format.render(&messages, &kw).unwrap_or_else(|e| panic!("{name}: render: {e:?}")).text;
    // the rendered call: from the first open marker after the user's turn (the system prompt's own example comes before it) to the end of
    // the last close marker
    let turn = text.find("Weather in Paris for 3 days?").unwrap();
    let start = turn + text[turn..].find(syntax.open).unwrap_or_else(|| panic!("{name}: no call in {text:?}"));
    let end = text.rfind(syntax.close).unwrap() + syntax.close.len();
    // DSML wraps its invokes in a calls block that the grammar writes too
    let (start, end) = if layout == Layout::Dsml {
        (
            turn + text[turn..start].rfind("<｜DSML｜ calls>").unwrap(),
            end + text[end..].find("</｜DSML｜ calls>").unwrap() + "</｜DSML｜ calls>".len(),
        )
    } else {
        (start, end)
    };
    // the whitespace the template writes before the call (after a reasoning close, or DeepSeek's blank line) is part of the reply, and so is
    // what it writes between the last call and the end of the turn (Nemotron's line break)
    let space = |c: char| c == ' ' || c == '\n';
    let lead = text[..start].len() - text[..start].trim_end_matches(space).len();
    let tail = text[end..].len() - text[end..].trim_start_matches(space).len();
    let reply = &text[start - lead..end + tail];
    let block = &text[start..end];
    for strict in [false, true] {
        assert!(
            accepts(layout, control, reply, strict),
            "{name}: the template's own reply is not one the grammar allows (strict: {strict}): {reply:?}"
        );
    }
    // the same call with a value its schema does not take
    let wrong = reply.replacen('3', "x", 1);
    assert!(wrong != reply && !accepts(layout, control, &wrong, true), "{name}: {wrong:?} is allowed");
    let schemas = ToolSchemas::from_request(&json!({"tools": tools()})).unwrap();
    let mut split = format.tool_splitter(schemas);
    let (mut rest, mut calls) = split.push(block);
    let (last, more) = split.finish();
    rest.push_str(&last);
    calls.extend(more);
    assert_eq!((rest.trim(), calls.len()), ("", 1), "{name}: the server does not read {block:?} as one call");
    let call = &calls[0];
    assert_eq!(call.name, "get_weather");
    let args: Value = serde_json::from_str(&call.arguments).unwrap();
    assert_eq!(args, json!({"city": "Paris", "days": 3, "celsius": true}), "{name}");
}

#[test]
fn each_familys_rendered_tool_call_is_a_complete_reply_under_its_grammar() {
    let td = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
    let fx = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let cases = [
        ("qwen", family_dir("qwen", fx.join("qwen38_config_head.json"), fx.join("qwen38_chat_template.jinja"))),
        ("nemotron", common::fixture_dir()),
        ("glm", family_dir("glm", fx.join("glm53_config_head.json"), fx.join("glm53_chat_template.jinja"))),
        ("ling", family_dir("ling", td.join("ling31/config.json"), td.join("ling31/chat_template.jinja"))),
        ("deepseek", family_dir("deepseek", td.join("deepseek_v41/config.json"), td.join("deepseek_v41/chat_template.jinja"))),
        ("lfm3", family_dir("lfm3", td.join("lfm3/config.json"), td.join("lfm3/chat_template.jinja"))),
        ("minicpmv", family_dir("minicpmv", td.join("minicpmv4_7/config.json"), td.join("minicpmv4_7/chat_template.jinja"))),
        ("mimo", family_dir("mimo", td.join("mimo/config.json"), td.join("mimo/chat_template.jinja"))),
    ];
    let open = |name: &str, dir: &Path| FormatRegistry::builtin().open(dir, None).unwrap_or_else(|e| panic!("{name}: {e}"));
    for (name, dir) in cases {
        check(name, open(name, &dir), &[]);
    }
    let minicpm5 = family_dir("minicpm5", td.join("minicpm5_moe/config.json"), td.join("minicpm5_moe/chat_template.jinja"));
    check("minicpm5", open("minicpm5", &minicpm5), &["<function", "</function>", "<param", "</param>"]);
}
