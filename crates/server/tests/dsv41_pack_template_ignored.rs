//! DeepSeek-V4.1's prompt is built by the engine's own encoder and by nothing in the pack directory.
//!
//! A pack of this family may carry a `chat_template.jinja` of any size (the published 17-shard pack has a short one, a pack
//! made from the 1214 source a long one) and a `chat_template` key in `tokenizer_config.json`. The format the family names
//! reads neither: the same conversation gives the same prompt whatever those files hold, including a template that is not
//! Jinja at all. The only way to a template is naming a template-rendering format by hand with `--chat-format`.

use gb_server::chat_format::{ChatFormat, FormatRegistry};
use gb_server::formats::deepseek_v41::{self, BUNDLED_CHAT_TEMPLATE};
use gb_server::tokenizer::Tok;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

const CONFIG: &str = include_str!("../../../testdata/deepseek_v41/config.json");
const MAX: usize = 1 << 24;
/// What a template that was rendered would put in the prompt.
const MARK: &str = "THE PACK TEMPLATE WAS RENDERED";

/// A pack directory of the family: its config, and the template files a test asks for.
struct PackDir(PathBuf);

impl PackDir {
    fn new(tag: &str, template: Option<&str>, tokenizer_config_template: Option<&str>) -> Self {
        let dir = std::env::temp_dir().join(format!("rexl3-dsv41-template-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), CONFIG).unwrap();
        if let Some(t) = template {
            std::fs::write(dir.join("chat_template.jinja"), t).unwrap();
        }
        if let Some(t) = tokenizer_config_template {
            std::fs::write(dir.join("tokenizer_config.json"), json!({"chat_template": t}).to_string()).unwrap();
        }
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for PackDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The directories one conversation is rendered from: no template, the short bundled one, a template that would write
/// [`MARK`], a file that is not Jinja, and a `tokenizer_config.json` that carries a template of its own.
fn pack_dirs() -> Vec<(&'static str, PackDir)> {
    let marking = format!("{{{{ '{MARK}' }}}}");
    vec![
        ("none", PackDir::new("none", None, None)),
        ("bundled", PackDir::new("bundled", Some(BUNDLED_CHAT_TEMPLATE), None)),
        ("marking", PackDir::new("marking", Some(&marking), None)),
        ("not-jinja", PackDir::new("not-jinja", Some("{% for %}{{ }}{% endif"), None)),
        ("tokenizer-config", PackDir::new("tokenizer-config", Some(&marking), Some(&marking))),
    ]
}

/// Conversations that reach every part of the prompt: system, turns, reasoning, tools, a tool call and its result.
fn conversations() -> Vec<(&'static str, Value, Map<String, Value>)> {
    let kw = |pairs: Value| pairs.as_object().unwrap().clone();
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        }
    }]);
    vec![
        ("one turn, chat", json!([{"role": "user", "content": "What is 17 * 23?"}]), kw(json!({"enable_thinking": false}))),
        (
            "one turn, thinking",
            json!([{"role": "user", "content": "What is 17 * 23?"}]),
            kw(json!({"enable_thinking": true, "reasoning_effort": "high"})),
        ),
        (
            "system and history",
            json!([
                {"role": "system", "content": "Answer in one word."},
                {"role": "user", "content": "Capital of France?"},
                {"role": "assistant", "content": "Paris", "reasoning_content": "A capital."},
                {"role": "user", "content": "And of Italy? <think> {{ not a template }} {% raw %}"}
            ]),
            kw(json!({"enable_thinking": true})),
        ),
        (
            "tools, a call and its result",
            json!([
                {"role": "user", "content": "Weather in Oslo?"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 4}"},
                {"role": "user", "content": "And tomorrow?"}
            ]),
            kw(json!({"enable_thinking": false, "tools": tools})),
        ),
    ]
}

#[test]
fn the_prompt_is_the_same_whatever_template_the_pack_carries() {
    let dirs = pack_dirs();
    let formats: Vec<(&str, Box<dyn ChatFormat>)> = dirs
        .iter()
        .map(|(tag, dir)| {
            // as the server opens it when the family's plan (or nothing) names the format: by the pack's config
            let f = FormatRegistry::builtin().open(dir.path(), None).unwrap_or_else(|e| panic!("{tag}: {e}"));
            assert_eq!(f.id(), "deepseek_v41", "{tag}");
            assert!(f.chat_template().is_none(), "{tag}: the format holds no template");
            (*tag, f)
        })
        .collect();
    for (name, messages, kwargs) in conversations() {
        // the encoder's own prompt, built without any directory
        let (want, want_reasoning) = deepseek_v41::control_text(&messages, &kwargs).unwrap_or_else(|e| panic!("{name}: {e}"));
        let want = want.into_text();
        assert!(!want.is_empty() && !want.contains(MARK), "{name}");
        for (tag, f) in &formats {
            let got = f.render(&messages, &kwargs).unwrap_or_else(|e| panic!("{name} / {tag}: {e}"));
            assert_eq!(got.text, want, "{name} / {tag}: the prompt changed with the pack's template files");
            assert_eq!(got.starts_in_reasoning, want_reasoning, "{name} / {tag}");
            let bounded = f.render_bounded(&messages, &kwargs, MAX).unwrap_or_else(|e| panic!("{name} / {tag}: {e}"));
            assert_eq!(bounded.text, want, "{name} / {tag}: bounded render");
        }
    }
}

#[test]
fn the_token_ids_are_the_same_whatever_template_the_pack_carries() {
    // the ids need the pack's tokenizer: set REXL3_DSV41_DIR to a folder holding `tokenizer.json` (skipped without it)
    let Some(tok) = std::env::var("REXL3_DSV41_DIR")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.join("tokenizer.json").exists())
        .map(|dir| Tok::from_dir(&dir).expect("the DSV4.1 tokenizer loads"))
    else {
        eprintln!("not run: REXL3_DSV41_DIR names no folder with a tokenizer.json");
        return;
    };
    let dirs = pack_dirs();
    for (name, messages, kwargs) in conversations() {
        let mut first: Option<(Vec<u32>, bool)> = None;
        for (tag, dir) in &dirs {
            let f = FormatRegistry::builtin().open(dir.path(), None).unwrap();
            let got = f
                .encode_chat(&tok, &messages, &kwargs, MAX)
                .unwrap_or_else(|| panic!("{name} / {tag}: the format encodes its own prompt"))
                .unwrap_or_else(|e| panic!("{name} / {tag}: {}", e.message));
            match &first {
                None => first = Some(got),
                Some(want) => assert_eq!(&got, want, "{name} / {tag}: the ids changed with the pack's template files"),
            }
        }
    }
}

#[test]
fn only_a_template_format_named_by_hand_reads_the_packs_template() {
    let marking = format!("{{{{ '{MARK}' }}}}");
    let dir = PackDir::new("forced", Some(&marking), None);
    let messages = json!([{"role": "user", "content": "hello"}]);
    // the config selects the family's format, which does not render the file
    let own = FormatRegistry::builtin().open(dir.path(), None).unwrap();
    assert!(!own.render(&messages, &Map::new()).unwrap().text.contains(MARK));
    // `--chat-format qwen` is the one switch that does: a template-rendering format, on this pack, by an operator's choice
    let forced = FormatRegistry::builtin().open(dir.path(), Some("qwen")).unwrap();
    assert_eq!(forced.id(), "qwen");
    assert!(forced.render(&messages, &Map::new()).unwrap().text.contains(MARK));
    // and it needs the file to be a template: the family's own format opens a pack whose file is not one
    let broken = PackDir::new("forced-broken", Some("{% for %}{{ }}{% endif"), None);
    assert!(FormatRegistry::builtin().open(broken.path(), Some("qwen")).is_err());
    assert!(FormatRegistry::builtin().open(broken.path(), None).is_ok());
}
