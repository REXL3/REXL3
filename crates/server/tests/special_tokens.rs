//! A chat template reads its tokenizer's special tokens by name (`{{ bos_token }}`, `{{ eos_token }}`), as `transformers` hands them over.
//! No model is needed.

use gb_server::formats::BUILTIN;
use gb_server::template::ChatTemplate;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// The families that lay out their prompt in code and open no chat template.
const NO_TEMPLATE: [&str; 3] = ["deepseek_v41", "qwen4", "mistral_v15"];
const TEMPLATE: &str = "{{ bos_token }}{% for m in messages %}[{{ m.role }}]{{ m.content }}{{ eos_token }}{% endfor %}";

/// A folder with `files`, gone at the end of the test.
struct Pack(PathBuf);

impl Pack {
    fn new(name: &str, files: &[(&str, String)]) -> Self {
        let dir = std::env::temp_dir().join(format!("rexl3-special-tokens-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (file, text) in files {
            std::fs::write(dir.join(file), text).unwrap();
        }
        Self(dir)
    }
}

impl Drop for Pack {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn open(source: &str, dir: &Path) -> Result<ChatTemplate, String> {
    let mut t = ChatTemplate::new(source).unwrap();
    t.read_special_tokens(dir)?;
    Ok(t)
}

fn render(t: &ChatTemplate, kwargs: Value) -> String {
    t.render(&json!([{"role": "user", "content": "hi"}]), true, kwargs.as_object().unwrap()).unwrap()
}

#[test]
fn every_family_with_a_template_gets_its_tokenizer_s_special_tokens() {
    let messages =
        json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yes"}, {"role": "user", "content": "go"}]);
    let mut seen = Vec::new();
    for entry in BUILTIN.iter().filter(|e| !NO_TEMPLATE.contains(&e.id)) {
        let pack = Pack::new(
            entry.id,
            &[
                ("chat_template.jinja", TEMPLATE.to_string()),
                (
                    "tokenizer_config.json",
                    json!({"bos_token": "<s>", "eos_token": {"content": "</s>", "special": true}}).to_string(),
                ),
            ],
        );
        let format = (entry.open)(&pack.0).unwrap_or_else(|e| panic!("{}: {e}", entry.id));
        let text = format.render(&messages, &Map::new()).unwrap_or_else(|e| panic!("{}: {e}", entry.id)).text;
        assert_eq!(text, "<s>[user]hi</s>[assistant]yes</s>[user]go</s>", "{}", entry.id);
        seen.push(entry.id);
    }
    assert_eq!(seen.len() + NO_TEMPLATE.len(), BUILTIN.len(), "{seen:?}");
}

#[test]
fn an_older_pack_keeps_the_tokens_in_a_file_of_their_own() {
    let map = json!({"bos_token": "<map>"}).to_string();
    let old = Pack::new(
        "old",
        &[
            ("tokenizer_config.json", json!({"bos_token": "<config>", "eos_token": "</config>"}).to_string()),
            ("special_tokens_map.json", map.clone()),
        ],
    );
    assert_eq!(render(&open(TEMPLATE, &old.0).unwrap(), json!({})), "<map>[user]hi</config>");
    let new = Pack::new(
        "new",
        &[
            ("tokenizer_config.json", json!({"bos_token": "<config>", "added_tokens_decoder": {}}).to_string()),
            ("special_tokens_map.json", map),
        ],
    );
    assert_eq!(render(&open(TEMPLATE, &new.0).unwrap(), json!({})), "<config>[user]hi");
}

#[test]
fn a_token_the_tokenizer_does_not_set_renders_as_nothing() {
    for config in [None, Some(json!({})), Some(json!({"bos_token": null, "eos_token": null}))] {
        let files: Vec<(&str, String)> = config.iter().map(|c| ("tokenizer_config.json", c.to_string())).collect();
        let pack = Pack::new("unset", &files);
        assert_eq!(render(&open(TEMPLATE, &pack.0).unwrap(), json!({})), "[user]hi", "{config:?}");
    }
}

#[test]
fn only_a_template_that_reads_a_token_opens_the_tokenizer_s_settings() {
    let broken = Pack::new("broken", &[("tokenizer_config.json", "{".to_string())]);
    assert_eq!(render(&open("{% for m in messages %}{{ m.content }}{% endfor %}", &broken.0).unwrap(), json!({})), "hi");
    let e = open(TEMPLATE, &broken.0).err().expect("a template that needs the file is refused");
    assert!(e.starts_with("tokenizer_config.json: "), "{e}");
    let number = Pack::new("number", &[("tokenizer_config.json", json!({"bos_token": 0}).to_string())]);
    assert_eq!(open(TEMPLATE, &number.0).err().unwrap(), "the tokenizer's bos_token is not a token");
}

#[test]
fn a_request_cannot_replace_a_special_token() {
    let pack = Pack::new("request", &[("tokenizer_config.json", json!({"bos_token": "<s>"}).to_string())]);
    assert_eq!(render(&open(TEMPLATE, &pack.0).unwrap(), json!({"bos_token": "<mine>"})), "<s>[user]hi");
}
