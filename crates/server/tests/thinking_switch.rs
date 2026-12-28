//! `chat_template_kwargs.enable_thinking: false` (serve hardening, finding 5). Qwen's chat template closes its reasoning block when the variable is
//! set; GLM-5.3's has no such switch: its generation prompt is always `<|assistant|><think>`, and the one reasoning variable it reads,
//! `reasoning_effort`, sets an effort level ("Reasoning Effort: Low|High|Max" in a system turn), it does not turn thinking off. So on GLM the request is
//! accepted, nothing is invented for the prompt (the exactness rule applies to the prompt the engine is given, and a prefilled empty block would be a
//! prompt the model's own template never produces), and the response says the setting had no effect (`X-Rexl3-Note`). These tests run the GLM template
//! of the pack (committed as a fixture, identical to the pack's `chat_template.jinja`) behind the mock backend.
//! Qwen's case runs the Qwen3.8 template (`tests/common::qwen_fixture_dir`); the Nemotron 3.5 Super VL template (`tests/common`'s default
//! fixture) honours the switch the same way.

mod common;

use common::{chat_body, http_timeout, start, Opts, Server};
use gb_engine::mock::MockOptions;
use gb_server::reasoning_caps::{ReasoningCapabilities, Verdict};
use gb_server::reasoning_controls::{resolve, DefaultThinking};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

/// A model folder that selects the GLM chat format: the mock tokenizer (byte-level: GLM's special tokens are plain text to it, which is all a mock
/// needs), the GLM-5.3 template and a config naming the architecture.
fn glm_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| assemble("glm", &fixture("glm53_chat_template.jinja"))).clone()
}

/// The same format with RED-SNOW's kind of template: a block only for `enable_thinking: true`, and no effort.
fn red_snow_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| assemble("red-snow", RED_SNOW_STYLE)).clone()
}

const RED_SNOW_STYLE: &str = "{%- set clear_thinking = clear_thinking if clear_thinking is defined else false -%}\
{%- for m in messages -%}<|{{ m.role }}|>\
{%- if not clear_thinking and m.reasoning_content -%}{{ '<think>' + m.reasoning_content + '</think>' }}{%- endif -%}{{ m.content }}\
{%- endfor -%}{%- if add_generation_prompt -%}{{- '<|assistant|>' -}}\
{%- if enable_thinking is defined and enable_thinking -%}{{- '<think>' -}}{%- endif -%}{%- endif -%}";

fn fixture(name: &str) -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
}

fn assemble(name: &str, template: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rexl3-mock-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tokenizer.json"), fixture("mock_model/tokenizer.json")).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), template).unwrap();
    std::fs::write(dir.join("config.json"), fixture("glm53_config_head.json")).unwrap();
    // an end-of-turn id the mock never produces: a reply runs to its max_tokens
    std::fs::write(dir.join("generation_config.json"), "{\"eos_token_id\": [100000], \"temperature\": 1.0}").unwrap();
    dir
}

fn glm() -> Server {
    glm_format(glm_dir(), DefaultThinking::Off)
}

fn glm_format(dir: PathBuf, default_thinking: DefaultThinking) -> Server {
    start(Opts {
        dir: Some(dir),
        mock: MockOptions { vocab: 4096, ..Default::default() },
        default_thinking,
        ..Default::default()
    })
}

fn qwen() -> Server {
    start(Opts {
        dir: Some(common::qwen_fixture_dir()),
        mock: MockOptions { vocab: 4096, ..Default::default() },
        ..Default::default()
    })
}

fn nemo() -> Server {
    start(Opts { mock: MockOptions { vocab: 4096, ..Default::default() }, ..Default::default() })
}

fn chat(s: &Server, extra: Value) -> common::Reply {
    http_timeout(s.port, "POST", "/v1/chat/completions", Some(&chat_body(extra)), Duration::from_secs(30))
}

const OFF: fn() -> Value = || json!({"chat_template_kwargs": {"enable_thinking": false}});

#[test]
fn on_glm_enable_thinking_false_is_accepted_changes_nothing_and_the_response_says_so() {
    // mutation: drop `with_note` from the chat handler (no header), or make the note unconditional (a header on every GLM reply)
    let s = glm();
    let render = |extra: Value| {
        let r = http_timeout(s.port, "POST", "/v1/chat/completions/render", Some(&chat_body(extra)), Duration::from_secs(30));
        assert_eq!(r.status, 200, "{}", r.body);
        r.json()["token_ids"].clone()
    };
    // the prompt is the same token for token: there is no switch to throw
    assert_eq!(render(OFF()), render(json!({})));
    assert_eq!(render(OFF()), render(json!({"chat_template_kwargs": {"enable_thinking": true}})));
    // the reply starts inside the reasoning block either way, and with thinking off the response says the setting did nothing
    for stream in [false, true] {
        let r = chat(&s, json!({"chat_template_kwargs": {"enable_thinking": false}, "stream": stream}));
        assert_eq!(r.status, 200, "{}", r.body);
        let note = r.header("x-rexl3-note").unwrap_or_else(|| panic!("no X-Rexl3-Note: {:?}", r.headers));
        assert!(
            note.contains("enable_thinking=false has no effect") && note.contains("always opens a reasoning block"),
            "{note}"
        );
        if !stream {
            assert!(
                r.json()["choices"][0]["message"].get("reasoning_content").is_some(),
                "the reply began inside <think>: {}",
                r.body
            );
        }
    }
    // no note when nothing was asked for: the default, thinking on, and the template's own knob
    for extra in [
        json!({}),
        json!({"chat_template_kwargs": {"enable_thinking": true}}),
        json!({"chat_template_kwargs": {"reasoning_effort": "low"}}),
    ] {
        let r = chat(&s, extra.clone());
        assert_eq!(r.status, 200, "{}", r.body);
        assert!(r.header("x-rexl3-note").is_none(), "{extra}: {:?}", r.headers);
    }
}

#[test]
fn reasoning_effort_is_the_templates_knob_and_it_does_change_the_prompt() {
    // what a client that wants less thinking on GLM can send: a system marker the template renders, not a way to turn thinking off
    let s = glm();
    let render = |extra: Value| {
        http_timeout(s.port, "POST", "/v1/chat/completions/render", Some(&chat_body(extra)), Duration::from_secs(30)).json()
            ["token_ids"]
            .clone()
    };
    assert_ne!(render(json!({"chat_template_kwargs": {"reasoning_effort": "low"}})), render(json!({})));
}

/// `/v1/models` `data[0].reasoning`.
fn listing(s: &Server) -> Value {
    let r = http_timeout(s.port, "GET", "/v1/models", None, Duration::from_secs(30));
    assert_eq!(r.status, 200, "{}", r.body);
    r.json()["data"][0]["reasoning"].clone()
}

#[test]
fn the_listing_says_what_each_glm_template_does_with_thinking() {
    let efforts = json!(["low", "medium", "high", "xhigh"]);
    // GLM-5.3's template: nothing turns thinking off, and a plain request gets the template's own effort
    let s = glm();
    let l = listing(&s);
    let sup = &s.state.reasoning_caps;
    assert_eq!((sup.verdict, sup.unread.len()), (Verdict::Ok, 0), "{:?}", sup.findings);
    assert_eq!(l["source"], "declared");
    assert_eq!(
        l["default"],
        json!({"template_thinks": true, "server": "off", "thinks": true, "effort_value": "max", "source": "template"})
    );
    assert_eq!(
        l["controls"],
        json!([
            {"name": "enable_thinking", "type": "boolean", "role": "switch", "closes_block": false},
            {"name": "reasoning_effort", "type": "enum", "values": efforts, "role": "control", "template_default": "max"}
        ])
    );
    assert_eq!(l["accepted_inert"], json!(["preserve_thinking"]));
    // `max` is what the template falls back to: it renders as the request that names no effort
    let render = |kw: Value| s.state.format.render(&json!([{"role": "user", "content": "hi"}]), kw.as_object().unwrap()).unwrap();
    assert_eq!(render(json!({})).text, render(json!({"reasoning_effort": "max"})).text);

    // RED-SNOW's kind: off unless asked for, and an effort does nothing, which the response says
    let s = glm_format(red_snow_dir(), DefaultThinking::Off);
    let l = listing(&s);
    let sup = &s.state.reasoning_caps;
    assert_eq!((sup.verdict, sup.unread.len()), (Verdict::Ok, 0), "{:?}", sup.findings);
    assert_eq!((&l["default"]["template_thinks"], &l["default"]["thinks"]), (&json!(false), &json!(false)));
    assert_eq!(l["controls"], json!([{"name": "enable_thinking", "type": "boolean", "role": "switch", "closes_block": true}]));
    assert_eq!(l["accepted_inert"], json!(["preserve_thinking", "reasoning_effort"]));
    let low = chat(&s, json!({"chat_template_kwargs": {"reasoning_effort": "low"}}));
    assert_eq!(low.status, 200, "{}", low.body);
    assert!(low.header("x-rexl3-note").is_some_and(|n| n.contains("reasoning_effort has no effect")), "{:?}", low.headers);
    assert!(low.json()["choices"][0]["message"].get("reasoning_content").is_none(), "{}", low.body);
    let on = chat(&s, json!({"chat_template_kwargs": {"enable_thinking": true}}));
    assert!(on.header("x-rexl3-note").is_none(), "{:?}", on.headers);
    assert!(on.json()["choices"][0]["message"].get("reasoning_content").is_some(), "{}", on.body);
}

#[test]
fn a_glm_request_is_taken_or_refused_and_renders_as_before_the_family_declared_its_controls() {
    let legacy = ReasoningCapabilities::legacy();
    let messages = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Four.", "reasoning_content": "Two and two."},
        {"role": "user", "content": "and three?"}
    ]);
    let switch = [None, Some(json!(true)), Some(json!(false))];
    let efforts = [None, Some("low"), Some("medium"), Some("high"), Some("xhigh"), Some("max"), Some("none")];
    // with REXL3_GLM_DIR, that pack's own template as well
    let pack = std::env::var("REXL3_GLM_DIR")
        .ok()
        .map(|d| assemble("glm-pack", &std::fs::read_to_string(Path::new(&d).join("chat_template.jinja")).unwrap()));
    for dir in [glm_dir(), red_snow_dir()].into_iter().chain(pack) {
        for default in [DefaultThinking::Off, DefaultThinking::Template] {
            let s = glm_format(dir.clone(), default);
            assert_eq!(s.state.reasoning_caps.verdict, Verdict::Ok, "{}", s.state.reasoning_caps.log_line());
            let caps = &s.state.reasoning_caps.caps;
            let same = |body: Value| match (resolve(&body, &legacy, default), resolve(&body, caps, default)) {
                (Ok(was), Ok(now)) => {
                    let text = |kw: &Map<String, Value>| s.state.format.render(&messages, kw).unwrap().text;
                    assert_eq!((text(&was.kwargs), was.budget), (text(&now.kwargs), now.budget), "{body}");
                }
                (was, now) => assert_eq!(was.unwrap_err().message, now.unwrap_err().message, "{body}"),
            };
            for think in &switch {
                for preserve in &switch {
                    for effort in efforts {
                        let given = [
                            ("enable_thinking", think.clone()),
                            ("preserve_thinking", preserve.clone()),
                            ("reasoning_effort", effort.map(|e| json!(e))),
                        ];
                        let kw: Map<String, Value> =
                            given.into_iter().filter_map(|(k, v)| v.map(|v| (k.to_string(), v))).collect();
                        same(json!({"chat_template_kwargs": kw}));
                    }
                }
            }
            for body in [
                json!({"reasoning_effort": "low"}),
                json!({"max_reasoning_tokens": 3}),
                json!({"chat_template_kwargs": {"clear_thinking": true}}),
                json!({"chat_template_kwargs": {"reasoning_effort": 3}}),
            ] {
                assert!(resolve(&body, caps, default).is_err(), "{body}");
                same(body);
            }
        }
    }
}

#[test]
fn on_qwen_enable_thinking_false_closes_the_block_and_there_is_no_note() {
    // the other side of the same rule: where the template honours the switch the prompt changes and nothing is said
    let s = qwen();
    let off = chat(&s, OFF());
    assert_eq!(off.status, 200, "{}", off.body);
    assert!(off.header("x-rexl3-note").is_none(), "{:?}", off.headers);
    assert!(off.json()["choices"][0]["message"].get("reasoning_content").is_none(), "{}", off.body);
    let omitted = chat(&s, json!({}));
    assert!(
        omitted.json()["choices"][0]["message"].get("reasoning_content").is_none(),
        "omitted requests answer, they do not think: {}",
        omitted.body
    );
    let on = chat(&s, json!({"chat_template_kwargs": {"enable_thinking": true}}));
    assert!(on.header("x-rexl3-note").is_none());
    assert!(on.json()["choices"][0]["message"].get("reasoning_content").is_some(), "{}", on.body);
}

#[test]
fn enable_thinking_false_closes_the_block_and_there_is_no_note() {
    // the other side of the same rule: where the template honours the switch the prompt changes and nothing is said
    let s = nemo();
    let off = chat(&s, OFF());
    assert_eq!(off.status, 200, "{}", off.body);
    assert!(off.header("x-rexl3-note").is_none(), "{:?}", off.headers);
    assert!(off.json()["choices"][0]["message"].get("reasoning_content").is_none(), "{}", off.body);
    let omitted = chat(&s, json!({}));
    assert!(
        omitted.json()["choices"][0]["message"].get("reasoning_content").is_none(),
        "omitted requests answer, they do not think: {}",
        omitted.body
    );
    let on = chat(&s, json!({"chat_template_kwargs": {"enable_thinking": true}}));
    assert!(on.header("x-rexl3-note").is_none());
    assert!(on.json()["choices"][0]["message"].get("reasoning_content").is_some(), "{}", on.body);
}
