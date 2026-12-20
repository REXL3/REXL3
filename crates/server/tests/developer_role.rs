//! The `developer` role of the OpenAI chat API (the newer name of a system instruction) is accepted on every chat format and renders
//! byte-identically to the same message sent as `system`. Checked over HTTP through `/v1/chat/completions/render` for every format that
//! has a template fixture in the tree, and through `/v1/chat/completions` for acceptance.
mod common;

use common::*;
use gb_server::chat_format::ChatFormat;
use gb_server::formats;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

fn read(rel: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn families() -> Vec<(&'static str, Arc<dyn ChatFormat>)> {
    vec![
        ("qwen", Arc::new(formats::qwen::QwenFormat::new(&read("tests/fixtures/qwen38_chat_template.jinja")).unwrap())),
        ("mimo", Arc::new(formats::mimo::MiMoFormat::new(&read("../../testdata/mimo/chat_template.jinja")).unwrap())),
        (
            "minicpmv",
            Arc::new(formats::minicpmv::MiniCpmFormat::new(&read("../../testdata/minicpmv4_7/chat_template.jinja")).unwrap()),
        ),
        ("glm5_next", Arc::new(formats::glm::GlmFormat::new(&read("tests/fixtures/glm53_chat_template.jinja")).unwrap())),
        (
            "inkling2",
            Arc::new(formats::inkling2::Inkling2Format::new(&read("tests/fixtures/inkling2_chat_template.jinja")).unwrap()),
        ),
        (
            "nemotron_omni",
            Arc::new(formats::nemotron_omni::OmniFormat::new(&read("../../testdata/nemotron_omni/chat_template.jinja")).unwrap()),
        ),
        (
            "bailing_moe_v3",
            Arc::new(formats::bailing_moe_v3::BailingFormat::new(&read("../../testdata/ling31/chat_template.jinja")).unwrap()),
        ),
        ("qwen4", Arc::new(formats::qwen4::Qwen4Format)),
        (
            "muse_glimmer",
            Arc::new(
                formats::muse_glimmer::MuseGlimmerFormat::new(&read("../../testdata/muse_glimmer/chat_template.jinja")).unwrap(),
            ),
        ),
        ("deepseek_v41", Arc::new(formats::deepseek_v41::DeepseekV41Format)),
    ]
}

fn render_ids(s: &Server, role: &str) -> Vec<u64> {
    let body = chat_body(json!({"messages": [
        {"role": role, "content": "Answer in one word."},
        {"role": "user", "content": "What is 2+2?"},
    ]}));
    let r = http_timeout(s.port, "POST", "/v1/chat/completions/render", Some(&body), Duration::from_secs(30));
    assert_eq!(r.status, 200, "role {role}: {}", r.body);
    r.json()["token_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect()
}

#[test]
fn a_developer_message_renders_as_the_same_system_message_on_every_format() {
    for (name, format) in families() {
        let s = start(Opts { format: Some(format), ..Default::default() });
        let (developer, system) = (render_ids(&s, "developer"), render_ids(&s, "system"));
        assert!(!system.is_empty(), "{name}");
        assert_eq!(developer, system, "{name}: a developer message must render as the same system message");
    }
}

#[test]
fn chat_completions_accepts_a_developer_message_and_still_refuses_an_unknown_role() {
    let s = start(Opts::default());
    let with = |role: &str| -> Value {
        chat_body(json!({"messages": [{"role": role, "content": "Be brief."}, {"role": "user", "content": "hi"}]}))
    };
    let ok = http_timeout(s.port, "POST", "/v1/chat/completions", Some(&with("developer")), Duration::from_secs(30));
    assert_eq!(ok.status, 200, "{}", ok.body);
    let bad = http_timeout(s.port, "POST", "/v1/chat/completions", Some(&with("narrator")), Duration::from_secs(30));
    assert_eq!(bad.status, 400, "{}", bad.body);
    assert!(bad.body.contains("role is unsupported"), "{}", bad.body);
}
