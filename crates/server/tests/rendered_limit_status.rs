//! A chat prompt that renders past the rendered-prompt byte limit is refused the same way on every chat format: HTTP 413 with
//! `rendered prompt byte limit exceeded`, never a 400 that blames the chat template.
mod common;

use common::*;
use gb_server::chat_format::ChatFormat;
use gb_server::formats;
use serde_json::json;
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

#[test]
fn a_prompt_past_the_rendered_byte_limit_is_a_413_on_every_format() {
    for (name, format) in families() {
        let limits = gb_server::budget::Limits { rendered_bytes: 256, ..Default::default() };
        let s = start(Opts { format: Some(format), request_limits: limits, ..Default::default() });
        let small = chat_body(json!({"messages": [{"role": "user", "content": "hi"}]}));
        let ok = http_timeout(s.port, "POST", "/v1/chat/completions/render", Some(&small), Duration::from_secs(30));
        let big = chat_body(json!({"messages": [{"role": "user", "content": "word ".repeat(400)}]}));
        for path in ["/v1/chat/completions/render", "/v1/chat/completions"] {
            let r = http_timeout(s.port, "POST", path, Some(&big), Duration::from_secs(30));
            assert_eq!(r.status, 413, "{name} {path} (a short prompt answered {}): {}", ok.status, r.body);
            assert!(r.body.contains("rendered prompt byte limit exceeded"), "{name} {path}: {}", r.body);
        }
    }
}
