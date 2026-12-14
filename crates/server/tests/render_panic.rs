//! Input validation and robustness of prompt preparation over HTTP, on the mock engine (no model, no GPU).
//!
//! * An empty `messages` list is refused by request validation with a 400 in the OpenAI error shape, whatever the chat format: before
//!   this, each template answered for itself (a template error, a refusal of the format's own, or, for a renderer that accepts an empty
//!   list, a prompt with no turn).
//! * A chat format that panics while rendering costs that request a 500 and nothing else. Rendering runs on the blocking pool
//!   (`tokio::task::spawn_blocking`), the panic unwinds inside that task, and the handler maps the join error to a 500. One test per
//!   render site of `http.rs`: the text prompt (chat completions, streamed and not, and the render route), the decisions route, the image
//!   prompt and the video prompt. After each panic the same server answers a good request, and every byte, preparation and image credit
//!   the failed request held is back.
mod common;

use base64::Engine;
use common::{start, Opts, Reply, Server};
use gb_model::error::ModelError;
use gb_model::serve::{EncodedImage, ImageEncoder, VisionService};
use gb_server::api::ApiError;
use gb_server::chat_format::{ChatFormat, FormatRegistry, RenderedChat};
use gb_server::formats::nemotron_omni::prep::{Ingested, NemotronVideoEncoder, VideoIngress};
use gb_server::http::VisionHandle;
use gb_server::preparation::{PreparationGate, RequestWork};
use gb_server::template::TemplateError;
use gb_server::tokenizer::Tok;
use gb_server::vision::{ImageRef, Limits};
use gb_server::vision_ingress::{HttpsIngress, IngressPolicy};
use serde_json::{json, Map, Value};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// A conversation that carries this text makes [`PanicFormat`] panic where it renders.
const PANIC: &str = "RENDER-PANIC";
/// A conversation that carries this text is a video request to [`PanicFormat`], and its ingress panics.
const PANIC_VIDEO: &str = "VIDEO-PANIC";

fn carries(messages: &Value, marker: &str) -> bool {
    messages.to_string().contains(marker)
}

/// The video ingress of [`PanicFormat`]: it claims the conversations that carry [`PANIC_VIDEO`] and panics when it prepares one.
struct PanicVideo;
impl VideoIngress for PanicVideo {
    fn has_video(&self, messages: &Value) -> bool {
        carries(messages, PANIC_VIDEO)
    }
    fn reserve(&self, _: &Value, _: &Limits) -> Result<Option<usize>, ApiError> {
        Ok(Some(0))
    }
    fn work_bytes(&self, _: &Limits) -> Result<usize, ApiError> {
        Ok(1 << 20)
    }
    fn ingest(
        &self,
        _: &Tok,
        _: &Value,
        _: &Map<String, Value>,
        _: &Limits,
        _: usize,
        _: &dyn NemotronVideoEncoder,
        _: Option<&RequestWork>,
        _: &mut dyn FnMut(&ImageRef) -> Result<Vec<u8>, ApiError>,
    ) -> Result<Ingested, ApiError> {
        panic!("test: the video ingress panics while it renders")
    }
}

/// The folder's own chat format, except that rendering a conversation that carries [`PANIC`] panics (as a defect in a template engine
/// or in a format's own renderer would), on every render entry the server calls.
struct PanicFormat {
    inner: Box<dyn ChatFormat>,
    video: PanicVideo,
}
impl PanicFormat {
    fn trip(&self, messages: &Value) {
        if carries(messages, PANIC) {
            panic!("test: the chat format panics while it renders");
        }
    }
}
impl ChatFormat for PanicFormat {
    fn id(&self) -> &'static str {
        self.inner.id()
    }
    fn render_decision(&self, m: &Value, k: &Map<String, Value>, limit: usize) -> Result<RenderedChat, TemplateError> {
        self.trip(m);
        self.inner.render_decision(m, k, limit)
    }
    fn render(&self, m: &Value, k: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        self.trip(m);
        self.inner.render(m, k)
    }
    fn render_bounded(&self, m: &Value, k: &Map<String, Value>, max_bytes: usize) -> Result<RenderedChat, TemplateError> {
        self.trip(m);
        self.inner.render_bounded(m, k, max_bytes)
    }
    fn starts_in_reasoning(&self, p: &str) -> bool {
        self.inner.starts_in_reasoning(p)
    }
    fn tool_syntax(&self) -> gb_server::tools::ToolSyntax {
        self.inner.tool_syntax()
    }
    fn check_media(&self, m: &Value, allow: bool) -> Result<(), ApiError> {
        self.inner.check_media(m, allow)
    }
    fn is_image_part(&self, p: &Value) -> bool {
        self.inner.is_image_part(p)
    }
    fn image_placeholder(&self, t: &Tok) -> Result<(u32, &'static str), String> {
        t.token_to_id("<|image_pad|>").map(|id| (id, "<|image_pad|>")).ok_or_else(|| "fixture missing image pad".into())
    }
    fn serves_images(&self) -> bool {
        true
    }
    fn video(&self) -> Option<&dyn VideoIngress> {
        Some(&self.video)
    }
}

struct MockEncoder;
impl ImageEncoder for MockEncoder {
    fn encode(&mut self, pre: &gb_vision::Preprocessed) -> Result<EncodedImage, ModelError> {
        Ok(EncodedImage { tokens: pre.n_patches() / 4, merged: (pre.grid.1 / 2, pre.grid.2 / 2), features: Arc::new(()) })
    }
}

/// A server on the model folder `dir` whose chat format is [`PanicFormat`] over the folder's own, with a mock image encoder.
fn server(dir: PathBuf) -> (Server, Arc<PreparationGate>) {
    let slot = Arc::new(OnceLock::new());
    slot.set(Arc::new(VisionService::new(Box::new(MockEncoder), 4096))).unwrap();
    let gate = PreparationGate::new(Default::default()).unwrap();
    let vision = VisionHandle {
        slot,
        limits: Default::default(),
        pp: Arc::new(gb_vision::Preprocessing::qwen38()),
        gate: gate.clone(),
        ingress: HttpsIngress::new(IngressPolicy::default()).unwrap(),
        cache: Default::default(),
    };
    let format = Arc::new(PanicFormat { inner: FormatRegistry::builtin().open(&dir, None).unwrap(), video: PanicVideo });
    (start(Opts { vision: Some(vision), format: Some(format), dir: Some(dir), ..Default::default() }), gate)
}

fn post(s: &Server, path: &str, body: &Value) -> Reply {
    common::http_timeout(s.port, "POST", path, Some(body), Duration::from_secs(20))
}

fn chat(content: Value, extra: Value) -> Value {
    let mut b = json!({"model": "mock", "messages": [{"role": "user", "content": content}], "max_tokens": 2,
                       "chat_template_kwargs": {"enable_thinking": false}});
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

fn image_part() -> Value {
    let bytes = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/vision/check_512x512.png")).unwrap();
    let uri = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes));
    json!({"type": "image_url", "image_url": {"url": uri}})
}

/// The reply is the 500 of a preparation task that did not return: the server-error shape, with the site's own message.
fn assert_internal(r: &Reply, what: &str, needle: &str) {
    assert_eq!(r.status, 500, "{what}: {}", r.body);
    let v = r.json();
    assert_eq!(v["error"]["type"], "server_error", "{what}: {}", r.body);
    assert_eq!(v["error"]["code"], 500, "{what}: {}", r.body);
    assert!(v["error"]["message"].as_str().is_some_and(|m| m.contains(needle)), "{what}: {}", r.body);
}

/// The server is as it was before the failed request: ready, nothing in flight, no fatal report, and no credit left held.
fn assert_still_serving(s: &Server, gate: &PreparationGate, what: &str) {
    s.wait(Duration::from_secs(5), what, |s| s.in_flight() == 0 && s.state.request_budget.used() == 0);
    assert_eq!(
        (gate.active_bytes(), gate.retained_bytes(), gate.jobs()),
        (0, 0, 0),
        "{what}: image preparation credit is still held"
    );
    let (status, body) = common::http(s.port, "GET", "/health/ready", None);
    assert_eq!(status, 200, "{what}: {body}");
    assert!(s.fatal.lock().unwrap().is_empty(), "{what}: the engine reported a fatal failure");
    let r = post(s, "/v1/chat/completions", &chat(json!("still there?"), json!({})));
    assert_eq!(r.status, 200, "{what}: the next request: {}", r.body);
}

#[test]
fn a_render_that_panics_is_a_500_for_that_request_on_the_text_routes_and_the_server_keeps_serving() {
    let (s, gate) = server(common::qwen_fixture_dir());
    // the same format renders a conversation without the marker
    assert_eq!(post(&s, "/v1/chat/completions", &chat(json!("hello"), json!({}))).status, 200);
    for (what, path, body) in [
        ("chat completions", "/v1/chat/completions", chat(json!(PANIC), json!({}))),
        ("chat completions, streamed", "/v1/chat/completions", chat(json!(PANIC), json!({"stream": true}))),
        ("the render route", "/v1/chat/completions/render", chat(json!(PANIC), json!({}))),
        // an earlier turn carries it: the whole conversation is rendered
        (
            "a marker in the history",
            "/v1/chat/completions",
            json!({"model": "mock", "max_tokens": 2, "messages": [
                {"role": "user", "content": PANIC}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "again"}]}),
        ),
    ] {
        let r = post(&s, path, &body);
        assert_internal(&r, what, "prompt preparation failed");
        assert_still_serving(&s, &gate, what);
    }
    // several at once: each is its own 500, and none takes a worker with it
    let replies: Vec<Reply> = std::thread::scope(|scope| {
        let hs: Vec<_> =
            (0..8).map(|_| scope.spawn(|| post(&s, "/v1/chat/completions", &chat(json!(PANIC), json!({}))))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for r in &replies {
        assert_internal(r, "eight at once", "prompt preparation failed");
    }
    assert_still_serving(&s, &gate, "eight at once");
}

#[test]
fn a_render_that_panics_is_a_500_on_the_image_and_video_prompts_and_their_credits_come_back() {
    let (s, gate) = server(common::qwen_fixture_dir());
    // an image request the format renders: the image path works on this server
    let good = chat(json!([{"type": "text", "text": "what is this?"}, image_part()]), json!({}));
    assert_eq!(post(&s, "/v1/chat/completions", &good).status, 200);
    let r = post(&s, "/v1/chat/completions", &chat(json!([{"type": "text", "text": PANIC}, image_part()]), json!({})));
    assert_internal(&r, "the image prompt", "internal image preparation worker failed");
    assert_still_serving(&s, &gate, "the image prompt");
    assert_eq!(post(&s, "/v1/chat/completions", &good).status, 200, "the image path after the panic");

    let r = post(&s, "/v1/chat/completions", &chat(json!(PANIC_VIDEO), json!({})));
    assert_internal(&r, "the video prompt", "internal video preparation worker failed");
    assert_still_serving(&s, &gate, "the video prompt");
    assert_eq!(post(&s, "/v1/chat/completions", &good).status, 200, "the image path after the video panic");
}

/// The Qwen fixture with `yes` and `no` as single tokens, which the decisions route's label check needs (as `decisions_math.rs`).
fn decision_dir() -> PathBuf {
    static D: OnceLock<PathBuf> = OnceLock::new();
    D.get_or_init(|| {
        let src = common::qwen_fixture_dir();
        let dir = std::env::temp_dir().join(format!("rexl3-render-panic-decisions-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["config.json", "generation_config.json", "chat_template.jinja"] {
            std::fs::copy(src.join(f), dir.join(f)).unwrap();
        }
        let mut t: Value = serde_json::from_slice(&std::fs::read(src.join("tokenizer.json")).unwrap()).unwrap();
        t["model"]["vocab"]["ye"] = json!(272);
        t["model"]["vocab"]["yes"] = json!(273);
        t["model"]["vocab"]["no"] = json!(274);
        t["model"]["merges"] = json!([["y", "e"], ["ye", "s"], ["n", "o"]]);
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&t).unwrap()).unwrap();
        dir
    })
    .clone()
}

#[test]
fn a_render_that_panics_is_a_500_on_the_decisions_route_and_the_server_keeps_serving() {
    let (s, gate) = server(decision_dir());
    let decisions = |input: &str| {
        json!({"input": input, "questions": [
            {"id": "relevant", "type": "yes_no", "question": "About GPUs?", "yes": "hardware", "no": "other"}]})
    };
    let good = post(&s, "/v1/decisions", &decisions("GPU memory"));
    assert_eq!(good.status, 200, "{}", good.body);
    let r = post(&s, "/v1/decisions", &decisions(PANIC));
    assert_internal(&r, "decisions", "decision preparation failed");
    assert_still_serving(&s, &gate, "decisions");
    let again = post(&s, "/v1/decisions", &decisions("GPU memory"));
    assert_eq!(again.status, 200, "{}", again.body);
}

#[test]
fn an_empty_messages_list_is_a_400_in_the_error_shape_whatever_the_chat_format() {
    // the Nemotron template (the default fixture) and the Qwen3.8 template: one refusal, from validation, for both
    for (family, dir) in [("nemotron", common::fixture_dir()), ("qwen", common::qwen_fixture_dir())] {
        let s = start(Opts { dir: Some(dir), ..Default::default() });
        for (what, path, body) in [
            ("chat completions", "/v1/chat/completions", json!({"model": "mock", "messages": []})),
            ("chat completions, streamed", "/v1/chat/completions", json!({"model": "mock", "messages": [], "stream": true})),
            ("the render route", "/v1/chat/completions/render", json!({"model": "mock", "messages": []})),
        ] {
            let r = post(&s, path, &body);
            assert_eq!(r.status, 400, "{family}, {what}: {}", r.body);
            let v = r.json();
            assert_eq!(v["error"]["type"], "invalid_request_error", "{family}, {what}: {}", r.body);
            assert_eq!(v["error"]["param"], "messages", "{family}, {what}: {}", r.body);
            assert_eq!(v["error"]["code"], 400, "{family}, {what}: {}", r.body);
            assert_eq!(v["error"]["message"], "messages must contain at least one message", "{family}, {what}");
        }
        // one message is a conversation
        let r = post(
            &s,
            "/v1/chat/completions",
            &json!({"model": "mock", "max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]}),
        );
        assert_eq!(r.status, 200, "{family}: {}", r.body);
    }
}
