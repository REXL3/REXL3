//! The shared vision feature cache over HTTP: a repeated image is encoded once and its features are shared, not copied; the byte
//! budget bounds what the cache keeps; a request whose images are all held takes no preparation byte credit; and a feature-budget
//! refusal gives the least recently used entry back before the request is refused.
mod common;

use base64::Engine;
use common::{start, Opts};
use gb_model::{
    error::ModelError,
    serve::{EncodedImage, FeatureBudget, ImageEncoder, KeepRows, LeasedFeatures, VideoInput, VisionService},
};
use gb_server::{
    chat_format::{ChatFormat, VideoOptions},
    formats::nemotron_omni::OmniFormat,
    http::VisionHandle,
    preparation::{PreparationGate, PreparationLimits},
    vision::Limits,
    vision_cache::{digest, encoder_identity, Key, Stats, VisionFeatureCache},
    vision_ingress::{HttpsIngress, IngressPolicy},
};
use gb_vision::nemotron::NemotronPreprocessing;
use serde_json::{json, Value};
use std::any::Any;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex, OnceLock,
};
use std::time::Duration;

/// The qwen3.8 row width: a 256-token image is 256 x 5120 x 4 charged bytes, plus the entry overhead.
const OUT_HIDDEN: usize = 5120;
const ONE_ENTRY: u64 = 256 * OUT_HIDDEN as u64 * 4 + 512;

/// The features one encode produced. The test keeps each allocation so it can check the cache shares the very same one.
struct Feature(usize);

/// The refusal the real feature budgets give (`ModelError::Busy`, the same words the families use).
const FEATURE_REFUSAL: &str =
    "the memory for image features is in use (0 MiB free of 512 MiB, this image needs 8 MiB); retry shortly";

/// A mock tower: counts its calls, keeps every feature allocation it makes, and can refuse its next call with a `Busy` message.
struct Tower {
    calls: Arc<AtomicUsize>,
    made: Arc<Mutex<Vec<Arc<Feature>>>>,
    refuse_next: Arc<Mutex<Option<String>>>,
}

impl ImageEncoder for Tower {
    fn encode(&mut self, pre: &gb_vision::Preprocessed) -> Result<EncodedImage, ModelError> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let refusal = self.refuse_next.lock().unwrap().take();
        if let Some(message) = refusal {
            return Err(ModelError::Busy(message));
        }
        let features = Arc::new(Feature(n));
        self.made.lock().unwrap().push(features.clone());
        Ok(EncodedImage { tokens: pre.n_patches() / 4, merged: (pre.grid.1 / 2, pre.grid.2 / 2), features })
    }
}

struct Rig {
    server: common::Server,
    cache: Arc<VisionFeatureCache>,
    gate: Arc<PreparationGate>,
    calls: Arc<AtomicUsize>,
    made: Arc<Mutex<Vec<Arc<Feature>>>>,
    refuse_next: Arc<Mutex<Option<String>>>,
}

fn rig(cache: Arc<VisionFeatureCache>, gate_limits: PreparationLimits) -> Rig {
    let calls = Arc::new(AtomicUsize::new(0));
    let made = Arc::new(Mutex::new(Vec::new()));
    let refuse_next = Arc::new(Mutex::new(None));
    let slot = Arc::new(OnceLock::new());
    let tower = Tower { calls: calls.clone(), made: made.clone(), refuse_next: refuse_next.clone() };
    slot.set(Arc::new(VisionService::new(Box::new(tower), 4096))).unwrap();
    let gate = PreparationGate::new(gate_limits).unwrap();
    let vision = VisionHandle {
        slot,
        limits: Default::default(),
        pp: Arc::new(gb_vision::Preprocessing::qwen38()),
        gate: gate.clone(),
        ingress: HttpsIngress::new(IngressPolicy::default()).unwrap(),
        cache: cache.clone(),
    };
    let dir = common::qwen_fixture_dir();
    let format = Arc::new(FixtureFormat(gb_server::chat_format::FormatRegistry::builtin().open(&dir, None).unwrap()));
    let server = start(Opts { vision: Some(vision), format: Some(format), dir: Some(dir), ..Default::default() });
    Rig { server, cache, gate, calls, made, refuse_next }
}

/// The chat template is the real Qwen one; only the fixture's token ids differ from the pack (the same wrapper `vision_flow` uses).
struct FixtureFormat(Box<dyn gb_server::chat_format::ChatFormat>);
impl gb_server::chat_format::ChatFormat for FixtureFormat {
    fn id(&self) -> &'static str {
        self.0.id()
    }
    fn render(
        &self,
        m: &Value,
        k: &serde_json::Map<String, Value>,
    ) -> Result<gb_server::chat_format::RenderedChat, gb_server::template::TemplateError> {
        self.0.render(m, k)
    }
    fn render_bounded(
        &self,
        m: &Value,
        k: &serde_json::Map<String, Value>,
        max_bytes: usize,
    ) -> Result<gb_server::chat_format::RenderedChat, gb_server::template::TemplateError> {
        self.0.render_bounded(m, k, max_bytes)
    }
    fn starts_in_reasoning(&self, p: &str) -> bool {
        self.0.starts_in_reasoning(p)
    }
    fn tool_syntax(&self) -> gb_server::tools::ToolSyntax {
        self.0.tool_syntax()
    }
    fn check_media(&self, m: &Value, allow: bool) -> Result<(), gb_server::api::ApiError> {
        self.0.check_media(m, allow)
    }
    fn is_image_part(&self, p: &Value) -> bool {
        self.0.is_image_part(p)
    }
    fn image_placeholder(&self, t: &gb_server::tokenizer::Tok) -> Result<(u32, &'static str), String> {
        t.token_to_id("<|image_pad|>").map(|id| (id, "<|image_pad|>")).ok_or_else(|| "fixture missing image pad".into())
    }
    fn serves_images(&self) -> bool {
        true
    }
}

fn check_png() -> Vec<u8> {
    std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/vision/check_512x512.png")).unwrap()
}

/// The same picture with one extra private ancillary chunk: identical pixels, different bytes.
fn with_private_chunk(original: &[u8]) -> Vec<u8> {
    let mut png = original[..original.len() - 12].to_vec(); // everything before the IEND chunk
    let start = png.len();
    png.extend_from_slice(&0u32.to_be_bytes());
    png.extend_from_slice(b"vpAg");
    let crc = crc32fast::hash(&png[start + 4..]);
    png.extend_from_slice(&crc.to_be_bytes());
    png.extend_from_slice(&original[original.len() - 12..]);
    png
}

fn data_uri(bytes: &[u8]) -> String {
    format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes))
}

/// Turn `1 + follow_ups` of one conversation: the image in the first user message (so every later turn repeats it), then
/// `follow_ups` rounds of an assistant answer and a new question.
fn turns(uri: &str, follow_ups: usize) -> Value {
    let mut messages = vec![json!({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": uri}},
        {"type": "text", "text": "What is this?"},
    ]})];
    for i in 0..follow_ups {
        messages.push(json!({"role": "assistant", "content": "A test pattern."}));
        messages.push(json!({"role": "user", "content": format!("Question {i}?")}));
    }
    json!({"messages": messages, "max_tokens": 2, "chat_template_kwargs": {"enable_thinking": false}})
}

fn post(port: u16, body: &Value) -> common::Reply {
    common::http_timeout(port, "POST", "/v1/chat/completions", Some(body), Duration::from_secs(60))
}

fn key_of(png: &[u8]) -> Key {
    let pp = gb_vision::Preprocessing::qwen38();
    Key { content: digest(png), encoder: encoder_identity(&pp, 4096, 4096) }
}

#[test]
fn three_turns_with_one_image_encode_it_once_and_share_the_features() {
    let cache = Arc::new(VisionFeatureCache::new(256 << 20, OUT_HIDDEN));
    let r = rig(cache.clone(), Default::default());
    let png = check_png();
    for (turn, follow_ups) in [0, 1, 2].into_iter().enumerate() {
        let reply = post(r.server.port, &turns(&data_uri(&png), follow_ups));
        assert_eq!(reply.status, 200, "turn {}: {}", turn + 1, reply.body);
    }
    assert_eq!(r.calls.load(Ordering::SeqCst), 1, "the tower encodes the image once across the three turns");
    assert_eq!(cache.stats(), Stats { hits: 2, misses: 1, evictions: 0, bytes: ONE_ENTRY, entries: 1 });
    let held = cache.peek(&key_of(&png)).expect("the image is held");
    assert_eq!((held.tokens, held.merged), (256, (16, 16)));
    let made = r.made.lock().unwrap();
    let encoded: Arc<dyn Any + Send + Sync> = made[0].clone();
    assert_eq!(made.len(), 1);
    assert!(Arc::ptr_eq(&held.features, &encoded), "a hit hands out the encoder's own feature allocation");
    drop(made);
    let (status, metrics) = common::http(r.server.port, "GET", "/metrics", None);
    assert_eq!(status, 200);
    for line in [
        "rexl3_vision_cache_hits_total 2".to_string(),
        "rexl3_vision_cache_misses_total 1".to_string(),
        "rexl3_vision_cache_evictions_total 0".to_string(),
        format!("rexl3_vision_cache_bytes {ONE_ENTRY}"),
    ] {
        assert!(metrics.lines().any(|l| l == line), "{line} missing from /metrics");
    }
}

#[test]
fn different_bytes_miss_even_when_the_pixels_are_the_same() {
    let cache = Arc::new(VisionFeatureCache::new(256 << 20, OUT_HIDDEN));
    let r = rig(cache.clone(), Default::default());
    let (a, b) = (check_png(), with_private_chunk(&check_png()));
    assert_ne!(a, b);
    assert_eq!(post(r.server.port, &turns(&data_uri(&a), 0)).status, 200);
    assert_eq!(post(r.server.port, &turns(&data_uri(&b), 0)).status, 200);
    assert_eq!(r.calls.load(Ordering::SeqCst), 2, "the second byte stream is a second encode");
    assert_eq!(post(r.server.port, &turns(&data_uri(&a), 0)).status, 200);
    assert_eq!(r.calls.load(Ordering::SeqCst), 2, "the first stream is still held");
    assert_eq!((cache.stats().misses, cache.stats().hits, cache.stats().entries), (2, 1, 2));
}

#[test]
fn the_byte_budget_evicts_the_least_recently_used_image_and_stays_within_it() {
    let budget = 6 << 20; // one 256-token entry fits, two do not
    assert!(ONE_ENTRY <= budget && 2 * ONE_ENTRY > budget);
    let cache = Arc::new(VisionFeatureCache::new(budget, OUT_HIDDEN));
    let r = rig(cache.clone(), Default::default());
    let (a, b) = (data_uri(&check_png()), data_uri(&with_private_chunk(&check_png())));
    assert_eq!(post(r.server.port, &turns(&a, 0)).status, 200);
    assert_eq!(post(r.server.port, &turns(&b, 0)).status, 200, "b evicts a");
    assert_eq!(cache.stats().evictions, 1);
    assert_eq!(post(r.server.port, &turns(&a, 0)).status, 200, "a is encoded again");
    assert_eq!(r.calls.load(Ordering::SeqCst), 3);
    let s = cache.stats();
    assert_eq!((s.entries, s.evictions, s.hits), (1, 2, 0));
    assert!(s.bytes <= budget, "the cache holds {} bytes, over its {budget}-byte budget", s.bytes);
}

#[test]
fn concurrent_identical_requests_are_answered_safely_and_counted_once_per_image() {
    let cache = Arc::new(VisionFeatureCache::new(256 << 20, OUT_HIDDEN));
    let r = rig(cache.clone(), Default::default());
    let body = turns(&data_uri(&check_png()), 0);
    let port = r.server.port;
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let body = body.clone();
            std::thread::spawn(move || post(port, &body))
        })
        .collect();
    for t in threads {
        let reply = t.join().unwrap();
        assert_eq!(reply.status, 200, "{}", reply.body);
    }
    let s = cache.stats();
    assert_eq!(s.hits + s.misses, 4, "each of the four requests looked its one image up exactly once");
    assert_eq!((s.entries, s.bytes), (1, ONE_ENTRY));
    assert!((1..=4).contains(&r.calls.load(Ordering::SeqCst)));
    assert_eq!(r.gate.active_bytes(), 0, "no preparation bytes are left held");
}

#[test]
fn a_request_whose_images_are_all_held_takes_no_preparation_bytes() {
    // a gate that no cold image can pass: one 4096-token image's job needs 1.125 GiB of preparation bytes
    let tiny = PreparationLimits { bytes: 1 << 20, ..Default::default() };
    let cache = Arc::new(VisionFeatureCache::new(256 << 20, OUT_HIDDEN));
    let png = check_png();
    // the entry the encoder would have made for these bytes, under the identity the request computes
    cache.insert(key_of(&png), 256, (16, 16), Arc::new(()), 7);
    let r = rig(cache.clone(), tiny);
    let held = post(r.server.port, &turns(&data_uri(&png), 0));
    assert_eq!(held.status, 200, "{}", held.body);
    assert_eq!(r.calls.load(Ordering::SeqCst), 0, "a hit never reaches the tower");
    assert_eq!(cache.stats().hits, 1);
    assert_eq!(r.gate.active_bytes(), 0);
    assert_eq!(r.gate.rejected.load(Ordering::SeqCst), 0, "the hit was not refused by the gate");
    // the same gate refuses an image the cache does not hold: the byte credit a cold job needs is larger than the gate
    let cold = post(r.server.port, &turns(&data_uri(&with_private_chunk(&png)), 0));
    assert_eq!(cold.status, 503, "{}", cold.body);
    assert!(cold.body.contains("server_overloaded"), "{}", cold.body);
    assert_eq!(r.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn a_refused_encode_gives_back_the_least_recently_used_entry_and_then_succeeds() {
    let cache = Arc::new(VisionFeatureCache::new(6 << 20, OUT_HIDDEN));
    let r = rig(cache.clone(), Default::default());
    let (a, b) = (data_uri(&check_png()), data_uri(&with_private_chunk(&check_png())));
    assert_eq!(post(r.server.port, &turns(&a, 0)).status, 200);
    *r.refuse_next.lock().unwrap() = Some(FEATURE_REFUSAL.into());
    let reply = post(r.server.port, &turns(&b, 0));
    assert_eq!(reply.status, 200, "the refusal gave a's features back and the retry fit: {}", reply.body);
    assert_eq!(r.calls.load(Ordering::SeqCst), 3, "a, then b refused, then b");
    assert_eq!(cache.stats().evictions, 1);
    assert_eq!(cache.stats().entries, 1);
}

#[test]
fn a_refused_encode_with_nothing_held_is_still_refused() {
    let cache = Arc::new(VisionFeatureCache::new(256 << 20, OUT_HIDDEN));
    let r = rig(cache.clone(), Default::default());
    *r.refuse_next.lock().unwrap() = Some(FEATURE_REFUSAL.into());
    let reply = post(r.server.port, &turns(&data_uri(&check_png()), 0));
    assert_eq!(reply.status, 503, "{}", reply.body);
    assert!(reply.body.contains("server_overloaded"), "{}", reply.body);
    // the lookup that found nothing is a miss; with nothing held there is nothing to give back, and nothing is stored
    assert_eq!(cache.stats(), Stats { misses: 1, ..Stats::default() });
}

#[test]
fn a_refusal_that_is_not_about_feature_memory_keeps_the_cache_and_is_not_retried() {
    let cache = Arc::new(VisionFeatureCache::new(256 << 20, OUT_HIDDEN));
    let r = rig(cache.clone(), Default::default());
    let (a, b) = (data_uri(&check_png()), data_uri(&with_private_chunk(&check_png())));
    assert_eq!(post(r.server.port, &turns(&a, 0)).status, 200);
    *r.refuse_next.lock().unwrap() = Some("the Prefill side waited 5 s for the lent prefill scratch; retry shortly".into());
    let reply = post(r.server.port, &turns(&b, 0));
    assert_eq!(reply.status, 503, "{}", reply.body);
    assert_eq!(r.calls.load(Ordering::SeqCst), 2, "a, then b refused once: no retry");
    let s = cache.stats();
    assert_eq!((s.entries, s.evictions), (1, 0), "a stays held");
}

#[test]
fn a_zero_budget_turns_the_cache_off_and_every_turn_is_encoded() {
    let cache = Arc::new(VisionFeatureCache::new(0, OUT_HIDDEN));
    let r = rig(cache.clone(), Default::default());
    let uri = data_uri(&check_png());
    for follow_ups in [0, 1, 2] {
        assert_eq!(post(r.server.port, &turns(&uri, follow_ups)).status, 200);
    }
    assert_eq!(r.calls.load(Ordering::SeqCst), 3);
    assert_eq!(cache.stats(), Stats::default());
    let (_, metrics) = common::http(r.server.port, "GET", "/metrics", None);
    for line in [
        "rexl3_vision_cache_hits_total 0",
        "rexl3_vision_cache_misses_total 0",
        "rexl3_vision_cache_evictions_total 0",
        "rexl3_vision_cache_bytes 0",
    ] {
        assert!(metrics.lines().any(|l| l == line), "{line} missing from /metrics");
    }
}

/// The Nemotron format's model folder for the video path on the mock engine: the committed template and config and a small tokenizer
/// of the chat tokens (as `nemotron_omni_video_http` builds).
fn nemotron_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("rexl3-vision-cache-nemotron-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let added = |id: u32, content: &str| {
            json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true})
        };
        let specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<image>", "<img>", "</img>"];
        let tokenizer = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": specials.iter().enumerate().map(|(i, s)| added(3 + i as u32, s)).collect::<Vec<_>>(),
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "a": 1, "b": 2}, "unk_token": "[UNK]"}
        });
        std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        std::fs::write(dir.join("generation_config.json"), r#"{"eos_token_id": [100000], "temperature": 1.0}"#).unwrap();
        let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
        for (from, to) in [
            ("nemotron_omni/chat_template.jinja", "chat_template.jinja"),
            ("nemotron_omni/config.json", "config.json"),
            ("nemotron_omni/vision_pre/preprocessor_config.json", "preprocessor_config.json"),
        ] {
            std::fs::copy(testdata.join(from), dir.join(to)).unwrap();
        }
        dir
    })
    .clone()
}

/// The Nemotron row, in values (bf16 on the device), and the feature bytes of one 256-row tubelet or picture.
const NEMO_WIDTH: usize = 4096;
const FEATURE_UNIT: u64 = 256 * NEMO_WIDTH as u64 * 2;

/// A 512 x 512 picture as PNG bytes. `n` picks the pattern, so each `n` is a different image with its own digest.
fn picture(n: usize) -> Vec<u8> {
    let data: Vec<u8> = (0..512 * 512 * 3).map(|k| ((k * 7 + n * 31) % 251) as u8).collect();
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, 512, 512);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&data).unwrap();
    }
    out
}

/// The key the server computes for an image of the Nemotron format on the rig (its preprocessing, the rig's 3,328-token limits).
fn nemotron_key(bytes: &[u8]) -> Key {
    Key { content: digest(bytes), encoder: encoder_identity(&NemotronPreprocessing::default(), 3328, 3328) }
}

/// A question about one video: its frames (two frames make one tubelet).
fn video_turn(frames: &[String]) -> Value {
    json!({
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What happens in this clip?"},
            {"type": "video_url", "video_url": {"url": frames}},
        ]}],
        "max_tokens": 2,
        "chat_template_kwargs": {"enable_thinking": false},
    })
}

/// A tower with a real feature budget, as the families' encoders have: an image or a tubelet takes its bytes from the budget and keeps
/// the permit in its features, so a cached picture holds its memory until it is evicted and its last request has ended.
struct BudgetTower {
    budget: Arc<FeatureBudget>,
}

/// The refusal a family's encoder gives when its feature budget is spent: the words the cache's relief keys on.
fn feature_busy(budget: &FeatureBudget) -> ModelError {
    ModelError::Busy(format!(
        "the memory for image features is in use ({} MiB free of {} MiB); retry shortly",
        budget.free() >> 20,
        budget.total() >> 20
    ))
}

impl ImageEncoder for BudgetTower {
    fn encode(&mut self, _pre: &gb_vision::Preprocessed) -> Result<EncodedImage, ModelError> {
        let permit = self.budget.acquire(FEATURE_UNIT).ok_or_else(|| feature_busy(&self.budget))?;
        Ok(EncodedImage { tokens: 256, merged: (16, 16), features: Arc::new(LeasedFeatures::new(Feature(0), permit)) })
    }

    fn encode_video(&mut self, video: &VideoInput<'_>, _keep: Option<KeepRows<'_>>) -> Result<Vec<EncodedImage>, ModelError> {
        // no pruning: one tubelet of 256 rows per pair of frames, each with its own permit, all or nothing
        let (w, h) = video.canvas;
        let tokens = (w / 16) * (h / 16) / 4;
        let mut permits = Vec::new();
        for _ in 0..video.frames.len().div_ceil(2) {
            permits.push(self.budget.acquire(tokens as u64 * NEMO_WIDTH as u64 * 2).ok_or_else(|| feature_busy(&self.budget))?);
        }
        Ok(permits
            .into_iter()
            .map(|permit| EncodedImage {
                tokens,
                merged: (h / 32, w / 32),
                features: Arc::new(LeasedFeatures::new(Feature(1), permit)),
            })
            .collect())
    }
}

/// The Nemotron format with video on, a tower over `budget` and the image cache `cache`, on the mock engine.
fn nemotron_server(cache: Arc<VisionFeatureCache>, budget: Arc<FeatureBudget>) -> common::Server {
    let template = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/nemotron_omni/chat_template.jinja");
    let mut format = OmniFormat::new(&std::fs::read_to_string(template).unwrap())
        .unwrap()
        .with_preprocessing(NemotronPreprocessing::default());
    format.enable_video(&VideoOptions::default()).unwrap();
    let slot = Arc::new(OnceLock::new());
    slot.set(Arc::new(VisionService::new(Box::new(BudgetTower { budget }), 3328))).unwrap();
    let vision = VisionHandle {
        slot,
        limits: Limits { max_tokens_per_image: 3328, ..Limits::default() },
        pp: Arc::new(NemotronPreprocessing::default()),
        gate: PreparationGate::new(Default::default()).unwrap(),
        ingress: HttpsIngress::new(IngressPolicy::default()).unwrap(),
        cache,
    };
    let format: Arc<dyn gb_server::chat_format::ChatFormat> = Arc::new(format);
    start(Opts { dir: Some(nemotron_dir()), vision: Some(vision), format: Some(format), ..Default::default() })
}

/// Waits, up to ten seconds, until `cond` holds: a finished request lets go of its features a moment after its reply.
fn settle(what: &str, cond: impl Fn() -> bool) {
    let until = std::time::Instant::now() + Duration::from_secs(10);
    while !cond() {
        assert!(std::time::Instant::now() < until, "{what} did not settle");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn a_video_is_served_when_the_cached_images_hold_the_whole_feature_budget() {
    // four pictures fill the feature budget and the cache keeps all four (the byte budget is not the limit here)
    let budget = FeatureBudget::new(4 * FEATURE_UNIT);
    let cache = Arc::new(VisionFeatureCache::new(256 << 20, NEMO_WIDTH));
    let r = nemotron_server(cache.clone(), budget.clone());
    let pictures: Vec<Vec<u8>> = (0..4).map(picture).collect();
    for (n, bytes) in pictures.iter().enumerate() {
        let reply = post(r.port, &turns(&data_uri(bytes), 0));
        assert_eq!(reply.status, 200, "picture {n}: {}", reply.body);
    }
    settle("the finished requests' features", || {
        pictures.iter().all(|p| cache.peek(&nemotron_key(p)).is_some_and(|e| Arc::strong_count(&e.features) == 1))
    });
    assert_eq!((cache.stats().entries, budget.free()), (4, 0), "the cached pictures hold the whole feature budget");
    // a video of two frames is one tubelet: the cache gives its least recently used picture back, and the video is served
    let frames = [data_uri(&picture(10)), data_uri(&picture(11))];
    let reply = post(r.port, &video_turn(&frames));
    assert_eq!(reply.status, 200, "the video was refused with the cache holding the budget: {}", reply.body);
    assert_eq!((cache.stats().evictions, cache.stats().entries), (1, 3));
    assert!(cache.peek(&nemotron_key(&pictures[0])).is_none(), "the least recently used picture went first");
}

#[test]
fn a_video_is_still_refused_when_nothing_in_the_cache_can_give_its_features_back() {
    // the budget is held by a permit the cache does not own: there is nothing to give back, so the refusal stands
    let budget = FeatureBudget::new(FEATURE_UNIT);
    let _held = budget.acquire(FEATURE_UNIT).unwrap();
    let cache = Arc::new(VisionFeatureCache::new(256 << 20, NEMO_WIDTH));
    let r = nemotron_server(cache.clone(), budget.clone());
    let frames = [data_uri(&picture(10)), data_uri(&picture(11))];
    let reply = post(r.port, &video_turn(&frames));
    assert_eq!(reply.status, 503, "{}", reply.body);
    assert!(reply.header("retry-after").is_some(), "{:?}", reply.headers);
    assert_eq!(cache.stats(), Stats::default(), "an empty cache gives nothing back");
}
