//! Images of a Mistral-format request through the whole server, from the request to the engine: each picture reaches the engine at the place
//! the prompt has it, on the path that encodes it and on the path that finds it in the feature cache, and is named by its own bytes.
//! The tokenizer file is a small one made here, the encoder and the model are stand-ins, the preprocessing is the family's. CPU only.

mod common;

use base64::Engine as _;
use common::Opts;
use gb_engine::mock::{Fault, MockBackend};
use gb_engine::{Backend, Drafter, Engine, EngineConfig, ImageSpan, NoDrafts, PrefillStep, RowOutput, RowRequest, ServeEngine};
use gb_model::error::ModelError;
use gb_model::serve::{EncodedImage, ImageEncoder, VisionService};
use gb_sched::{Admission, CostModel, ModelMemory};
use gb_server::http::VisionHandle;
use gb_server::tekken::SPLIT_PATTERN;
use gb_server::vision_cache::VisionFeatureCache;
use gb_vision::pixtral::Pixtral;
use gb_vision::preprocessor::{ImagePlan, ImagePreprocessor};
use gb_vision::{Preprocessed, Rgb, VisionError};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

const SPECIALS: [&str; 21] = [
    "<unk>",
    "<s>",
    "</s>",
    "<pad>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[IMG]",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "[THINK]",
    "[/THINK]",
];

/// A model folder with a tokenizer of the 256 bytes and the control tokens, removed when dropped.
struct Pack(PathBuf);

impl Pack {
    fn new(tag: &str) -> Pack {
        let dir = std::env::temp_dir().join(format!("rexl3-mistral-images-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let b64 = |b: u8| base64::engine::general_purpose::STANDARD.encode([b]);
        let tekken = json!({
            "config": {"pattern": SPLIT_PATTERN, "default_vocab_size": 256 + SPECIALS.len(), "default_num_special_tokens": SPECIALS.len(), "version": "v15"},
            "vocab": (0..=255u8).map(|b| json!({"rank": b, "token_bytes": b64(b), "token_str": null})).collect::<Vec<_>>(),
            "special_tokens": SPECIALS.iter().enumerate().map(|(i, s)| json!({"rank": i, "token_str": s, "is_control": true})).collect::<Vec<_>>(),
            "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
        });
        std::fs::write(dir.join("tekken.json"), tekken.to_string()).unwrap();
        std::fs::write(dir.join("config.json"), json!({"model_type": "mistral_v15", "eos_token_id": 2}).to_string()).unwrap();
        Pack(dir)
    }
}

impl Drop for Pack {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The family's preprocessing, with one pixel hash for every image: what a request with pictures made to collide would bring.
#[derive(Debug)]
struct OneHash(Pixtral);

impl ImagePreprocessor for OneHash {
    fn family(&self) -> &'static str {
        self.0.family()
    }
    fn id(&self) -> String {
        self.0.id()
    }
    fn decode(&self, bytes: &[u8]) -> Result<Rgb, VisionError> {
        self.0.decode(bytes)
    }
    fn plan(&self, width: usize, height: usize) -> Result<ImagePlan, VisionError> {
        self.0.plan(width, height)
    }
    fn preprocess(&self, img: &Rgb) -> Result<Preprocessed, VisionError> {
        Ok(Preprocessed { pixel_hash: 7, ..self.0.preprocess(img)? })
    }
}

/// Encodes a picture to its first sample, which tells one plain picture from another, and keeps the name each picture came with.
struct FirstSample(Arc<Mutex<Vec<u64>>>);

impl ImageEncoder for FirstSample {
    fn encode(&mut self, pre: &Preprocessed) -> Result<EncodedImage, ModelError> {
        self.0.lock().unwrap().push(pre.pixel_hash);
        let (rows, cols) = (pre.grid.1 / 2, pre.grid.2 / 2);
        Ok(EncodedImage { tokens: rows * (cols + 1), merged: (rows, cols), features: Arc::new(pre.patches[0]) })
    }
}

/// What the engine was given for one image: the prompt before it, its grid, what the encoder made of it, and its name.
#[derive(Clone, Debug, PartialEq)]
struct Seen {
    after: String,
    grid: (usize, usize),
    sample: u16,
    key: u64,
}

type Requests = Arc<Mutex<Vec<Vec<Seen>>>>;

struct Recorder {
    inner: MockBackend,
    seen: Requests,
}

impl Backend for Recorder {
    gb_engine::plain_hooks!(
        set_prefill_row_limit,
        step_budget,
        graph_counters,
        take_error,
        prefix_store,
        prefix_free_pages,
        full_row
    );
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn image_span_tokens(&self, (rows, cols): (usize, usize)) -> usize {
        rows * (cols + 1)
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.inner.prefill(slot, start, tokens, candidates)
    }
    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        if done == 0 {
            // the eight bytes of text before the image
            let text = |at: usize| {
                let bytes = prompt[at.saturating_sub(8)..at].iter().filter_map(|&t| t.checked_sub(SPECIALS.len() as u32));
                String::from_utf8(bytes.map(|b| b as u8).collect()).unwrap()
            };
            let seen = images.iter().map(|im| Seen {
                after: text(im.start),
                grid: im.merged,
                sample: *im.features.downcast_ref::<u16>().unwrap(),
                key: im.key,
            });
            self.seen.lock().unwrap().push(seen.collect());
        }
        self.inner.prefill_slice(slot, prompt, images, done, candidates)
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.inner.step(reqs, candidates)
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.inner.commit(slot, keep)
    }
    fn commit_path(&mut self, slot: usize, path: &[usize]) {
        self.inner.commit_path(slot, path)
    }
    fn release(&mut self, slot: usize) {
        self.inner.release(slot)
    }
}

struct Rig {
    server: common::Server,
    seen: Requests,
    encodes: Arc<Mutex<Vec<u64>>>,
    _pack: Pack,
}

fn rig(tag: &str) -> Rig {
    let pack = Pack::new(tag);
    let (seen, encodes) = (Requests::default(), Arc::new(Mutex::new(Vec::new())));
    let slot = Arc::new(OnceLock::new());
    slot.set(Arc::new(VisionService::new(Box::new(FirstSample(encodes.clone())), 4096))).unwrap();
    let vision = VisionHandle {
        slot,
        pp: Arc::new(OneHash(Pixtral::new(1540, 4096).unwrap())),
        cache: Arc::new(VisionFeatureCache::new(1 << 20, 4)),
        ..Default::default()
    };
    let (record, vocab) = (seen.clone(), 256 + SPECIALS.len());
    let make = Arc::new(move || {
        let mm = ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1024, state_bytes_per_slot: 1 << 20, activation_reserve: 0 };
        let engine = Engine::new(
            Recorder { inner: MockBackend::new(vocab, 1, Fault::None), seen: record.clone() },
            Admission::new(1u64 << 30, 0, mm, 1).unwrap(),
            EngineConfig { max_rows: 64, max_drafts: 0, cost: CostModel::from_table(vec![(1, 1.0), (64, 2.0)]), drafting: false },
            Box::new(|| Box::new(NoDrafts) as Box<dyn Drafter>),
        );
        Box::new(engine) as Box<dyn ServeEngine>
    });
    let server = common::start(Opts {
        slots: 1,
        dir: Some(pack.0.clone()),
        vision: Some(vision),
        engine: Some(make),
        ..Default::default()
    });
    Rig { server, seen, encodes, _pack: pack }
}

impl Rig {
    /// Sends `messages` and returns what the engine was given for its images.
    fn ask(&self, messages: Value) -> Vec<Seen> {
        let body = json!({"messages": messages, "max_tokens": 1});
        let r = common::http_timeout(self.server.port, "POST", "/v1/chat/completions", Some(&body), Duration::from_secs(60));
        assert_eq!(r.status, 200, "{}", r.body);
        self.seen.lock().unwrap().pop().expect("the engine took the prompt")
    }
}

/// A picture of one colour, `width` x `height`.
fn plain(width: usize, height: usize, colour: u8) -> Rgb {
    Rgb { width, height, data: vec![colour; width * height * 3] }
}

fn part(img: &Rgb) -> Value {
    let mut png = Vec::new();
    let mut enc = png::Encoder::new(&mut png, img.width as u32, img.height as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&img.data).unwrap();
    json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png))}})
}

/// Two calls whose results are pictures, sent in call order and in the reverse order: `(the messages, what the engine should see)`.
fn two_results(first: &Rgb, second: &Rgb) -> [Value; 2] {
    let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "look", "arguments": "{}"}});
    let result = |id: &str, text: &str, img: &Rgb| json!({"role": "tool", "tool_call_id": id, "content": [{"type": "text", "text": text}, part(img), {"type": "text", "text": "."}]});
    let (one, two) = (result("a1", "picture1", first), result("b2", "picture2", second));
    [[&one, &two], [&two, &one]].map(|[x, y]| {
        json!([
            {"role": "user", "content": "Look."},
            {"role": "assistant", "content": "", "tool_calls": [call("a1"), call("b2")]},
            x,
            y,
        ])
    })
}

/// Results that arrive in another order than their calls are laid out in call order, and each keeps its own picture: pictures of two
/// sizes, and of one size with two contents, encoded and then found in the feature cache.
#[test]
fn each_tool_result_keeps_its_own_picture() {
    let pp = Pixtral::new(1540, 4096).unwrap();
    let sample = |img: &Rgb| pp.preprocess(img).unwrap().patches[0];
    for (tag, first, second) in
        [("sizes", plain(84, 28, 10), plain(28, 56, 200)), ("contents", plain(56, 56, 10), plain(56, 56, 200))]
    {
        let rig = rig(tag);
        let cells = |img: &Rgb| pp.cells(img.width, img.height).unwrap();
        let want = [("picture1", cells(&first), sample(&first)), ("picture2", cells(&second), sample(&second))];
        assert_ne!(want[0].2, want[1].2);
        let mut keys = Vec::new();
        for (messages, path) in
            two_results(&first, &second).into_iter().rev().flat_map(|m| [(m.clone(), "encoded"), (m, "cached")])
        {
            let got = rig.ask(messages);
            let seen: Vec<_> = got.iter().map(|s| (s.after.as_str(), s.grid, s.sample)).collect();
            assert_eq!(seen, want, "{tag}, {path}");
            keys.push(got.iter().map(|s| s.key).collect::<Vec<_>>());
        }
        // the two pictures have one pixel hash here, and still two names, the same ones each time
        assert!(keys.iter().all(|k| *k == keys[0]) && keys[0][0] != keys[0][1], "{keys:?}");
        // the encoder, which may keep a cache of its own, knew them by the same names
        let mut encoded = rig.encodes.lock().unwrap().clone();
        assert_eq!(encoded.len(), 2, "only the first request encodes");
        encoded.sort();
        keys[0].sort();
        assert_eq!(encoded, keys[0]);
    }
}
