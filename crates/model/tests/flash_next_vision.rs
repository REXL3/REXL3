//! Qwen3.8-Flash-Next vision (`vision_flash_next`): the component is built, and its preprocessing is Qwen3.8's. The memory model
//! prices the features at the 2560-wide rows. The backend's multimodal prefill hands the runtime exact rope positions and splices
//! (a recording runtime checks every call), malformed image spans are refused before any device work, and the tower's config check
//! accepts the 2560 and 5120 widths and refuses a mismatch.
//!
//! The last test runs the real pack's tower and a multimodal forward on the GPU. It is `#[ignore]`d and skips unless
//! `REXL3_TEST_TARGET_PACK` names a Flash-Next pack directory:
//!
//!     REXL3_TEST_TARGET_PACK=<dir> cargo test --release -p gb-model --test flash_next_vision -- --ignored --nocapture

use std::sync::{Arc, Mutex};

use gb_engine::{Backend, ImageSpan};
use gb_model::error::ModelError;
use gb_model::families::qwen_flash_next::backend::{FlashNextBackend, FlashNextRuntime, ImageRows, ImageSplice};
use gb_model::families::qwen_flash_next::memory::counted_vision_reserve;
use gb_model::family::{Registry, BUILT_COMPONENTS};
use gb_model::forward::{Candidates, PrefillPath};
use gb_model::memory::{MemoryOptions, VisionOptions};
use gb_model::mrope::Run;
use gb_model::rows::RowBatch;
use gb_model::serve::ServeOptions;
use gb_model::vision;

const FLASH_NEXT_CONFIG: &str = include_str!("../../../testdata/qwen_flash_next/config.json");

/// The placeholder token id of the image spans in the mock prompts.
const IMG: u32 = 99;

/// A pack directory holding this config, under the system temp dir.
fn temp_pack(name: &str, config: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rexl3-flash-next-vision-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config).unwrap();
    dir
}

#[test]
fn flash_next_vision_component_is_built_and_provides_qwen38_preprocessor() {
    use gb_vision::preprocessor::ImagePreprocessor;
    assert!(BUILT_COMPONENTS.contains(&"vision_flash_next"), "the family registry names the component as built");
    let dir = temp_pack("component", FLASH_NEXT_CONFIG);
    let (fam, plan) = Registry::global().probe(&dir).unwrap();
    assert_eq!(fam.id(), "qwen_flash_next");
    assert_eq!(plan.unbuilt_vision(), None, "images are served, so the plan names no unbuilt vision component");
    assert!(plan.missing_components().is_empty());
    let o = ServeOptions::new(dir.clone());
    let pre = fam.image_preprocessor(&dir, &o).unwrap().expect("a preprocessor for the built tower");
    let qwen38 = gb_vision::Preprocessing::qwen38();
    assert_eq!((pre.family(), pre.id()), (qwen38.family(), qwen38.id()), "Flash-Next images are prepared as Qwen3.8's are");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn flash_next_capabilities_offer_the_built_vision_tower_at_whole_widths() {
    let cap = gb_model::capabilities::family("qwen_flash_next").expect("the Flash-Next family is described");
    assert!(cap.servable, "the text engine is built: the family is servable");
    let (_, vision) = cap.roles.iter().find(|(role, _)| *role == "vision").expect("a vision role is declared");
    assert!(vision.reason.is_none(), "the built tower declares no reason it is unservable");
    assert!(!vision.keep_precision && !vision.widths.is_empty(), "the tower is an EXL3 pack: its whole widths are offered");
    assert!(vision.widths.iter().all(|w| w.fract() == 0.0), "whole widths only, as the Qwen3.8 tower");
}

#[test]
fn flash_next_memory_model_prices_vision_with_2560_out_hidden() {
    let dir = temp_pack("memory", FLASH_NEXT_CONFIG);
    let (_, plan) = Registry::global().probe(&dir).unwrap();
    let text = plan.memory_profile(&MemoryOptions { vision: None, ..MemoryOptions::serving_defaults() }).unwrap();
    let with = plan
        .memory_profile(&MemoryOptions { vision: Some(VisionOptions::SERVER_DEFAULT), ..MemoryOptions::serving_defaults() })
        .unwrap();

    assert!(text.vision().is_none(), "text-only planning prices no vision component");
    let v = with.vision().expect("the vision component is priced");
    assert_eq!(v.feature_bytes_per_image, 4096 * 2560 * 2, "4096 tokens of 2560-wide bf16 rows: 20 MiB per image");
    assert!(v.weight_bytes.is_none(), "the tower's weights are measured at load, not predicted");
    assert!(v.encoder_scratch_bytes > 0);

    // pricing the vision component moves none of the text figures
    assert_eq!(text.state_bytes_per_seq(), with.state_bytes_per_seq());
    assert_eq!(text.kv_page_bytes(), with.kv_page_bytes());
    assert_eq!(text.scratch_bytes(), with.scratch_bytes());
    assert_eq!(text.activation_floor(), with.activation_floor());

    // the feature reserve is `slots x images` buffers while a tower is loaded, and nothing without one
    let images = VisionOptions::SERVER_DEFAULT.concurrent_images(2);
    let reserve = counted_vision_reserve(&with, Some(VisionOptions::SERVER_DEFAULT), true, 2).unwrap();
    assert_eq!(reserve, with.vision_reserve_bytes(0, images).unwrap());
    assert!(reserve >= images * 4096 * 2560 * 2, "the reserve holds every concurrent image's features");
    assert_eq!(counted_vision_reserve(&with, Some(VisionOptions::SERVER_DEFAULT), false, 2).unwrap(), 0);
    assert_eq!(counted_vision_reserve(&with, None, true, 2).unwrap(), 0);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn vision_tower_config_check_accepts_2560_and_5120_and_rejects_mismatch() {
    let flash: serde_json::Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
    let flash_json = flash.to_string();
    vision::check_config_with_out_hidden(&flash_json, 2560).expect("Flash-Next's tower is 2560 wide");
    assert!(vision::check_config_with_out_hidden(&flash_json, 5120).is_err(), "a 2560 tower is not the 5120 one");

    let mut dense = flash.clone();
    dense["vision_config"]["out_hidden_size"] = serde_json::json!(5120);
    let dense_json = dense.to_string();
    vision::check_config(&dense_json).expect("the dense Qwen3.8 tower is 5120 wide");
    vision::check_config_with_out_hidden(&dense_json, 5120).expect("the same check, with the width given");
    assert!(vision::check_config_with_out_hidden(&dense_json, 2560).is_err());

    // a different tower (another depth) fails loudly, whatever the width
    let mut other = flash.clone();
    other["vision_config"]["depth"] = serde_json::json!(24);
    assert!(vision::check_config_with_out_hidden(&other.to_string(), 2560).is_err(), "a different tower is refused");
}

/// M4 (reviewer's config-vs-processor question): the shipped pack's `config.json` and the hardcoded `Preprocessing::qwen38()` agree
/// on every geometry the config names — patch 16, merge 2, temporal 2, a 2560-wide merger, 2304 positions, and the interleaved M-RoPE
/// sections 11/11/10 at `partial_rotary_factor` 0.25 (64 of 256 dims, which `attn_prep_mrope` hardcodes as H<33/W<30 and QSA's kernel
/// as `RD = 64`). The pixel limits and the chat template are NOT in this config (`preprocessor_config.json` is absent): the min/max
/// pixels are Qwen3.8's defaults and the template is the server's, both unverified against a Flash-Next reference processor.
#[test]
fn flash_next_config_agrees_with_the_qwen38_preprocessor_and_mrope_sections() {
    let c: serde_json::Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
    let v = &c["vision_config"];
    let pre = gb_vision::Preprocessing::qwen38();
    assert_eq!(v["patch_size"].as_u64().unwrap() as usize, pre.patch_size, "patch 16");
    assert_eq!(v["spatial_merge_size"].as_u64().unwrap() as usize, pre.merge_size, "merge 2");
    assert_eq!(v["temporal_patch_size"].as_u64().unwrap() as usize, pre.temporal_patch_size, "temporal 2");
    assert_eq!(v["out_hidden_size"].as_u64().unwrap(), 2560, "the 2560-wide merger");
    assert_eq!(v["num_position_embeddings"].as_u64().unwrap(), 2304);

    let t = &c["text_config"];
    let r = &t["rope_parameters"];
    let sections: Vec<u64> = r["mrope_section"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    assert_eq!(sections, vec![11, 11, 10], "the sections `attn_prep_mrope` hardcodes");
    assert_eq!(r["mrope_interleaved"].as_bool(), Some(true));
    let head_dim = t["head_dim"].as_u64().unwrap() as usize;
    let rotary = (head_dim as f64 * r["partial_rotary_factor"].as_f64().unwrap()) as usize;
    assert_eq!(rotary, 64, "64 rotary dims: QSA's `RD`");
    assert_eq!(rotary, sections.iter().sum::<u64>() as usize * 2, "11 + 11 + 10 pairs = 64 dims");
    assert_eq!(r["rope_theta"].as_f64().unwrap(), 10_000_000.0);
    assert_eq!(c["image_token_id"].as_u64().unwrap(), 248_056);

    // the pixel limits are not in this config, so the Qwen3.8 defaults stand (unverified against a Flash-Next processor)
    assert!(v.get("min_pixels").is_none() && v.get("max_pixels").is_none());
    assert_eq!((pre.min_pixels, pre.max_pixels), (65_536, 16_777_216));
}

/// What the recording runtime was asked, in call order. Splices are `(dst_row, src_row, n, tag)`; the tag is the image's features.
#[derive(Debug, Clone, PartialEq)]
enum Call {
    Begin(usize),
    /// The prompt's image runs, as `(start, rows, cols)`.
    Runs(usize, Vec<(usize, usize, usize)>),
    Delta(usize, i32),
    Chunk {
        first: usize,
        rows: usize,
        rope3: Option<Vec<i32>>,
        splices: Vec<(usize, usize, usize, u32)>,
        want: bool,
    },
    Mtp {
        first: usize,
        len: usize,
        next: Option<u32>,
        rope3: Option<Vec<i32>>,
        splices: Vec<(usize, usize, usize, u32)>,
    },
    TextChunk {
        first: usize,
        rows: usize,
        want: bool,
    },
    TextMtp {
        first: usize,
        len: usize,
        next: Option<u32>,
    },
}

type Log = Arc<Mutex<Vec<Call>>>;

/// A runtime that records every call and decodes nothing: the backend's scheduling is what the tests check.
struct Recorder {
    log: Log,
}

fn splices_of(splices: &[ImageSplice<'_>]) -> Vec<(usize, usize, usize, u32)> {
    splices
        .iter()
        .map(|op| (op.dst_row, op.src_row, op.n, *op.features.downcast_ref::<u32>().expect("the test's image tag")))
        .collect()
}

fn candidates(count: usize) -> Candidates {
    Candidates { rows: 1, count, ids: (0..count as i32).collect(), vals: vec![0.0; count] }
}

impl FlashNextRuntime for Recorder {
    fn vocab_size(&self) -> usize {
        256
    }
    fn has_mtp(&self) -> bool {
        true
    }
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.log.lock().unwrap().push(Call::Begin(slot));
        Ok(())
    }
    fn end_slot(&mut self, _slot: usize) {}
    fn set_rope_delta(&mut self, slot: usize, delta: i32) {
        self.log.lock().unwrap().push(Call::Delta(slot, delta));
    }
    fn set_image_runs(&mut self, slot: usize, runs: &[Run]) {
        assert!(runs.iter().all(|r| r.tokens == r.rows * r.cols));
        self.log.lock().unwrap().push(Call::Runs(slot, runs.iter().map(|r| (r.start, r.rows, r.cols)).collect()));
    }
    fn prefill_chunk(&mut self, b: &RowBatch, _path: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        self.log.lock().unwrap().push(Call::TextChunk { first: b.positions[0] as usize, rows: b.rows, want: want.is_some() });
        Ok(want.map(candidates))
    }
    fn prefill_chunk_mm(
        &mut self,
        b: &RowBatch,
        _path: PrefillPath,
        want: Option<usize>,
        rope3: Option<&[i32]>,
        splices: &[ImageSplice<'_>],
    ) -> Result<Option<Candidates>, ModelError> {
        self.log.lock().unwrap().push(Call::Chunk {
            first: b.positions[0] as usize,
            rows: b.rows,
            rope3: rope3.map(<[i32]>::to_vec),
            splices: splices_of(splices),
            want: want.is_some(),
        });
        Ok(want.map(candidates))
    }
    fn mtp_after_prefill(
        &mut self,
        _slot: usize,
        first: usize,
        chunk: &[u32],
        next: Option<u32>,
        _path: PrefillPath,
    ) -> Result<(), ModelError> {
        self.log.lock().unwrap().push(Call::TextMtp { first, len: chunk.len(), next });
        Ok(())
    }
    fn mtp_after_prefill_mm(
        &mut self,
        _slot: usize,
        first: usize,
        chunk: &[u32],
        next: Option<u32>,
        _path: PrefillPath,
        rows: ImageRows<'_>,
    ) -> Result<(), ModelError> {
        self.log.lock().unwrap().push(Call::Mtp {
            first,
            len: chunk.len(),
            next,
            rope3: rows.rope3.map(<[i32]>::to_vec),
            splices: splices_of(rows.splices),
        });
        Ok(())
    }
    fn window_candidates(&mut self, _b: &RowBatch, _count: usize) -> Result<Candidates, ModelError> {
        Err(ModelError::Request("the recording runtime decodes nothing".into()))
    }
    fn commit(&mut self, _slot: usize, _keep: usize) {}
    fn flush(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    fn mtp_propose(&mut self, _slot: usize, _tokens: &[u32], _k: usize) -> Result<Vec<u32>, ModelError> {
        Ok(Vec::new())
    }
}

fn backend(chunk: usize, mtp_k: usize) -> (FlashNextBackend<Recorder>, Log) {
    let log: Log = Arc::default();
    (FlashNextBackend::with_runtime(Recorder { log: log.clone() }, chunk, mtp_k, false), log)
}

/// An image of `grid` placeholder tokens at `start`, whose features are the tag `tag`.
fn image(start: usize, grid: (usize, usize), tag: u32) -> ImageSpan {
    ImageSpan { start, tokens: grid.0 * grid.1, merged: grid, features: Arc::new(tag), key: 1 + tag as u64 }
}

/// A prompt of `n` tokens: placeholders where the spans are, text elsewhere.
fn prompt(spans: &[ImageSpan], n: usize) -> Vec<u32> {
    (0..n).map(|i| if spans.iter().any(|s| i >= s.start && i < s.start + s.tokens) { IMG } else { 10 + i as u32 }).collect()
}

/// Drive `prefill_slice` to the end of the prompt; each step is `(done, has_row)`.
fn drive(be: &mut FlashNextBackend<Recorder>, prompt: &[u32], images: &[ImageSpan], candidates: usize) -> Vec<(usize, bool)> {
    let (mut done, mut steps) = (0, Vec::new());
    while done < prompt.len() {
        let s = be.prefill_slice(0, prompt, images, done, candidates);
        done = s.done;
        steps.push((s.done, s.row.is_some()));
    }
    steps
}

#[test]
fn flash_next_backend_multimodal_prefill_chunks_mrope_splices_and_rope_delta() {
    // One image (2x3 grid) at token 2 of a 10-token prompt, in chunks of 4, with MTP on. The image straddles the first two chunks.
    // Rows at cache index i take rope position pos3[i]: text is 0, 1; the image's rows are (2, 2+r, 2+c); the text after it is 5, 6,
    // and generation continues at 7 (rope_end), so the delta ends at 7 - 10 = -3.
    let spans = [image(2, (2, 3), 7)];
    let p = prompt(&spans, 10);
    let (mut be, log) = backend(4, 2);
    assert_eq!(drive(&mut be, &p, &spans, 4), vec![(4, false), (8, false), (10, true)]);
    assert!(be.take_error().is_none());
    // each slice names the whole prompt's images again before its rows run
    let runs = || Call::Runs(0, vec![(2, 2, 3)]);
    let expected = vec![
        Call::Begin(0),
        runs(),
        Call::Delta(0, 0),
        Call::Chunk {
            first: 0,
            rows: 4,
            rope3: Some(vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3]),
            splices: vec![(2, 0, 2, 7)],
            want: false,
        },
        Call::Mtp {
            first: 0,
            len: 4,
            next: Some(IMG),
            rope3: Some(vec![1, 1, 1, 2, 2, 2, 2, 2, 3, 2, 2, 4]),
            splices: vec![(1, 0, 3, 7)],
        },
        runs(),
        Call::Delta(0, -2),
        Call::Chunk {
            first: 4,
            rows: 4,
            rope3: Some(vec![2, 2, 4, 2, 3, 2, 2, 3, 3, 2, 3, 4]),
            splices: vec![(0, 2, 4, 7)],
            want: false,
        },
        Call::Mtp {
            first: 4,
            len: 4,
            next: Some(p[8]),
            rope3: Some(vec![2, 3, 2, 2, 3, 3, 2, 3, 4, 5, 5, 5]),
            splices: vec![(0, 3, 3, 7)],
        },
        runs(),
        Call::Delta(0, -3),
        Call::Chunk { first: 8, rows: 2, rope3: None, splices: vec![], want: true },
        Call::Mtp { first: 8, len: 2, next: None, rope3: None, splices: vec![] },
        Call::Delta(0, -3),
    ];
    assert_eq!(*log.lock().unwrap(), expected);

    // The whole prompt through `prefill_mm` runs the same chunks and calls, in the same order.
    let (mut be2, log2) = backend(4, 2);
    let _ = be2.prefill_mm(0, 0, &p, &spans, 4);
    assert!(be2.take_error().is_none());
    assert_eq!(*log2.lock().unwrap(), expected);

    // Two images in one chunk: the first is at token 1 (2x2), the second at token 6 (1x1). Their positions continue the text's.
    let spans = [image(1, (2, 2), 1), image(6, (1, 1), 2)];
    let p = prompt(&spans, 8);
    let (mut be, log) = backend(8, 0);
    assert_eq!(drive(&mut be, &p, &spans, 4), vec![(8, true)]);
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            Call::Begin(0),
            Call::Runs(0, vec![(1, 2, 2), (6, 1, 1)]),
            Call::Delta(0, 0),
            Call::Chunk {
                first: 0,
                rows: 8,
                rope3: Some(vec![0, 0, 0, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5]),
                splices: vec![(1, 0, 4, 1), (6, 0, 1, 2)],
                want: true,
            },
            Call::Delta(0, -2),
        ],
        "two images: positions continue across the text between them, and generation resumes at 6"
    );

    // Text-only prompts take the text path, unchanged: no multimodal call, no image runs and no rope delta.
    let p: Vec<u32> = (0..10).map(|i| 10 + i).collect();
    let (mut be, log) = backend(4, 2);
    assert_eq!(drive(&mut be, &p, &[], 4), vec![(4, false), (8, false), (10, true)]);
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            Call::Begin(0),
            Call::TextChunk { first: 0, rows: 4, want: false },
            Call::TextMtp { first: 0, len: 4, next: Some(14) },
            Call::TextChunk { first: 4, rows: 4, want: false },
            Call::TextMtp { first: 4, len: 4, next: Some(18) },
            Call::TextChunk { first: 8, rows: 2, want: true },
            Call::TextMtp { first: 8, len: 2, next: None },
        ]
    );
}

#[test]
fn flash_next_backend_rejects_malformed_image_spans_and_skips_prefix_cuts_on_images() {
    let malformed: [(&str, Vec<ImageSpan>); 5] = [
        (
            "grid does not match the placeholder count",
            vec![ImageSpan { start: 2, tokens: 5, merged: (2, 3), features: Arc::new(1u32), key: 1 }],
        ),
        ("runs past the prompt", vec![image(8, (2, 2), 1)]),
        ("overlaps the previous image", vec![image(2, (2, 2), 1), image(3, (1, 2), 2)]),
        ("out of order", vec![image(6, (1, 2), 1), image(2, (1, 2), 2)]),
        ("zero placeholders", vec![ImageSpan { start: 2, tokens: 0, merged: (0, 0), features: Arc::new(1u32), key: 1 }]),
    ];
    for (why, spans) in malformed {
        let p = prompt(&spans, 10);
        let (mut be, log) = backend(4, 2);
        let step = be.prefill_slice(0, &p, &spans, 0, 4);
        assert_eq!(step.done, 10, "{why}: the slice gives up on the whole prompt");
        assert!(be.take_error().is_some(), "{why}: the refusal is recorded");
        assert!(log.lock().unwrap().is_empty(), "{why}: nothing reached the runtime");
    }

    // A prompt with images takes no prefix snapshot: its slice runs uncut (the cached path would fail here, with no arena).
    let spans = [image(2, (2, 3), 7)];
    let p = prompt(&spans, 10);
    let (mut be, log) = backend(16, 0);
    let cut = be.prefill_slice_cuts(0, &p, &spans, 0, 4, &[4, 8]);
    assert!(cut.captured.is_empty(), "an image prompt captures no prefix snapshot");
    assert_eq!(cut.step.done, 10);
    assert!(be.take_error().is_none(), "the uncut multimodal slice ran");
    assert!(log.lock().unwrap().iter().any(|c| matches!(c, Call::Chunk { rope3: Some(_), .. })));

    // A prompt whose prefill starts past zero is refused: its rope layout starts at the prompt's first token.
    let (mut be, log) = backend(4, 0);
    let _ = be.prefill_mm(0, 3, &p, &spans, 4);
    assert!(be.take_error().is_some());
    assert!(log.lock().unwrap().is_empty());
}

/// M3 (reviewer's restore-before-image question): a snapshot the engine restores is text-only, so an image prompt resumed at
/// `done > 0` continues through `prefill_slice_mm`. `run_chunk_mm` recomputes the slot's rope delta from the whole-prompt layout
/// before every chunk, and each slice names the prompt's image runs, so after a restore (which resets both through `begin_slot`) the
/// resumed slice takes exactly the rope, splices and delta a cold run from zero would for the same chunks. This pins that: the tail of a
/// cold run's call log equals the log of a slice driven from `done = 4`, which starts with the runs and the recomputed `set_rope_delta`
/// (not a carried-over zero).
#[test]
fn restore_before_image_equals_a_cold_run_tail() {
    let spans = [image(2, (2, 3), 7)];
    let p = prompt(&spans, 10);
    // cold run from zero
    let (mut cold, cold_log) = backend(4, 2);
    assert_eq!(drive(&mut cold, &p, &spans, 4), vec![(4, false), (8, false), (10, true)]);
    let cold_log = cold_log.lock().unwrap().clone();
    // the same prompt resumed at done = 4, as after a text-prefix restore: the first call is the chunk at 4, and no `Begin` runs
    let (mut resumed, resumed_log) = backend(4, 2);
    let mut done = 4;
    while done < p.len() {
        done = resumed.prefill_slice(0, &p, &spans, done, 4).done;
    }
    assert!(resumed.take_error().is_none());
    let resumed_log = resumed_log.lock().unwrap().clone();
    // the resumed slice is the cold run's tail from the chunk at 4 on: identical delta, rope3 and splice order
    let tail = cold_log.iter().position(|c| matches!(c, Call::Chunk { first: 4, .. })).unwrap();
    assert_eq!(resumed_log, cold_log[tail - 2..].to_vec());
    assert_eq!(resumed_log[0], Call::Runs(0, vec![(2, 2, 3)]), "the resumed slice names the prompt's images");
    assert_eq!(resumed_log[1], Call::Delta(0, -2), "the resumed chunk recomputes the image chunk's rope delta");
    assert!(!resumed_log.iter().any(|c| matches!(c, Call::Begin(_))), "a resumed slice does not begin the slot again");
}

/// The real pack's tower and a multimodal forward, on the GPU. Needs `REXL3_TEST_TARGET_PACK`; the test skips without it.
#[cfg(not(rexl3_no_cuda))]
#[test]
#[ignore = "real-pack device test: set REXL3_TEST_TARGET_PACK to a Flash-Next pack directory"]
fn flash_next_real_pack_vision_tower_and_multimodal_forward() {
    use gb_cuda::{DevBuf, Stream};
    use gb_engine::RowRequest;
    use gb_model::families::qwen_flash_next::model::{FlashNextModel, ModelOptions};
    use gb_model::mrope;
    use gb_model::pack::Pack;
    use gb_model::vision::{ImageFeatures, VisionTower};
    use gb_vision::preprocessor::ImagePreprocessor;
    use gb_vision::Rgb;

    let Some(dir) = std::env::var_os("REXL3_TEST_TARGET_PACK").map(std::path::PathBuf::from) else {
        eprintln!("not run: REXL3_TEST_TARGET_PACK is not set");
        return;
    };
    let config = std::fs::read_to_string(dir.join("config.json")).expect("the pack's config.json");
    let cfg_json: serde_json::Value = serde_json::from_str(&config).unwrap();
    let hidden = cfg_json["text_config"]["hidden_size"].as_u64().unwrap() as usize;
    let image_token = cfg_json["image_token_id"].as_u64().unwrap() as u32;
    assert_eq!(hidden, 2560, "the Flash-Next width");
    vision::check_config_with_out_hidden(&config, hidden).expect("the pack's vision_config is the 2560-wide tower");

    gb_cuda::rt::init_context().expect("CUDA context");
    let pack = Pack::open(&dir).expect("the pack");
    let mut tower = VisionTower::load_with_out_hidden(&pack, 4096 * 4, hidden).expect("the vision tower");
    let st = Stream::new().expect("stream");
    let pre = gb_vision::Preprocessing::qwen38();

    // Two deterministic images: solid red, and blue | yellow halves. Each encodes to finite, non-zero bf16 features.
    let solid = Rgb { width: 224, height: 224, data: [255u8, 0, 0].repeat(224 * 224) };
    let halves = Rgb {
        width: 224,
        height: 224,
        data: (0..224 * 224).flat_map(|i| if i % 224 < 112 { [0u8, 0, 255] } else { [255, 255, 0] }).collect(),
    };
    let mut encoded = Vec::new();
    for img in [&solid, &halves] {
        let p = pre.preprocess(img).expect("preprocess");
        let (mr, mc) = (p.grid.1 / 2, p.grid.2 / 2);
        let tokens = mr * mc;
        let mut out = DevBuf::zeroed(tokens * hidden * 2).expect("feature buffer");
        tower.encode(&p, &mut out, &st).expect("encode");
        st.sync().expect("sync");
        let mut bits = vec![0u16; tokens * hidden];
        out.download_range(0, &mut bits).expect("download the features");
        let vals: Vec<f32> = bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        assert!(vals.iter().all(|v| v.is_finite()), "finite features");
        assert!(vals.iter().any(|v| *v != 0.0), "non-zero features");
        encoded.push((ImageFeatures { buf: out, tokens }, mr, mc));
    }
    let (feat, mr, mc) = encoded.pop().unwrap();
    let n_img = feat.tokens;

    // The halves image in a prompt: two text tokens, its placeholders, two text tokens.
    let mut prompt: Vec<u32> = vec![1000, 1001];
    prompt.extend(std::iter::repeat_n(image_token, n_img));
    prompt.extend([1002, 1003]);
    let n = prompt.len();
    let (pos3, rope_end) = mrope::positions(n, &[mrope::Run { start: 2, tokens: n_img, rows: mr, cols: mc }]);
    let rope3: Vec<i32> = pos3.iter().flatten().copied().collect();
    let path = PrefillPath::for_prompt(n);

    let mut model = FlashNextModel::load(
        &dir,
        ModelOptions {
            slots: 1,
            kv_pages: 64,
            max_context: 4096,
            prefill_rows: 512,
            warm: false,
            kv_fmt: gb_cuda::qfn_kv::QfnKvFmt::Bf16,
        },
    )
    .expect("the Flash-Next model");
    model.begin_slot(0).expect("slot");
    let b = RowBatch::from_requests(&[RowRequest { slot: 0, first_position: 0, tokens: prompt.clone() }]);
    let splices = [ImageSplice { features: &feat, dst_row: 2, src_row: 0, n: n_img }];
    let c = model
        .prefill_chunk_mm(&b, path, Some(8), Some(&rope3), &splices)
        .expect("multimodal prefill")
        .expect("candidates of the last row");
    model.set_rope_delta(0, rope_end - n as i32);
    assert!(c.vals.iter().all(|v| v.is_finite()), "finite prefill logits");

    // The MTP head's rows are the prompt's tokens after the first (its positions are the trunk's, one ahead).
    let mtp_rope3: Vec<i32> = pos3[1..].iter().flatten().copied().collect();
    let mtp_splices = [ImageSplice { features: &feat, dst_row: 1, src_row: 0, n: n_img }];
    model
        .mtp_after_prefill_mm(0, 0, &prompt, None, path, ImageRows { rope3: Some(mtp_rope3.as_slice()), splices: &mtp_splices })
        .expect("MTP prefill");

    // Greedy decode of six tokens: finite logits, and more than one distinct token.
    let mut history = prompt.clone();
    let mut next = c.ids[0] as u32;
    let mut generated = Vec::new();
    for _ in 0..6 {
        generated.push(next);
        let pos = history.len() as u64;
        history.push(next);
        let b = RowBatch::from_requests(&[RowRequest { slot: 0, first_position: pos, tokens: vec![next] }]);
        let cand = model.window_candidates(&b, 8).expect("decode step");
        assert!(cand.vals.iter().all(|v| v.is_finite()), "finite decode logits");
        model.commit(0, 1);
        next = cand.ids[0] as u32;
    }
    let distinct: std::collections::HashSet<u32> = generated.iter().copied().collect();
    assert!(distinct.len() >= 2, "non-degenerate generation: {generated:?}");

    let drafts = model.mtp_propose(0, &history, 3).expect("MTP draft");
    assert!(!drafts.is_empty() && drafts.len() <= 3, "the MTP head drafts: {drafts:?}");
    assert!(drafts.iter().all(|&d| (d as usize) < model.vocab_size()), "drafts are vocabulary ids");
    model.end_slot(0);
}
