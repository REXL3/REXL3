//! The NemoChonk vision tower on the device against the fp32 reference of the same weights: every block fed the reference's state, the merger and the
//! adapter fed the reference's last state, and the whole tower running free on three images, for both models. Tolerances are three times what fp16
//! arithmetic alone does to the same image (measured with the reference program); a deliberate mistake must fall outside them. The reference's largest
//! image has 3,456 patches; the largest image there is, 12,100 patches, is held to finite rows and to the same bits after a poisoned working memory.
//!
//! `REXL3_NCK_VISION_REF` names the reference folder, `REXL3_NCK_VISION_NANO` and `REXL3_NCK_VISION_FLASH` a folder with the model's vision tensors (a
//! pack or the source checkpoint). A test without its folder says so and passes.

#[path = "../../cuda/tests/common/pixtral_ref.rs"]
mod pixtral_ref;

use gb_cuda::nck_geom::Geom;
use gb_cuda::pixtral_vision::{patch_position, HIDDEN};
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::f16::{f16_to_f64, f64_to_f16};
use gb_model::families::nemochonk::vision::{self, ImageTower, Mutant, Stage, TowerOptions, LAYERS, PATCH};
use gb_model::pack::Pack;
use pixtral_ref::{measure, Reference};
use std::path::PathBuf;

const SMALL: &str = "scene_224x224";
/// The reference's images: name and grid in cells of 28 pixels.
const IMAGES: [(&str, (usize, usize)); 3] = [(SMALL, (8, 8)), ("scene_640x480", (18, 23)), ("scene_1008x672", (24, 36))];

struct Model {
    name: &'static str,
    env: &'static str,
    geom: Geom,
}
const NANO: Model = Model { name: "nano", env: "REXL3_NCK_VISION_NANO", geom: Geom::NANO };
const FLASH: Model = Model { name: "flash", env: "REXL3_NCK_VISION_FLASH", geom: Geom::FLASH };

struct Loaded {
    pack: Pack,
    tower: ImageTower,
    st: Stream,
    width: usize,
}

/// The model's tower for images of up to `max_patches` patches, or `None` with the reason.
fn load(m: &Model, max_patches: usize) -> Option<Loaded> {
    let Some(dir) = std::env::var_os(m.env).map(PathBuf::from) else {
        eprintln!("{} is not set: not run", m.env);
        return None;
    };
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return None;
    }
    let pack = Pack { ck: gb_exl3::checkpoint::scan(&dir, false).unwrap() };
    let o = TowerOptions { max_patches, floor_bytes: 10 << 30 };
    let tower = ImageTower::load(&pack, &dir, &m.geom, &o).unwrap();
    assert_eq!(tower.weight_bytes(), vision::weight_region_bytes(&m.geom).unwrap());
    assert_eq!(tower.scratch_bytes(), vision::scratch_bytes(&m.geom, max_patches).unwrap());
    Some(Loaded { pack, tower, st: Stream::new().unwrap(), width: m.geom.dim })
}

/// The patches of an image `[3, H, W]` as the tower reads them: block order, a patch channel by channel, in fp16.
fn patches_of(r: &Reference, image: &str, cells: (usize, usize)) -> Vec<u16> {
    let (shape, px) = r.f32(&format!("{image}.pixels"));
    let (h, w) = (28 * cells.0, 28 * cells.1);
    assert_eq!(shape, [3, h, w], "{image}");
    let mut out = Vec::with_capacity(h * w * 3);
    for p in 0..cells.0 * cells.1 * 4 {
        let (row, col) = patch_position(p, 2 * cells.1);
        for c in 0..3 {
            for y in 0..14 {
                let at = (c * h + row * 14 + y) * w + col * 14;
                out.extend(px[at..at + 14].iter().map(|&v| f64_to_f16(v as f64)));
            }
        }
    }
    out
}

/// Some picture of `cells`, for what does not need a reference.
fn picture(cells: (usize, usize), seed: u64) -> Vec<u16> {
    let table: Vec<u16> = (0..256).map(|i| f64_to_f16((i as f64 / 255.0 - 0.45) / 0.27)).collect();
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..cells.0 * cells.1 * 4 * PATCH)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            table[(x >> 40) as usize & 255]
        })
        .collect()
}

impl Loaded {
    fn encode(&mut self, patches: &[u16], cells: (usize, usize)) -> Vec<u16> {
        let rows = cells.0 * cells.1;
        let mut out = DevBuf::from_slice(&vec![0x7fc0u16; (rows + 1) * self.width]).unwrap();
        self.tower.encode(patches, cells, &mut out, &self.st).unwrap();
        self.st.sync().unwrap();
        let mut v: Vec<u16> = out.to_vec().unwrap();
        assert!(v[rows * self.width..].iter().all(|&b| b == 0x7fc0), "the tower wrote past its rows");
        v.truncate(rows * self.width);
        v
    }
}

fn widen_bf16(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
}

/// Every block of Nano's tower from the reference's state before it, at 224 x 224 where the reference has every patch. The arithmetic alone moves the
/// worst block by 3.9e-4 rms and 2.7e-4 in the median row.
#[test]
fn each_block_follows_the_reference_from_its_own_state() {
    let Some(r) = pixtral_ref::open() else { return };
    let Some(mut t) = load(&NANO, 256) else { return };
    let (cells, grid) = ((8, 8), (16, 16));
    let state = |name: &str| r.patches(&format!("nano.{SMALL}.{name}"), grid);
    let first = state("ln_pre");
    let (rms, median, worst) = measure(&t.tower.embedded(&patches_of(&r, SMALL, cells), &t.st).unwrap(), &first, HIDDEN);
    eprintln!("patch linear and first norm: rms {rms:.2e}, median row {median:.2e}, worst row {worst:.2e}");
    assert!(rms < 1.2e-3 && median < 8e-4);
    let (mut before, mut top) = (first, (0f64, 0f64));
    for l in 0..LAYERS {
        let want = state(&format!("layer.{l:02}"));
        let (rms, median, worst) = measure(&t.tower.block_from(l, &before, cells, &t.st).unwrap(), &want, HIDDEN);
        eprintln!("block {l:2}: rms {rms:.2e}, median row {median:.2e}, worst row {worst:.2e}");
        top = (top.0.max(rms), top.1.max(median));
        before = want;
    }
    eprintln!("the worst block: rms {:.2e} (limit 1.2e-3), median row {:.2e} (limit 8e-4)", top.0, top.1);
    assert!(top.0 < 1.2e-3 && top.1 < 8e-4, "{top:?}");
    // a mistake inside one block is seen in that block
    let (before, want) = (state("layer.04"), state("layer.05"));
    for m in [Mutant::OneFrequencySet, Mutant::NoRotary] {
        t.tower.set_mutant(&t.pack, m).unwrap();
        let (rms, median, _) = measure(&t.tower.block_from(5, &before, cells, &t.st).unwrap(), &want, HIDDEN);
        eprintln!("{m:?} in block 5: rms {rms:.2e}, median row {median:.2e}");
        assert!(rms > 1.2e-3 && median > 8e-4, "{m:?} is not seen");
    }
}

/// The rows before their rounding to bf16, from the reference's own input: Nano's merger and adapter, Flash's adapter (its reference holds the merger's
/// output whole and only a sample of the last state). The arithmetic alone moves them by at most 3.2e-4.
#[test]
fn merger_and_adapter_follow_the_reference() {
    let Some(r) = pixtral_ref::open() else { return };
    if let Some(mut t) = load(&NANO, 256) {
        let last = r.patches(&format!("nano.{SMALL}.layer.29"), (16, 16));
        let want = r.f32(&format!("nano.{SMALL}.rows")).1;
        let (rms, median, worst) = measure(&t.tower.rows_from_state(&last, (8, 8), &t.st).unwrap(), &want, t.width);
        eprintln!("nano, merger and adapter: rms {rms:.2e}, median row {median:.2e}, worst row {worst:.2e}");
        assert!(rms < 9e-4 && median < 9e-4, "{rms} {median}");
        for m in [Mutant::MergeTransposed, Mutant::MergePatchByPatch] {
            t.tower.set_mutant(&t.pack, m).unwrap();
            let (rms, median, _) = measure(&t.tower.rows_from_state(&last, (8, 8), &t.st).unwrap(), &want, t.width);
            eprintln!("nano, {m:?}: rms {rms:.2e}, median row {median:.2e}");
            assert!(rms > 9e-4 && median > 9e-4, "{m:?} is not seen");
        }
    }
    if let Some(mut t) = load(&FLASH, 256) {
        let merged = r.f32(&format!("flash.{SMALL}.merged")).1;
        let want = r.f32(&format!("flash.{SMALL}.rows")).1;
        let (rms, median, worst) = measure(&t.tower.rows_from_merged(&merged, &t.st).unwrap(), &want, t.width);
        eprintln!("flash, adapter: rms {rms:.2e}, median row {median:.2e}, worst row {worst:.2e}");
        assert!(rms < 9e-4 && median < 9e-4, "{rms} {median}");
    }
}

/// The whole tower on three images, its rows as delivered. `limits`: median row and rms for each of [`IMAGES`]. These find a damaged row, not a small
/// error: rounding alone grows through thirty blocks.
fn runs_free(m: &Model, limits: [(f64, f64); 3]) {
    let Some(r) = pixtral_ref::open() else { return };
    let Some(mut t) = load(m, 4 * 24 * 36) else { return };
    let mut failed = Vec::new();
    for ((image, cells), (median_limit, rms_limit)) in IMAGES.into_iter().zip(limits) {
        let patches = patches_of(&r, image, cells);
        let want = r.f32(&format!("{}.{image}.rows", m.name)).1;
        let got = widen_bf16(&t.encode(&patches, cells));
        let (rms, median, worst) = measure(&got, &want, t.width);
        eprintln!(
            "{} {image}: median row {median:.2e} (limit {median_limit:.1e}), rms {rms:.2e} (limit {rms_limit:.1e}), worst row {worst:.2e}",
            m.name
        );
        if median >= median_limit || rms >= rms_limit {
            failed.push(image);
        }
        if image == SMALL {
            for bug in
                [Mutant::Eps1e3, Mutant::OneFrequencySet, Mutant::NoRotary, Mutant::MergeTransposed, Mutant::MergePatchByPatch]
            {
                t.tower.set_mutant(&t.pack, bug).unwrap();
                let (rms, median, _) = measure(&widen_bf16(&t.encode(&patches, cells)), &want, t.width);
                eprintln!("{} {image}, {bug:?}: median row {median:.2e}, rms {rms:.2e}", m.name);
                assert!(median > 3.0 * median_limit, "{bug:?} is not seen");
            }
            t.tower.set_mutant(&t.pack, Mutant::None).unwrap();
            assert!(measure(&widen_bf16(&t.encode(&patches, cells)), &got, t.width).0 == 0.0, "the mistake was not undone");
        }
    }
    assert!(failed.is_empty(), "{}: past the limits on {failed:?}", m.name);
}

#[test]
fn nano_runs_free_within_the_floor() {
    runs_free(&NANO, [(7.5e-3, 0.047), (0.014, 0.068), (0.015, 0.11)]);
}

#[test]
fn flash_runs_free_within_the_floor() {
    runs_free(&FLASH, [(6.4e-3, 0.013), (0.013, 0.074), (0.020, 0.14)]);
}

/// The rows of an image do not depend on what the tower of either model did before, nor on the size it was loaded for, and images it was not sized for are refused.
#[test]
fn rows_depend_on_the_image_alone() {
    for m in [NANO, FLASH] {
        let Some(mut t) = load(&m, 4 * 12 * 20) else { continue };
        let (small, large) = (picture((5, 7), 1), picture((12, 20), 2));
        let a = t.encode(&small, (5, 7));
        assert!(widen_bf16(&a).iter().all(|v| v.is_finite()));
        let b = t.encode(&large, (12, 20));
        assert!(a == t.encode(&small, (5, 7)), "after a larger image");
        // the working memory full of values that are not numbers
        t.tower.poison(&t.st).unwrap();
        assert!(a == t.encode(&small, (5, 7)), "after a poisoned working memory");
        t.tower.poison(&t.st).unwrap();
        assert!(b == t.encode(&large, (12, 20)), "the larger image after a poisoned working memory");
        // the same picture lying: other positions, other rows
        assert!(a != t.encode(&small, (7, 5)));

        let mut out = DevBuf::zeroed(12 * 21 * t.width * 2).unwrap();
        for (cells, samples, why) in [
            ((12, 21), 12 * 21, "more patches than it was loaded for"),
            ((1, 56), 56, "a side past 1,540 pixels"),
            ((0, 4), 0, "no rows"),
            ((5, 7), 34, "a patch missing"),
        ] {
            assert!(t.tower.encode(&vec![0u16; samples * 4 * PATCH], cells, &mut out, &t.st).is_err(), "{why}");
        }
        let mut short = DevBuf::zeroed(34 * t.width * 2).unwrap();
        assert!(t.tower.encode(&small, (5, 7), &mut short, &t.st).is_err(), "a short output");
        drop(t);
        let Some(mut exact) = load(&m, 4 * 5 * 7) else { continue };
        assert!(a == exact.encode(&small, (5, 7)), "in a tower loaded for this size");
    }
}

/// The largest image, 55 x 55 cells, and the longest thin ones, one cell high and one cell wide, through the whole tower of both models: every value of
/// every row is finite, and the bits are the same after the working memory was filled with values that are not numbers. Needs the weights only.
#[test]
fn the_largest_and_the_thinnest_images_give_finite_rows_and_the_same_bits_twice() {
    for m in [NANO, FLASH] {
        let Some(mut t) = load(&m, vision::MAX_SIDE * vision::MAX_SIDE) else { continue };
        for cells in [(55, 55), (1, 55), (55, 1)] {
            let patches = picture(cells, 5);
            let first = t.encode(&patches, cells);
            let values = widen_bf16(&first);
            assert_eq!(values.len(), cells.0 * cells.1 * t.width);
            let bad = values.chunks(t.width).filter(|r| r.iter().any(|v| !v.is_finite()) || r.iter().all(|v| *v == 0.0)).count();
            assert!(bad == 0, "{} {cells:?}: {bad} rows with a value that is not finite, or with nothing in them", m.name);
            t.tower.poison(&t.st).unwrap();
            assert!(first == t.encode(&patches, cells), "{} {cells:?}: other bits after a poisoned working memory", m.name);
            let top = values.iter().fold(0f32, |a, v| a.max(v.abs()));
            eprintln!("{} {cells:?} cells: {} rows, finite, the same bits twice, at most {top:.2}", m.name, cells.0 * cells.1);
        }
    }
}

/// The largest magnitude at every stage over the reference's images, for both models: how much of fp16 the stages stored in it use. Printed; only a value that is not
/// finite fails.
#[test]
fn every_stage_stays_inside_fp16() {
    let Some(r) = pixtral_ref::open() else { return };
    for m in [NANO, FLASH] {
        let Some(mut t) = load(&m, 4 * 24 * 36) else { continue };
        let mut top = std::collections::BTreeMap::<Stage, (f32, usize)>::new();
        let st = Stream::new().unwrap();
        for (image, cells) in IMAGES {
            let mut out = DevBuf::zeroed(cells.0 * cells.1 * t.width * 2).unwrap();
            t.tower
                .encode_observed(&patches_of(&r, image, cells), cells, &mut out, &st, &mut |s| {
                    st.sync().unwrap();
                    let most = if s.wide {
                        let mut v = vec![0f32; s.values];
                        s.out.download(&mut v).unwrap();
                        v.iter().map(|x| x.abs()).fold(0.0, |a, b| if b.is_nan() || b > a { b } else { a })
                    } else {
                        let mut v = vec![0u16; s.values];
                        s.out.download(&mut v).unwrap();
                        f16_to_f64(v.iter().map(|x| x & 0x7fff).max().unwrap()) as f32
                    };
                    assert!(most.is_finite(), "{image}: {:?} of block {} is not finite", s.stage, s.layer);
                    let e = top.entry(s.stage).or_insert((0.0, 0));
                    if most > e.0 {
                        *e = (most, s.layer);
                    }
                })
                .unwrap();
        }
        for (stage, (most, layer)) in &top {
            eprintln!("{} {stage:?}: at most {most:.1} (block {layer})", m.name);
        }
        assert!(top[&Stage::Gated].0 < 65504.0 / 8.0, "the gated product has lost its room");
    }
}

/// Milliseconds of every stage at three sizes, from timed events between the stages, and of a whole encode without them.
#[test]
#[ignore = "benchmark: cargo test --release -p gb-model --test nemochonk_vision -- --ignored --nocapture bench_time_by_stage"]
fn bench_time_by_stage() {
    use gb_cuda::rt::timed_events as ev;
    for m in [NANO, FLASH] {
        let Some(mut t) = load(&m, 12_100) else { continue };
        for cells in [(55, 55), (37, 37), (18, 23)] {
            let px = picture(cells, 3);
            let mut out = DevBuf::zeroed(cells.0 * cells.1 * t.width * 2).unwrap();
            let mut marks: Vec<*mut core::ffi::c_void> = Vec::new();
            let mut runs: Vec<Vec<(Stage, f64)>> = Vec::new();
            let st = Stream::new().unwrap();
            for run in 0..6 {
                let mut stages = Vec::new();
                let mut mark = |k: usize| unsafe {
                    if marks.len() == k {
                        let mut e = core::ptr::null_mut();
                        assert_eq!(ev::create(&mut e), 0);
                        marks.push(e);
                    }
                    assert_eq!(ev::record(marks[k], st.raw()), 0);
                };
                mark(0);
                t.tower
                    .encode_observed(&px, cells, &mut out, &st, &mut |s| {
                        stages.push(s.stage);
                        mark(stages.len());
                    })
                    .unwrap();
                st.sync().unwrap();
                if run == 0 {
                    continue;
                }
                let mut sum = std::collections::BTreeMap::<Stage, f64>::new();
                for (k, s) in stages.iter().enumerate() {
                    let mut ms = 0f32;
                    assert_eq!(unsafe { ev::elapsed_ms(&mut ms, marks[k], marks[k + 1]) }, 0);
                    *sum.entry(*s).or_default() += ms as f64;
                }
                runs.push(sum.into_iter().collect());
            }
            let mut whole: Vec<f64> = (0..7)
                .map(|_| {
                    let t0 = std::time::Instant::now();
                    t.tower.encode(&px, cells, &mut out, &st).unwrap();
                    st.sync().unwrap();
                    t0.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            whole.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let middle = |i: usize| -> f64 {
                let mut v: Vec<f64> = runs.iter().map(|r| r[i].1).collect();
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                v[v.len() / 2]
            };
            let by_stage: Vec<f64> = (0..runs[0].len()).map(middle).collect();
            eprintln!(
                "{} {} x {} pixels: whole encode {:.1} ms, stages {:.1} ms",
                m.name,
                28 * cells.0,
                28 * cells.1,
                whole[3],
                by_stage.iter().sum::<f64>()
            );
            for (ms, (stage, _)) in by_stage.iter().zip(&runs[0]) {
                eprintln!("  {:<10} {ms:8.2}", format!("{stage:?}"));
            }
        }
    }
}
