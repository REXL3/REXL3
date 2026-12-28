//! Images through the backend without a tower: an image whose rows are the embeddings of known tokens is the prompt with those tokens
//! in place of the `[IMG]`s, bit for bit. Every row's token is another one, so a row at the wrong place, a wrong offset or a wrong
//! pitch shows. A child module of the backend's tests.

use super::super::super::vision_serve::tests::{rows_of, stand_in, Part, Part::Image, Part::Text, Twin};
use super::super::super::vision_serve::{ImageFeatures, ImageRows};
use super::*;
use std::sync::Arc;

/// What a served prompt leaves: the candidates of its last row, the drafted reply and each round's drafts.
type Served = (Bits, Vec<u32>, Vec<Drafts>);

/// The prompt from `done` in the backend's slices (each ends at the first of `cuts` in it), then `n` drafted tokens.
fn serve(b: &mut NemoChonkBackend, slot: usize, p: (&[u32], &[ImageSpan]), done: usize, cuts: &[usize], n: usize) -> Served {
    let (row, _) = prompt_row(b, slot, p, done, cuts);
    let first = row.0[0];
    let (tokens, drafts) = if n > 0 { drafted_decode(b, slot, p.0, first, n) } else { Default::default() };
    assert!(drafts.iter().all(|(d, _)| !d.is_empty()), "the block drafts in every round");
    (row, tokens, drafts)
}

fn prompt_row(
    b: &mut NemoChonkBackend,
    slot: usize,
    (ids, images): (&[u32], &[ImageSpan]),
    mut done: usize,
    cuts: &[usize],
) -> (Bits, Vec<Captured>) {
    let mut captured = Vec::new();
    loop {
        let s = b.prefill_slice_cuts(slot, ids, images, done, COUNT, cuts);
        let e = b.take_error();
        assert!(e.is_none(), "{e:?}");
        assert!(s.step.done > done, "a slice at {done} moved nothing");
        done = s.step.done;
        captured.extend(s.captured);
        if let Some(r) = s.step.row {
            assert!(r.values.iter().all(|v| v.is_finite()));
            return (bits(&r), captured);
        }
    }
}

/// Two images side by side, one longer than a decode call, one of a single cell, one at the very start and one at the very end of
/// the text around them.
const PICTURES: [Part; 9] =
    [Image(2, 3), Text(37), Image(12, 20), Image(5, 1), Text(3), Image(1, 1), Text(150), Image(3, 7), Text(9)];

/// The splice (one node): an image prompt is its text twin, in the trunk (the last row's candidates, the streams of the last call),
/// in the drafter's cache and in every proposal, whatever the size of the calls; and the images do matter: the same ids read as
/// text, and the rows in another order, give other bits.
#[test]
fn an_image_prompt_is_the_prompt_its_rows_were_taken_from() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7601);
    let mw = mtp_weights(&mut r, &cfg);
    let t = Twin::new(&PICTURES, |n| ids(&mut r, n), &w.embed, dim());
    assert_eq!(t.images.iter().map(|i| i.tokens).collect::<Vec<_>>(), [8, 252, 10, 2, 24]);
    let make = |rows: usize| backend_over(&cfg, &w, Some(&mw), rows, false);
    // a prompt of one call, of calls that end inside images, and calls of a few rows
    let (whole, small) = (super::super::super::forward::PREFILL_MAX_ROWS, MAX_ROWS);
    let mut want: Option<Served> = None;
    for (rows, limit) in [(whole, None), (small, None), (small, Some(7)), (small, Some(1))] {
        let state = |ids: &[u32], images: &[ImageSpan]| {
            let mut b = make(rows);
            b.set_prefill_row_limit(limit);
            let (row, _) = prompt_row(&mut b, 1, (ids, images), 0, &[]);
            let last = (t.ids.len() - 1) % limit.unwrap_or(rows) + 1;
            let mut streams = vec![0u16; last * 3 * dim()];
            b.st.sync().unwrap();
            b.f.streams().download_range(0, &mut streams).unwrap();
            let d = b.drafter.as_ref().unwrap();
            assert!(!d.off[1], "the block follows the stream");
            assert_eq!((d.cursors[1].done, d.tokens[1].len()), (t.ids.len() - 1, 1), "every row but the last is fed");
            let cache = d.mtp.cache_bytes().unwrap();
            let (tokens, drafts) = drafted_decode(&mut b, 1, ids, row.0[0], 24);
            assert!(drafts.iter().all(|(d, _)| !d.is_empty()), "the block drafts in every round");
            let s = b.drafter_stats().unwrap();
            assert_eq!(s.unmatched, 0);
            (streams, cache, (row, tokens, drafts), s)
        };
        let (image, text) = (state(&t.ids, &t.images), state(&t.text, &[]));
        let what = format!("calls of {} rows", limit.unwrap_or(rows));
        assert!(image.0 == text.0, "{what}: the streams of the last call");
        assert_eq!(image.2, text.2, "{what}: candidates, reply and drafts");
        assert!(image.1 == text.1, "{what}: the block's cache");
        assert_eq!(image.3, text.3, "{what}: the block's books");
        // and one result whatever the calls
        assert_eq!(*want.get_or_insert_with(|| text.2.clone()), text.2, "{what}");
        if limit.is_none() {
            let blind = state(&t.ids, &[]);
            assert!(blind.0 != text.0 && blind.1 != text.1 && blind.2 .0 != text.2 .0, "{what}: read as text");
        }
    }
    // the rows of the longest image, two of them exchanged
    let mut swapped = t.images.clone();
    // it comes after the first one's six cells
    let tokens: Vec<u32> = (6..246).map(stand_in).collect();
    let mut rows = rows_of(&w.embed, dim(), &tokens);
    let (a, b) = rows.split_at_mut(101 * dim());
    a[100 * dim()..].swap_with_slice(&mut b[..dim()]);
    let features = ImageFeatures::new((12, 20), dim(), ImageRows::Device(DevBuf::from_slice(&rows).unwrap())).unwrap();
    swapped[1].features = Arc::new(features);
    let mut b = make(whole);
    let (other, _) = prompt_row(&mut b, 0, (&t.ids, &swapped), 0, &[]);
    assert_ne!(other, want.unwrap().0, "two rows exchanged");
}

/// `prefill_mm` and `prefill_slice` give one prompt's row, and a refused image fails its request alone, before the slot is touched.
#[test]
fn a_refused_image_fails_its_request_and_nothing_else() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7602);
    let mw = mtp_weights(&mut r, &cfg);
    let mut b = backend_over(&cfg, &w, Some(&mw), MAX_ROWS, false);
    let t = Twin::new(&[Text(20), Image(4, 5), Text(120)], |n| ids(&mut r, n), &w.embed, dim());
    assert_eq!(b.image_span_tokens((4, 5)), 24);
    let row = bits(&b.prefill(0, 0, &t.text, COUNT));
    assert_eq!(bits(&b.prefill_mm(1, 0, &t.ids, &t.images, COUNT)), row);
    assert_eq!(bits(&b.prefill_mm(2, 0, &t.text, &[], COUNT)), row);
    assert!(b.take_error().is_none());
    // the slot keeps the stream it has: the first slice of a bad request is refused before the slot is begun again
    let mut bad = t.images.clone();
    bad[0].start += 1;
    let s = b.prefill_slice_cuts(1, &t.ids, &bad, 0, COUNT, &[]);
    assert!(s.step.row.is_some_and(|r| r.values.iter().all(|v| v.is_nan())));
    let e = b.take_error().unwrap();
    assert!(!e.fatal && e.message.contains("is not the one its grid has there"), "{e:?}");
    assert_eq!(b.f.position(1), t.ids.len());
    let other = ImageSpan { features: Arc::new(7u8), ..t.images[0].clone() };
    for images in [vec![other], bad] {
        assert!(b.prefill_mm(1, 0, &t.ids, &images, COUNT).values.iter().all(|v| v.is_nan()));
        assert!(b.take_error().is_some_and(|e| !e.fatal));
    }
    assert!(b.prefill_mm(1, 5, &t.ids, &t.images, COUNT).values[0].is_nan());
    assert!(b.take_error().is_some_and(|e| e.message.contains("from its start")));
    assert_eq!(bits(&b.prefill_mm(3, 0, &t.ids, &t.images, COUNT)), row, "the next request is served");
}

/// One image prompt cut at every offset, and resumed from a snapshot taken there: the cold prompt's bits, replies and drafts.
#[test]
fn an_image_prompt_cut_at_every_offset_and_restored_there_is_the_cold_prompt() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7603);
    let mw = mtp_weights(&mut r, &cfg);
    let parts = [Text(5), Image(3, 4), Image(2, 2), Text(2), Image(1, 1), Image(2, 1), Text(4)];
    let t = Twin::new(&parts, |n| ids(&mut r, n), &w.embed, dim());
    let p = (&t.ids[..], &t.images[..]);
    let mut b = cached(backend_over(&cfg, &w, Some(&mw), MAX_ROWS, pooled()), 5, 2, 8);
    let cold = serve(&mut b, 0, p, 0, &[], 9);
    assert_eq!(cold, serve(&mut b, 0, (&t.text, &[]), 0, &[], 9), "the text twin");
    for cut in 1..t.ids.len() {
        let (row, captured) = prompt_row(&mut b, 1, p, 0, &[cut]);
        assert_eq!(row, cold.0, "cut at {cut}");
        assert_eq!(captured.iter().map(|c| c.len).collect::<Vec<_>>(), [cut]);
        for c in captured {
            b.prefix_restore(2, &c.handle, c.len).unwrap();
            assert_eq!(serve(&mut b, 2, p, cut, &[], 9), cold, "restored at {cut}");
            b.prefix_release(c.handle);
        }
        assert!(b.take_error().is_none());
    }
    let s = b.drafter_stats().unwrap();
    assert_eq!((s.restored, s.restored_with_block, s.unmatched), (0, t.ids.len() as u64 - 1, 0), "{s:?}");
}

/// Through the engine with the prefix cache: a repeated image prompt is served from the cache with the cold reply, the same text
/// with another image is not, and an image without a key is never cached.
#[test]
fn image_requests_through_the_engine_hit_the_cache_by_their_image() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let (cfg, w) = small();
    let mut r = Rng(0x6e6d_7604);
    let mw = mtp_weights(&mut r, &cfg);
    let t = Twin::new(&[Text(300), Image(12, 20), Text(900)], |n| ids(&mut r, n), &w.embed, dim());
    let greedy = gb_sampling::Sampling { temperature: 0.0, top_k: 20, ..Default::default() };
    let req = |ids: &[u32], images: &[ImageSpan]| gb_engine::Request {
        prompt: ids.to_vec(),
        sampling: greedy,
        max_new: 12,
        stop: vec![],
        draft: true,
        images: images.to_vec(),
        cache: true,
    };
    // another picture: the first one's rows, from the last to the first
    let mut other = t.images.clone();
    let tokens: Vec<u32> = (0..240).rev().map(stand_in).collect();
    let rows = DevBuf::from_slice(&rows_of(&w.embed, dim(), &tokens)).unwrap();
    other[0].features = Arc::new(ImageFeatures::new((12, 20), dim(), ImageRows::Device(rows)).unwrap());
    other[0].key = 77;
    let mut unnamed = t.images.clone();
    unnamed[0].key = 0;
    let run = |cached: bool| {
        let mut e = engine_with(&cfg, &w, Some(&mw), true, cached, false, Known::default());
        let mut out = Vec::new();
        for q in [req(&t.ids, &t.images), req(&t.ids, &t.images), req(&t.ids, &other), req(&t.ids, &unnamed), req(&t.text, &[])] {
            e.submit(q).unwrap();
            e.run().unwrap();
            out.extend(e.take_outputs().into_iter().map(|o| (o.tokens, o.cached_tokens)));
        }
        assert_eq!(e.backend.drafter_stats().unwrap().unmatched, 0);
        out
    };
    let (cold, warm) = (run(false), run(true));
    let tokens = |v: &[(Vec<u32>, usize)]| v.iter().map(|o| o.0.clone()).collect::<Vec<_>>();
    assert_eq!(tokens(&cold), tokens(&warm));
    assert!(cold.iter().all(|o| o.1 == 0));
    assert_eq!(cold[0].0, cold[4].0, "the text twin's reply");
    assert_ne!(cold[0].0, cold[2].0, "another picture, another reply");
    eprintln!("cached tokens: {:?}", warm.iter().map(|o| o.1).collect::<Vec<_>>());
    assert_eq!(warm[0].1, 0);
    assert!(warm[1].1 >= 552, "the image and what follows it are read from the cache: {}", warm[1].1);
    assert!(warm[2].1 <= 300, "another image shares the text before it only: {}", warm[2].1);
    assert_eq!(warm[3].1, 0, "an image without a key");
    // a span of the wrong length is refused at the door
    let mut e = engine_with(&cfg, &w, Some(&mw), true, false, false, Known::default());
    let mut short = t.images.clone();
    short[0].tokens = 240;
    assert!(e.submit(req(&t.ids, &short)).is_err());
}

/// The same on a whole pack with its own tower and two pictures (`NEMOCHONK_PACK_GPU` names its folder; run by hand, a gate does not
/// load a whole pack): a picture's rows have the same bits
/// whatever was encoded before, and the prompt cut at every offset, or resumed from a snapshot taken there, is the cold prompt.
#[test]
fn a_real_packs_pictures_cut_at_every_offset_and_restored_there_give_the_cold_reply() {
    use super::super::super::config::NemoChonkConfig;
    use super::super::super::engine::ImageTerms;
    use super::super::super::vision_serve::{span_ids, span_tokens, Encoder};
    use super::super::super::weights::{MtpWeights, NemoChonkWeights};
    use crate::serve::{FeatureBudget, ImageEncoder, ServeOptions};
    use gb_vision::preprocessor::ImagePreprocessor;
    let Some(dir) = std::env::var_os("NEMOCHONK_PACK_GPU").map(std::path::PathBuf::from) else {
        eprintln!("NEMOCHONK_PACK_GPU is not set: not run");
        return;
    };
    let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
    if cfg.geom.dim != dim() {
        return;
    }
    let pack = crate::pack::Pack::open(&dir).unwrap();
    let mut ctx = crate::loadctx::LoadCtx::from_env();
    let w = NemoChonkWeights::load(&mut ctx, &pack, &cfg).unwrap();
    let mw = MtpWeights::load(&mut ctx, &pack, &cfg).unwrap();
    ctx.finish().unwrap();
    let mut o = ServeOptions::new(dir.clone());
    o.vision = Some(Default::default());
    let tower = ImageTerms::of(&cfg, &o).unwrap().load(&pack, &cfg, &o).unwrap().expect("the pack has a tower");
    let mut encoder = Encoder::new(tower, FeatureBudget::new(1 << 28), dim(), 55).unwrap();
    let pp = super::super::super::image_preprocessing(cfg.vision.as_ref().unwrap(), 4096).unwrap();
    let files = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/vision/nemochonk/");
    let pictures = ["scene_224x224.png", "jpeg_plain_160x112.jpg"]
        .map(|f| pp.preprocess(&pp.decode(&std::fs::read(format!("{files}{f}")).unwrap()).unwrap()).unwrap());
    // `<s>[INST]`, some words, a picture, some words, a picture, some words, `[/INST]`
    let mut r = Rng(0x6e6d_7605);
    let mut words = |n: usize| -> Vec<u32> { (0..n).map(|_| 1000 + (r.next() % 60_000) as u32).collect() };
    let mut p = [vec![1, 3], words(11)].concat();
    let mut images = Vec::new();
    let mut rows = Vec::new();
    for pre in &pictures {
        let e = encoder.encode(pre).unwrap();
        let features = crate::serve::feature_ref::<ImageFeatures>(e.features.as_ref()).unwrap();
        let ImageRows::Device(b) = features.rows() else { panic!("the tower's rows are on the device") };
        rows.push(b.to_vec::<u16>().unwrap());
        let (start, tokens) = (p.len(), span_tokens(e.merged));
        images.push(ImageSpan { start, tokens, merged: e.merged, features: e.features, key: 1 + start as u64 });
        p.extend(span_ids(e.merged));
        p.extend(words(7));
    }
    p.push(4);
    assert_eq!(images.iter().map(|i| i.merged).collect::<Vec<_>>(), [(8, 8), (4, 6)]);
    for (pre, rows) in pictures.iter().zip(&rows).rev() {
        let e = encoder.encode(pre).unwrap();
        let ImageRows::Device(b) = crate::serve::feature_ref::<ImageFeatures>(e.features.as_ref()).unwrap().rows() else {
            panic!("the tower's rows are on the device")
        };
        assert!(b.to_vec::<u16>().unwrap() == *rows, "a picture's rows changed from one encode to the next");
    }
    let mut b = cached(backend_of(3, &cfg, &w, mw.as_ref(), MAX_ROWS, pooled()), 5, 2, 8);
    let cold = serve(&mut b, 0, (&p, &images), 0, &[], 24);
    assert_ne!(serve(&mut b, 0, (&p, &[]), 0, &[], 24).0, cold.0, "the pictures matter");
    for cut in 1..p.len() {
        let (row, captured) = prompt_row(&mut b, 1, (&p, &images), 0, &[cut]);
        assert_eq!(row, cold.0, "cut at {cut}");
        for c in captured {
            b.prefix_restore(2, &c.handle, c.len).unwrap();
            assert_eq!(serve(&mut b, 2, (&p, &images), cut, &[], 24), cold, "restored at {cut}");
            b.prefix_release(c.handle);
        }
        assert!(b.take_error().is_none());
    }
    let kept: usize = cold.2.iter().map(|(d, _)| d.len()).sum();
    eprintln!("{} tokens, cut and restored at each; 24 tokens in {} rounds of {kept} drafts", p.len(), cold.2.len());
}
