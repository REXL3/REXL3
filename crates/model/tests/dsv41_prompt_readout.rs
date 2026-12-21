//! DeepSeek-V4.1 compact per-slot prompt_logprobs on a real pack. Run on an idle single-node CUDA target:
//! REXL3_TEST_TARGET_PACK=/models/dsv41 cargo test --release -p gb-model --test dsv41_prompt_readout -- --ignored --nocapture
mod readout_support;

use gb_engine::score::{RowRecords, ScoreRequest};
use gb_engine::{Backend, Output, Request, SubmitError};
use gb_model::families::deepseek_v41::engine::{build_engine, Dsv41Engine};
use readout_support::{bits, check_against_row, check_rows, compare, pack_options, readout, six_generations};

struct CedReplayGuard(Option<std::ffi::OsString>);

impl CedReplayGuard {
    fn disabled() -> Self {
        let old = std::env::var_os("REXL3_DSV41_CED_REPLAY");
        std::env::set_var("REXL3_DSV41_CED_REPLAY", "0");
        Self(old)
    }
}

impl Drop for CedReplayGuard {
    fn drop(&mut self) {
        match self.0.take() {
            Some(v) => std::env::set_var("REXL3_DSV41_CED_REPLAY", v),
            None => std::env::remove_var("REXL3_DSV41_CED_REPLAY"),
        }
    }
}

/// An independent full-row read of one position through the ordinary fp16 head. The trunk is replayed on the current
/// multi-row prefill grid; neither the compact device reduction nor its top-k participates in the host f64 oracle.
fn oracle_row(e: &mut Dsv41Engine, prompt: &[u32], end: usize) -> Vec<f32> {
    let b = &mut e.backend;
    b.m.begin_slot(0).unwrap();
    let mut at = 0;
    let row = loop {
        let stop = (at + b.chunk().min(64)).min(end);
        let rows = b.m.prefill_logits_rows(0, at, &prompt[at..stop]).unwrap();
        if stop == end {
            break rows.into_iter().last().expect("the requested final row");
        }
        at = stop;
    };
    b.m.end_slot(0);
    row
}

fn readout_pair(e: &mut Dsv41Engine, a: &[u32], b: &[u32]) -> (RowRecords, RowRecords) {
    let ia = e.score_submit(ScoreRequest { prompt: a.to_vec(), cache: false, all_rows: true }).unwrap();
    let ib = e.score_submit(ScoreRequest { prompt: b.to_vec(), cache: false, all_rows: true }).unwrap();
    e.run().unwrap();
    let mut scored = e.take_scores();
    scored.sort_by_key(|s| s.0);
    assert_eq!((scored[0].0, scored[1].0), (ia, ib));
    (scored[0].1.records.clone().expect("slot A records"), scored[1].1.records.clone().expect("slot B records"))
}

/// Six generation requests and one readout in flight together on the two slots, stepped one engine step at a time. The engine admits a
/// request at submission, so each generation waits for a free slot and the readout takes the first one. Each generation must equal its
/// solo reply (`solo_gen`, the same six requests run alone), the readout's records must equal `solo`, and a generation must emit tokens
/// while the readout is still in flight, so the two really run beside each other.
fn generation_beside_readout(e: &mut Dsv41Engine, prompt: &[u32], solo: &RowRecords, solo_gen: &[Output]) {
    let vocab = e.backend.vocab_size();
    let generation = |request: usize| -> Request {
        let p: Vec<u32> = (0..24u32).map(|i| 8 + (request as u32 * 977 + i * 131) % (vocab as u32 - 16)).collect();
        Request {
            prompt: p,
            sampling: Default::default(),
            max_new: 4,
            stop: Vec::new(),
            draft: false,
            images: Vec::new(),
            cache: false,
        }
    };
    let readout = e.score_submit(ScoreRequest { prompt: prompt.to_vec(), cache: false, all_rows: true }).unwrap();
    let mut ids: Vec<u64> = Vec::new();
    let (mut beside, mut scored, mut outputs) = (false, Vec::new(), Vec::new());
    loop {
        while ids.len() < solo_gen.len() {
            match e.submit_deferred(generation(ids.len())) {
                Ok(id) => ids.push(id),
                Err(SubmitError::Admit(_)) if e.busy() => break,
                Err(err) => panic!("generation {} refused with nothing in flight: {err:?}", ids.len()),
            }
        }
        if !e.busy() {
            break;
        }
        e.step().unwrap();
        let events = e.take_events();
        let done = e.take_scores();
        if done.is_empty() && events.iter().any(|ev| ids.contains(&ev.id) && !ev.tokens.is_empty()) {
            beside = true;
        }
        scored.extend(done);
        outputs.extend(e.take_outputs());
    }
    assert!(beside, "a generation must emit while the readout is in flight");
    assert_eq!(scored.len(), 1, "one readout");
    assert_eq!(scored[0].0, readout);
    assert_eq!(
        bits(scored[0].1.records.as_ref().expect("compact records")),
        bits(solo),
        "the readout beside generations equals its solo records"
    );
    assert_eq!(outputs.len(), solo_gen.len(), "every generation replied");
    for (request, id) in ids.iter().enumerate() {
        let mut out = outputs.iter().find(|o| o.id == *id).expect("this request's reply").clone();
        out.id = request as u64;
        assert_eq!(out, solo_gen[request], "generation {request} beside the readout equals its solo reply");
    }
}

fn check_family(e: &mut Dsv41Engine, prompt: &[u32], concurrent: bool) {
    let vocab = e.backend.vocab_size();
    e.backend.set_chunk(512);
    let baseline = six_generations(e, vocab);
    let whole = readout(e, prompt);
    assert!(whole.logits_rows.is_empty());
    let rec = whole.records.clone().expect("compact records");
    check_rows(&rec, prompt, vocab);
    check_against_row(&rec, prompt.len() - 1, &whole.logits_row, None);
    assert_eq!(bits(&readout(e, prompt).records.unwrap()), bits(&rec), "repeat");
    for grid in [64, 512] {
        e.backend.set_chunk(grid);
        let cut = readout(e, prompt).records.unwrap();
        let (max, first) = compare(&rec, &cut);
        eprintln!("DSV41_READOUT n={} chunk={grid}: max_abs_logprob_diff={max:e} first_differing_row={first:?}", prompt.len());
        assert_eq!(bits(&cut), bits(&rec), "chunk {grid}");
    }
    e.backend.set_chunk(512);
    let generation_64 = |e: &mut Dsv41Engine| {
        let b = &mut e.backend;
        b.m.begin_slot(0).unwrap();
        let mut generation = Vec::new();
        for at in (0..prompt.len()).step_by(64) {
            let end = (at + 64).min(prompt.len());
            generation = b.m.prefill_logits_last_row(0, at, &prompt[at..end]).unwrap();
        }
        b.m.end_slot(0);
        generation
    };
    let ced_enabled = generation_64(&mut *e);
    let (different, first, max_abs) = ced_enabled.iter().zip(&whole.logits_row).enumerate().fold(
        (0usize, None, 0f64),
        |(count, mut first, max), (i, (&x, &y))| {
            if x.to_bits() != y.to_bits() {
                first.get_or_insert(i);
                (count + 1, first, max.max((x as f64 - y as f64).abs()))
            } else {
                (count, first, max)
            }
        },
    );
    eprintln!(
        "DSV41_READOUT CED_ENABLED n={} chunk=64: differing_logits={different} first={first:?} max_abs={max_abs:e}",
        prompt.len()
    );
    {
        // Ordinary generation deliberately uses CED trailing-row replay, while the readout runs every layer on every
        // row; those paths are not bit-identical by design. Disable replay for this exact arithmetic tie instead.
        // The one-row generation head must equal the tiled readout head (the CUDA kernel test covers 1 and 64 rows).
        let _ced = CedReplayGuard::disabled();
        let generation = generation_64(&mut *e);
        let logit_bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            logit_bits(&generation),
            logit_bits(&whole.logits_row),
            "readout last row differs from CED-disabled 64-row generation prefill"
        );
    }
    let (mut worst, mut worst_lse) = (0f64, 0f64);
    for i in [0, 1, prompt.len() / 3, prompt.len() / 2, prompt.len() - 2, prompt.len() - 1] {
        let row = oracle_row(e, prompt, i + 1);
        let (d, dl) = check_against_row(&rec, i, &row, prompt.get(i + 1).copied());
        worst = worst.max(d);
        worst_lse = worst_lse.max(dl);
    }
    eprintln!("DSV41_READOUT host_f64: max_abs_logprob={worst:e} max_abs_lse={worst_lse:e}");
    assert!(worst <= 4e-6 && worst_lse <= 4e-6, "host f64 oracle: {worst:e} / {worst_lse:e}");
    if concurrent {
        let other: Vec<u32> = prompt.iter().map(|&t| 8 + (t + 997) % (vocab as u32 - 16)).collect();
        let other_rec = readout(e, &other).records.unwrap();
        let (a, b) = readout_pair(e, prompt, &other);
        assert_eq!(bits(&a), bits(&rec), "slot A lost or stole records");
        assert_eq!(bits(&b), bits(&other_rec), "slot B lost or stole records");
        generation_beside_readout(e, prompt, &rec, &baseline);
    }
    assert_eq!(six_generations(e, vocab), baseline, "six generation requests changed after readouts");
}

#[test]
#[ignore = "needs REXL3_TEST_TARGET_PACK and a single-node CUDA device"]
fn dsv41_readout_is_compact_concurrent_chunk_invariant_and_generation_neutral() {
    let Some(o) = pack_options() else {
        eprintln!("not run: REXL3_TEST_TARGET_PACK is not set");
        return;
    };
    assert!(gb_cuda::device_available(), "a stub run is not a qualification");
    let mut e = build_engine(&o).unwrap();
    assert!(e.score_rows_supported());
    // 1,400 tokens puts both ratio-1 and ratio-2 layers past the 512-wide fill-to-indexer switch.
    for (i, n) in [65usize, 129, 100, 300, 1_400].into_iter().enumerate() {
        let vocab = e.backend.vocab_size();
        let prompt: Vec<u32> = (0..n).map(|j| 8 + ((j * 191 + j / 7) % (vocab - 16)) as u32).collect();
        // the concurrent-slot check runs on the 1,400-token arm (three slices at the served chunk), not on the 65-token one-slice arm
        check_family(&mut e, &prompt, i == 4);
    }
    // One-row final tile (REQUEST_CONTRACT.md). The 65-token readout ends in a one-row tile; its first 65 rows are the 129-token prompt's
    // first 65 rows (`prefix(n)` depends only on `j`). Rows 0..64 sit in the same 64-row tiles in both readouts and must match bit for bit.
    // Position 64 is the one-row tile in the short readout and the first row of the 64-row tile 64..128 in the long one: its lse and top-k
    // must match bit for bit. Its chosen logit differs by definition: the short readout's last row has no next token.
    let vocab = e.backend.vocab_size();
    let prefix = |n: usize| -> Vec<u32> { (0..n).map(|j| 8 + ((j * 191 + j / 7) % (vocab - 16)) as u32).collect() };
    let short = readout(&mut e, &prefix(65)).records.expect("compact records");
    let long = readout(&mut e, &prefix(129)).records.expect("compact records");
    let k = short.k;
    let row_bits = |r: &RowRecords, i: usize| {
        (
            r.lse[i].to_bits(),
            r.chosen[i].to_bits(),
            r.top_ids[i * k..(i + 1) * k].to_vec(),
            r.top_logits[i * k..(i + 1) * k].iter().map(|x| x.to_bits()).collect::<Vec<u32>>(),
        )
    };
    let top = |r: &RowRecords, i: usize| {
        (
            r.lse[i].to_bits(),
            r.top_ids[i * k..(i + 1) * k].to_vec(),
            r.top_logits[i * k..(i + 1) * k].iter().map(|x| x.to_bits()).collect::<Vec<u32>>(),
        )
    };
    let shared_tiles_equal = (0..64).all(|i| row_bits(&short, i) == row_bits(&long, i));
    let one_row_equal = top(&short, 64) == top(&long, 64);
    eprintln!(
        "DSV41_READOUT one_row_tile: rows 0..64 bit-identical={shared_tiles_equal}; position 64 lse, top ids and top logits bit-identical={one_row_equal}; chosen at 64: short={} (no next token), long={:e}",
        short.chosen[64], long.chosen[64]
    );
    assert!(shared_tiles_equal, "rows 0..64 share their 64-row tiles and must match bit for bit");
    assert!(one_row_equal, "the one-row final tile must match the same row inside a 64-row tile: lse, top ids and top logits");
    assert_eq!(short.chosen[64], f32::NEG_INFINITY, "the 65-token readout's last row has no next token");
    assert!(long.chosen[64].is_finite(), "the same row of the 129-token readout predicts token 65");
}
