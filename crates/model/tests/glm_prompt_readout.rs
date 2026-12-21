//! GLM-5.3-Flash compact prompt_logprobs on a real pack. Run on an idle single-node CUDA target:
//! REXL3_TEST_TARGET_PACK=/models/glm53 cargo test --release -p gb-model --test glm_prompt_readout -- --ignored --nocapture
mod readout_support;

use gb_engine::score::RowRecords;
use gb_engine::Backend;
use gb_model::families::glm::backend::GlmBackend;
use gb_model::families::glm::engine::{build_engine, GlmEngine};
use readout_support::{bits, check_against_row, check_rows, compare, pack_options, readout, six_generations};

/// An independent full-row read of one position through the ordinary fp16 head. The trunk is replayed on the current
/// prefill grid; no device log-sum-exp or top-k from the compact record is used by the host oracle.
fn oracle_row(e: &mut GlmEngine, prompt: &[u32], end: usize) -> Vec<f32> {
    let b = &mut e.backend;
    b.m.begin_slot(0).unwrap();
    let mut scratch = RowRecords::new(gb_engine::score::RECORD_TOP);
    let mut at = 0;
    let row = loop {
        let stop = (at + b.chunk()).min(end);
        let chosen: Vec<i32> = (at..stop).map(|i| prompt.get(i + 1).map_or(-1, |&t| t as i32)).collect();
        let last = b.m.prefill_readout(0, at, &prompt[at..stop], &chosen, stop == end, &mut scratch).unwrap();
        if stop == end {
            break last;
        }
        at = stop;
    };
    b.m.end_slot(0);
    row
}

fn check_family(e: &mut GlmEngine, prompt: &[u32]) {
    let vocab = e.backend.vocab_size();
    e.backend.set_chunk(512);
    let baseline = six_generations(e, vocab);
    let whole = readout(e, prompt);
    assert!(whole.logits_rows.is_empty());
    let rec = whole.records.clone().expect("compact records");
    check_rows(&rec, prompt, vocab);
    check_against_row(&rec, prompt.len() - 1, &whole.logits_row, None);
    assert_eq!(bits(&readout(e, prompt).records.unwrap()), bits(&rec), "repeat");
    // P2 rounds arbitrary slices down to a 16-row grid; use grids it actually executes and log them verbatim.
    for grid in [16, 48, 64] {
        e.backend.set_chunk(grid);
        assert_eq!(e.backend.chunk(), grid, "effective P2 grid");
        let cut = readout(e, prompt).records.unwrap();
        let (max, first) = compare(&rec, &cut);
        eprintln!(
            "GLM_READOUT n={} effective_chunk={grid}: max_abs_logprob_diff={max:e} first_differing_row={first:?}",
            prompt.len()
        );
        assert_eq!(bits(&cut), bits(&rec), "effective chunk {grid}");
    }
    e.backend.set_chunk(512);
    if prompt.len() <= 128 {
        // This direct bitwise tie belongs to the <=128 GEMV generation path. Above 128 (including the 300-token
        // prompt) generation switches to the tiled prefill kernels while the readout has its own fixed 64-row tiling,
        // so equality with Head::LastRow is not the applicable check; the grid, repeat and host-oracle checks still run.
        // Unlike oracle_row, this runs the generation head itself over the whole prompt in one chunk.
        let b = &mut e.backend;
        b.m.begin_slot(0).unwrap();
        b.m.prefill_chunk(0, 0, prompt, Some(1)).unwrap();
        let generation: Vec<f32> =
            b.m.logits_host(0, 1)
                .unwrap()
                .into_iter()
                .take(whole.logits_row.len())
                .map(|v| gb_exl3::f16::f16_to_f64(v) as f32)
                .collect();
        b.m.end_slot(0);
        // The generation row includes the pack's 24 padding columns; the served readout covers the tokenizer vocabulary.
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&generation), bits(&whole.logits_row), "readout last row differs from generation Head::LastRow");
    }
    let (mut worst, mut worst_lse) = (0f64, 0f64);
    for i in [0, 1, prompt.len() / 3, prompt.len() / 2, prompt.len() - 2, prompt.len() - 1] {
        let row = oracle_row(e, prompt, i + 1);
        let (d, dl) = check_against_row(&rec, i, &row, prompt.get(i + 1).copied());
        worst = worst.max(d);
        worst_lse = worst_lse.max(dl);
    }
    eprintln!("GLM_READOUT host_f64: max_abs_logprob={worst:e} max_abs_lse={worst_lse:e}");
    assert!(worst <= 4e-6 && worst_lse <= 4e-6, "host f64 oracle: {worst:e} / {worst_lse:e}");
    assert_eq!(six_generations(e, vocab), baseline, "six generation requests changed after readouts");
}

#[test]
#[ignore = "needs REXL3_TEST_TARGET_PACK and a single-node CUDA device"]
fn glm_readout_is_compact_chunk_invariant_repeatable_and_generation_neutral() {
    let Some(o) = pack_options() else {
        eprintln!("not run: REXL3_TEST_TARGET_PACK is not set");
        return;
    };
    assert!(gb_cuda::device_available(), "a stub run is not a qualification");
    let mut e = build_engine(&o).unwrap();
    assert!(e.score_rows_supported() && !e.score_supported());
    for n in [100usize, 300] {
        let vocab = e.backend.vocab_size();
        let prompt: Vec<u32> = (0..n).map(|i| 8 + ((i * 191 + i / 7) % (vocab - 16)) as u32).collect();
        check_family(&mut e, &prompt);
    }
}

/// Keep the concrete backend in this test's public surface: TP uses another Backend implementation whose default
/// score_rows_supported=false refusal is covered by the engine capability tests.
fn _single_node_backend_type(_: &GlmBackend) {}
