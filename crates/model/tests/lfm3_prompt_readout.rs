//! The teacher-forced readout (`prompt_logprobs`) of LFM3 on a real pack and a CUDA device. Run explicitly on an idle GPU:
//! REXL3_LFM3_DIR=~/models/r0b0tlab/LFM3-1.7B-SAGE-REXL3-8.00bpw \
//! cargo test --release -p gb-model --test lfm3_prompt_readout -- --ignored --nocapture
mod readout_support;
use gb_engine::score::{RowRecords, ScoreRequest};
use gb_engine::Backend;
use gb_model::families::lfm3::engine::build_engine;
use gb_model::serve::{PrefixCacheOption, ServeOptions};
use readout_support::{bits, check_against_row, check_rows, compare, readout, six_generations};

/// (a) The readout of a prompt is the same bits in other slicings of the prefill and on a repeat; (b) every checked row agrees with
/// the host f64 log-softmax of the full row that the same pass left in the logits buffer; (c) two readouts at once keep their own
/// records; (d) ordinary replies are the same before and after.
#[test]
#[ignore = "needs REXL3_LFM3_DIR and a CUDA device"]
fn the_readout_is_the_log_softmax_of_every_row_and_stays_with_its_request() {
    let Ok(dir) = std::env::var("REXL3_LFM3_DIR") else {
        eprintln!("not run: REXL3_LFM3_DIR is not set");
        return;
    };
    assert!(gb_cuda::device_available(), "a stub run is not a qualification");
    let mut o = ServeOptions::new(dir.into());
    o.slots = 2;
    o.max_model_len = 8192;
    o.kv_tokens = Some(16384);
    o.prefill_chunk = 4096;
    o.drafting = false;
    o.vision = None;
    o.prefix_cache = PrefixCacheOption::Off;
    let mut e = build_engine(&o).unwrap();
    assert!(e.score_rows_supported());
    let v = e.backend.vocab_size();
    let before = six_generations(&mut e, v);
    let prompt = |n: usize, k: usize| -> Vec<u32> { (0..n).map(|i| 1000 + ((i * k + i / 7) % (v - 2000)) as u32).collect() };
    for n in [1usize, 2, 63, 64, 65, 1500] {
        let p = prompt(n, 31);
        e.backend.prefill_chunk = 4096;
        let whole = readout(&mut e, &p);
        assert!(whole.logits_rows.is_empty(), "the compact form replaces the full rows");
        let rec: RowRecords = whole.records.clone().expect("records");
        check_rows(&rec, &p, v);
        check_against_row(&rec, n - 1, &whole.logits_row, None);
        assert_eq!(bits(&readout(&mut e, &p).records.unwrap()), bits(&rec), "n={n}: a repeat differs");
        for grid in [1usize, 37] {
            e.backend.prefill_chunk = grid;
            let cut = readout(&mut e, &p).records.unwrap();
            let (max, first) = compare(&rec, &cut);
            assert_eq!(bits(&cut), bits(&rec), "n={n} slices of {grid}: differs by up to {max:e} from row {first:?}");
        }
        e.backend.prefill_chunk = 4096;
        // the full rows of the last tile are still in the logits buffer
        let tile = (n - 1) % 64 + 1;
        let (mut worst, mut worst_lse) = (0f64, 0f64);
        readout(&mut e, &p);
        for r in 0..tile {
            let i = n - tile + r;
            let row = e.backend.model.head_row(r).unwrap();
            let (d, dl) = check_against_row(&rec, i, &row, p.get(i + 1).copied());
            (worst, worst_lse) = (worst.max(d), worst_lse.max(dl));
        }
        eprintln!("LFM3_READOUT n={n} rows={tile} max_abs(logprob - host_f64)={worst:e} max_abs(lse - host_f64)={worst_lse:e}");
        assert!(worst <= 4e-6 && worst_lse <= 4e-6, "n={n}: {worst:e} / {worst_lse:e}");
    }
    let (a, b) = (prompt(700, 31), prompt(500, 53));
    let alone: Vec<RowRecords> = [&a, &b].map(|p| readout(&mut e, p).records.unwrap()).into();
    let ids: Vec<u64> =
        [&a, &b].map(|p| e.score_submit(ScoreRequest { prompt: p.clone(), cache: false, all_rows: true }).unwrap()).into();
    e.run().unwrap();
    let scores = e.take_scores();
    for (id, want) in ids.iter().zip(&alone) {
        let got = scores.iter().find(|(i, _)| i == id).unwrap().1.records.as_ref().expect("records");
        assert_eq!(bits(got), bits(want), "request {id} read beside another differs");
    }
    assert_eq!(format!("{:?}", six_generations(&mut e, v)), format!("{before:?}"), "ordinary replies changed after readouts");
}
