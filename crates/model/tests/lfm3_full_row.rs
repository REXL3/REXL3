//! LFM3 full-row readback on the real pack (`Backend::full_row`, the sampling penalties' exact fallback): every row the engine may ask
//! for is the row the device's top-k was cut from (`full_row_support::check`), over the backend `serve` boots, with the DFlash2 draft
//! when `REXL3_LFM3_DRAFT_DIR` names it (the runtimes draft with it). `#[ignore]`, env-gated (`REXL3_LFM3_DIR`: LFM3-1.7B or LFM3-VL-2B).
//!
//! Covered (`full_row_support::drive`), at 64 candidates: four prompts prefilled in one call, one-row decode rounds at C=4 (one batched
//! pass) and C=1, verify windows of five rows at C=4 (four passes in one step, each overwriting the head buffer) and C=1, and with a
//! draft one tree window a slot (one pass for all four). Then, with a draft, windows of different lengths from four slots in one pass
//! (`uneven_windows`).

mod full_row_support;

use full_row_support::{check, drive, ids, refused, report};
use gb_engine::{Backend, RowAt, TreeRequest};
use gb_model::families::lfm3::engine::build_engine;
use gb_model::serve::{PrefixCacheOption, ServeOptions};

const CAND: usize = 64;

#[test]
#[ignore = "GPU: needs REXL3_LFM3_DIR (an LFM3 pack) and a CUDA device"]
fn full_row_matches_device_candidates() {
    let Some(dir) = std::env::var_os("REXL3_LFM3_DIR") else {
        return eprintln!("not run: REXL3_LFM3_DIR is not set");
    };
    let mut o = ServeOptions::new(dir.into());
    o.slots = 4;
    o.slots_auto = false;
    o.max_model_len = 8192;
    o.vision = None;
    o.prefix_cache = PrefixCacheOption::Off;
    o.allow_unvalidated_pack = true;
    o.draft_dir = std::env::var_os("REXL3_LFM3_DRAFT_DIR").map(Into::into);
    let draft = o.draft_dir.is_some();
    let mut e = build_engine(&o).unwrap_or_else(|err| panic!("boot: {err}"));
    assert!(matches!(e.backend.full_rows(), gb_engine::FullRows::Readable));
    let vocab = e.backend.vocab_size();
    let trees = e.backend.supports_trees();
    let d = drive(&mut e.backend, &[300, 40, 5000, 1500], CAND, 60_000, true, |b| b.full_row_copies());
    report("lfm3", &d, vocab, CAND, &format!("draft {draft}, trees {trees}"));
    assert_eq!(trees, d.tree_rows > 0, "a backend with trees has its tree windows checked");
    if trees {
        eprintln!("lfm3 full rows: {} rows of uneven windows matched", uneven_windows(&mut e.backend, vocab));
    }
}

/// One pass checks the drafts of several streams, and each row read back is the row of its own request. The pass gives every window the
/// same padded length when that fits (the first set of lengths) and packs the windows one after another when it does not (the second),
/// and it orders them by slot, not as the step names them: a request's rows start neither at zero nor after the requests before it.
/// Slot 0 did not ask for full rows, so its rows are refused.
fn uneven_windows<B: Backend>(be: &mut B, vocab: usize) -> usize {
    let mut checked = 0;
    for (round, lens) in [[7usize, 3, 8, 1], [20, 5, 1, 30]].into_iter().enumerate() {
        let reqs = [3usize, 1, 0, 2].map(|slot| {
            let prompt = ids(50 + (10 * round + slot) as u64, 200 + 37 * slot, 60_000);
            be.watch_full_rows(slot, slot != 0);
            be.prefill(slot, 0, &prompt, CAND);
            TreeRequest {
                slot,
                tokens: ids(90 + (10 * round + slot) as u64, lens[slot], 60_000),
                parents: (0..lens[slot] as i32).map(|i| if i % 3 == 2 { i - 2 } else { i - 1 }).collect(),
                first_position: prompt.len() as u64,
            }
        });
        let out = be.step_tree(&reqs, CAND);
        assert!(be.take_error().is_none(), "windows {lens:?} failed");
        for (req, (r, rows)) in reqs.iter().zip(&out).enumerate() {
            assert_eq!(rows.len(), lens[r.slot], "windows {lens:?}, slot {}: rows", r.slot);
            for (row, c) in rows.iter().enumerate() {
                let (got, what) =
                    (be.full_row(RowAt::Step { req, row }), format!("windows {lens:?}, slot {}, row {row}", r.slot));
                if r.slot == 0 {
                    refused(got, &what);
                } else {
                    check(got, c, vocab, &what);
                    checked += 1;
                }
            }
        }
        for r in &reqs {
            be.commit_path(r.slot, &[0]);
        }
    }
    checked
}
