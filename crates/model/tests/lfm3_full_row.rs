//! LFM3 full-row readback on the real pack (`Backend::full_row`, the sampling penalties' exact fallback): every row the engine may ask
//! for is the row the device's top-k was cut from (`full_row_support::check`), over the backend `serve` boots, with the DFlash2 draft
//! when `REXL3_LFM3_DRAFT_DIR` names it (the runtimes draft with it). `#[ignore]`, env-gated (`REXL3_LFM3_DIR`: LFM3-1.7B or LFM3-VL-2B).
//!
//! Covered (`full_row_support::drive`), at 64 candidates: four prompts prefilled in one call, one-row decode rounds at C=4 (one batched
//! pass) and C=1, verify windows of five rows at C=4 (four passes in one step, each overwriting the head buffer) and C=1, and with a
//! draft one tree window a slot (four passes in one step).

mod full_row_support;

use full_row_support::{drive, report};
use gb_engine::Backend;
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
}
