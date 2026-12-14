//! Qwen3.8 full-row readback on the real pack (`Backend::full_row`, the sampling penalties' exact fallback): every row the engine may ask
//! for is the row the device's top-k was cut from (`full_row_support::check`), through the server's own boot (`serve::build_engine`), with
//! the DFlash2 draft when `REXL3_DRAFT_DIR` names it (draft trees then on, as served). `#[ignore]`, env-gated (`REXL3_QWEN_DIR`).
//!
//! Covered (`full_row_support::drive`), at 64 candidates: four prompts prefilled together (the short ones through `prefill_batch`, the
//! rows from the per-slot stash), one-row decode rounds at C=4 and C=1, verify windows of five rows at C=4 and C=1 with the draft's own
//! proposals, and one tree window a slot.
//!
//!     REXL3_QWEN_DIR=<pack> [REXL3_DRAFT_DIR=<dflash2 pack>] cargo test --release -p gb-model --test qwen38_full_row -- --ignored --nocapture

mod full_row_support;

use full_row_support::{drive, report};
use gb_engine::Backend;
use gb_model::serve::{build_engine, PrefixCacheOption, ServeOptions};

const CAND: usize = 64;

#[test]
#[ignore]
fn full_row_matches_device_candidates() {
    let Ok(dir) = std::env::var("REXL3_QWEN_DIR") else {
        return eprintln!("not run: REXL3_QWEN_DIR is not set");
    };
    let mut o = ServeOptions::new(dir.into());
    o.slots = 4;
    o.slots_auto = false;
    o.max_model_len = 8192;
    o.kv_tokens = Some(4 * 8192);
    o.vision = None;
    o.prefix_cache = PrefixCacheOption::Off;
    o.allow_unvalidated_pack = true;
    o.draft_dir = std::env::var("REXL3_DRAFT_DIR").ok().map(Into::into);
    let draft = o.draft_dir.is_some();
    let mut e = build_engine(&o).unwrap_or_else(|err| panic!("boot: {err}"));
    assert!(matches!(e.backend.full_rows(), gb_engine::FullRows::Readable));
    let vocab = e.backend.vocab_size();
    // 40 and 77 tokens take the batched short-prompt prefill together (one head per prompt into rows 0 and 1)
    let d = drive(&mut e.backend, &[300, 40, 77, 1500], CAND, 150_000, true, |b| b.full_row_copies());
    report("qwen3.8", &d, vocab, CAND, &format!("draft {draft}, trees {}", e.backend.supports_trees()));
}
