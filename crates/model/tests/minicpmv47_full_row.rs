//! MiniCPM-V-4.7 full-row readback on the real pack (`Backend::full_row`, the sampling penalties' exact fallback): every row the engine may
//! ask for is the row the device's top-k was cut from (`full_row_support::check`), over the backend `serve` boots, with the DSpark draft
//! when `REXL3_DSPARK_DIR` names it (the shipped profile drafts with it). `#[ignore]`, env-gated (`REXL3_MINICPM_DIR`).
//!
//! Covered (`full_row_support::drive`), at 64 candidates: four prompts prefilled in one call (each prompt's head overwrites row 0, so the
//! rows come from the per-slot stash), one-row decode rounds at C=4 and C=1, verify windows of five rows at C=4 and C=1 with the draft's
//! own proposals. The family builds no tree windows.

mod full_row_support;
mod minicpmv4_7_support;

use full_row_support::{drive, report};
use gb_engine::Backend;
use gb_model::families::minicpmv4_7::boot::{boot_with, BootExtras};
use gb_model::families::minicpmv4_7::config::MiniCpmConfig;
use gb_model::families::minicpmv4_7::engine::engine_from;
use gb_model::serve::{PrefixCacheOption, ServeOptions};

const CAND: usize = 64;

#[test]
#[ignore]
fn full_row_matches_device_candidates() {
    let Some(dir) = minicpmv4_7_support::pack_dir() else { return };
    let cfg = MiniCpmConfig::from_dir(&dir).unwrap();
    let mut o = ServeOptions::new(dir);
    o.slots = 4;
    o.slots_auto = false;
    o.allow_unvalidated_pack = true;
    o.max_model_len = 8192;
    o.prefill_chunk = 2048;
    o.prefix_cache = PrefixCacheOption::Off;
    o.draft_dir = std::env::var_os("REXL3_DSPARK_DIR").map(Into::into);
    let draft = o.draft_dir.is_some();
    let loaded = boot_with(&o, BootExtras { allow_truncated_layers: cfg.layers < 40 }).unwrap_or_else(|e| panic!("boot: {e}"));
    let mut e = engine_from(loaded, &o).unwrap_or_else(|e| panic!("engine: {e}"));
    let be = &mut e.backend;
    assert!(matches!(be.full_rows(), gb_engine::FullRows::Readable));
    let vocab = be.vocab_size();
    let d = drive(be, &[300, 1500, 77, 2600], CAND, 150_000, false, |b| b.full_row_copies());
    report("minicpm-v-4.7", &d, vocab, CAND, &format!("draft {draft}, head fp16 {}", be.m.logits_are_f16()));
}
