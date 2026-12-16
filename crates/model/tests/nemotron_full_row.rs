//! Nemotron-H Omni full-row readback on the real pack (`Backend::full_row`, the sampling penalties' exact fallback): every row the engine
//! may ask for is the row the device's top-k was cut from (`full_row_support::check`), with the pack's MTP head drafting when it has one.
//! `#[ignore]`, env-gated (`REXL3_NEMO_OMNI_DIR`).
//!
//! Covered (`full_row_support::drive`), at 64 candidates: four prompts prefilled together (the backend gathers the finished prompts'
//! rows into one head, rows 0..n; the rows come from the per-slot stash), one-row decode rounds at C=4 and C=1 (the plain and, with
//! `REXL3_NEMO_FUSED_DECODE=1`, the fused window), verify windows of five rows at C=4 and C=1. The family builds no tree windows.

mod full_row_support;

use full_row_support::{drive, report};
use gb_engine::Backend;
use gb_model::families::nemotron_h_omni::backend::{ModelOptions, NemotronBackend};
use gb_model::families::nemotron_h_omni::config::OmniConfig;
use gb_model::families::nemotron_h_omni::inventory::Inventory;
use gb_model::families::nemotron_h_omni::model::NemotronModel;
use gb_model::families::nemotron_h_omni::spec::{CostTables, SpecConfig};
use gb_model::families::nemotron_h_omni::weights::LayerPlan;
use gb_spec::SpecMode;

const CAND: usize = 64;

#[test]
#[ignore]
fn full_row_matches_device_candidates() {
    let Some(pack) = std::env::var_os("REXL3_NEMO_OMNI_DIR").map(std::path::PathBuf::from) else {
        return eprintln!("not run: REXL3_NEMO_OMNI_DIR is not set");
    };
    let text = std::fs::read_to_string(pack.join("config.json")).unwrap();
    let cfg = OmniConfig::from_json(&serde_json::from_str(&text).unwrap()).unwrap();
    let inv = Inventory::read(&pack).unwrap();
    let plan = LayerPlan::build(&cfg, &inv).unwrap_or_else(|e| panic!("{}", e.join("\n")));
    let mtp = std::env::var("REXL3_NEMO_MTP").map_or(true, |v| v != "0");
    let opts = ModelOptions { slots: 4, kv_pages: 4 * 32 + 4, max_context: 8192, prefill_rows: 512, layers: None, mtp };
    let model = NemotronModel::load(&pack, &cfg, &plan, opts).unwrap_or_else(|e| panic!("load: {e}"));
    let fused = std::env::var("REXL3_NEMO_FUSED_DECODE").is_ok_and(|v| v == "1");
    let mut be = NemotronBackend::new(model, 512).unwrap().with_fused_decode(fused);
    if mtp {
        // the MTP head drafts as the shipped profile's `--spec auto` does
        be = be.with_speculation(SpecConfig::new(SpecMode::Mtp), &CostTables::shipped()).unwrap();
    }
    assert!(matches!(be.full_rows(), gb_engine::FullRows::Readable));
    let vocab = be.vocab_size();
    let d = drive(&mut be, &[300, 1500, 77, 2600], CAND, 120_000, false, |b| b.full_row_copies());
    report("nemotron-h-omni", &d, vocab, CAND, &format!("mtp {mtp}, fused decode {fused}"));
}
