//! GLM-5.3-Flash full-row readback on the real pack (`Backend::full_row`, the sampling penalties' exact fallback): every row the engine may
//! ask for is the row the device's top-k was cut from (`full_row_support::check`), with the NextN (MTP) drafter on as the shipped profile
//! drafts. `#[ignore]`, env-gated (`REXL3_GLM_DIR`).
//!
//! Covered (`full_row_support::drive`), at 64 candidates: four prompts prefilled in one call (rows from the per-slot stash), one-row
//! decode rounds at C=4 and C=1, verify windows of five rows at C=4 and C=1 with the NextN layer's own drafts. The family builds no tree
//! windows. The two-node backend reads the same model calls on its leader (`GlmRank`), which a two-node run covers.

mod full_row_support;
mod glm_support;

use full_row_support::{drive, report};
use gb_engine::Backend;
use gb_model::families::glm::backend::GlmBackend;
use gb_model::families::glm::spec::SpecConfig;
use gb_spec::SpecMode;
use glm_support::*;

const CAND: usize = 64;

#[test]
#[ignore]
fn full_row_matches_device_candidates() {
    // the served prefill contract runs the routed experts in the large-row scratch, which a model of 128-row chunks lacks
    if std::env::var("REXL3_GLM_CHUNK_ROWS").is_err() {
        std::env::set_var("REXL3_GLM_CHUNK_ROWS", "1024");
    }
    let Some(model) = load_model_mtp(4, 4 * 32 + 4, 8192) else { return };
    let mut cfg = SpecConfig::new(SpecMode::Mtp);
    cfg.mtp_depth = 4;
    let mut be = GlmBackend::with_spec(model, cfg);
    assert!(matches!(be.full_rows(), gb_engine::FullRows::Readable));
    let vocab = be.vocab_size();
    let d = drive(&mut be, &[300, 1500, 77, 2600], CAND, 150_000, false, |b| b.full_row_copies());
    report("glm-5.3-flash", &d, vocab, CAND, &format!("MemAvailable {:.2} GiB", gib(mem_available())));
}
