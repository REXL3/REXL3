//! Ling-3.1 full-row readback on the real pack (`Backend::full_row`, the sampling penalties' exact fallback): every row the engine may
//! ask for is the row the device's top-k was cut from (`full_row_support::drive`, which also checks that a neutral slot's reads are
//! refused and that host copies are made only for watched slots). `#[ignore]`, env-gated (`REXL3_LING_DIR`; synthetic token ids), one
//! model per process.
//!
//! Footprint: a 512-row prefill chunk (the 4,096-row default's scratch is 4.0 GiB of the 7.4 GiB planned at 4 slots, and drove
//! MemAvailable to 1.39 GiB before) and a 12,288-token KV pool; an in-process 1,536 MiB `MemAvailable` guard on top of the support
//! module's 1 GiB one. Three slots: a C=3 verify window is 15 rows. Windows of 17 rows or more return non-finite rows from row 16 on
//! (a kernel fault outside the reader, reported on its own), so this test stays under it.

mod full_row_support;
mod ling31_support;

use full_row_support::{drive, report};
use gb_engine::Backend;
use gb_model::families::bailing_moe_v3::backend::BailingBackend;
use gb_model::families::bailing_moe_v3::config::BailingConfig;
use ling31_support::*;

const CAND: usize = 64;

#[test]
#[ignore]
fn full_row_matches_device_candidates() {
    let Some(dir) = pack_dir() else { return };
    let tight = Guard::start(1536 << 20);
    let mtp = BailingConfig::from_dir(&dir).map(|c| c.layers.len() >= 72 && c.has_mtp()).unwrap_or(false);
    let Some(model) = load_chunked(3, 12_288, mtp, 512) else { return };
    let mut be = BailingBackend::new(model, mtp);
    assert!(matches!(be.full_rows(), gb_engine::FullRows::Readable));
    let vocab = be.vocab_size();
    let d = drive(&mut be, &[300, 1500, 2600], CAND, 150_000, false, |b| b.full_row_copies());
    report("ling-3.1", &d, vocab, CAND, &format!("mtp {mtp}; MemAvailable low {:.2} GiB", gib(tight.low())));
}
