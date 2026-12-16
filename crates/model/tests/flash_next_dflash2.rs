//! GPU tests of speculation with a DFlash2 draft on the whole Qwen3.8-Flash-Next model. All `#[ignore]` and env-gated:
//! `REXL3_FLASH_NEXT_DIR` (the target pack), `REXL3_FN_DRAFT_DIR` (a local DFlash2 draft: the published checkpoint or an EXL3
//! quantization of it) and `REXL3_FLASH_NEXT_REF` (a directory with `ids_0.u32`, little-endian u32 prompt ids, at least 2,401 of them).
//! Without them a test prints "not run". One model per process: run with `--test-threads=1` under the GPU lock.
//!
//! ```text
//! REXL3_FLASH_NEXT_DIR=~/models/flashnext-exl3-3.05bpw REXL3_FN_DRAFT_DIR=<draft> REXL3_FLASH_NEXT_REF=<dir with ids_0.u32> \
//!   cargo test --release -p gb-model --test flash_next_dflash2 -- --ignored --nocapture --test-threads=1
//! ```
//!
//! * `dflash2_in_the_loop_equals_serial`: the draft proposes up to seven tokens, a verify window decides, the accepted prefix is committed:
//!   the greedy stream and every byte of the slot's state equal plain one-row decoding, on a short prompt and on one past the QSA dense
//!   threshold and the draft's 2,048-position window, at depths 7 and 3; the draft is good, not merely harmless (an acceptance floor).
//! * `two_sequences_draft_in_one_round_and_equal_their_serial_runs`: both sequences draft in one batched call and verify in one window of
//!   two sequences: each stream and state equals its serial run.
//! * `a_snapshot_keeps_the_drafts_window`: a prefix snapshot restored into another slot gives that slot the same draft context, bit for bit,
//!   and, after the same suffix, the same drafts as the slot it was taken from.
/// The target pack, the draft and the directory with `ids_0.u32`.
const ENV: [&str; 3] = ["REXL3_FLASH_NEXT_DIR", "REXL3_FN_DRAFT_DIR", "REXL3_FLASH_NEXT_REF"];
/// MiB the restricted sub-head adds on the shipped 3.05 bpw target (a planning figure the load must reproduce).
const SUB_HEAD_MIB: Option<u64> = Some(183);
/// Tokens a round the draft must reach on the shipped pair.
fn min_tokens_per_round() -> f64 {
    1.3
}
include!("recipe_dflash2/cases.rs");
