//! Inkling-2-Mini (`inkling2_loop`) CPU contract tests for the DSpark drafter's equations and its draft/verify bookkeeping.
//!
//! The device path (`dspark::propose_slot`) is not covered here: it needs a GPU. These tests pin the host reference the device must
//! match (`dspark::*_host`, written from `dspark.py`: `_rope`, `_block_forward`, `rnn_gates`, `softcap`, `accept_lengths`), and the
//! round arithmetic the engine relies on (`dspark::MAX_DRAFTS` drafts per round, the accepted prefix, the rows a commit keeps).
//! The expected values are computed by hand in each test.

use gb_model::families::inkling2_loop::dspark::{
    accept_len_host, block_attention_host, rnn_gates_host, rope_host, softcap_host, DRAFT_BLOCK, MAX_DRAFTS,
};

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

#[test]
fn the_block_is_the_reference_block_and_each_round_drafts_block_minus_one() {
    // `config.json` `mtp_config.block_size` is 8 (1 anchor + 7 drafted tokens, `gamma = 7`)
    assert_eq!(DRAFT_BLOCK, 8);
    assert_eq!(MAX_DRAFTS, 7);
}

#[test]
fn rope_at_position_zero_is_the_identity_and_it_is_a_rotation_elsewhere() {
    let mut x = vec![0.3f32, -1.2, 0.7, 2.0];
    let before = x.clone();
    rope_host(&mut x, 0, 10_000.0);
    assert_eq!(x, before, "cos 0 = 1, sin 0 = 0 at position 0");

    // head_dim 4, position 1: the first pair turns by 1 radian (inv_freq 1), the second by 0.01 (10000^-0.5)
    let mut y = vec![1.0f32, 0.0, 0.0, 0.0];
    rope_host(&mut y, 1, 10_000.0);
    // neox pairs are (i, i + 2): x[0] = cos(1), x[2] = sin(1); the second pair is zero
    assert!(close(y[0], 1f32.cos()) && close(y[2], 1f32.sin()) && close(y[1], 0.0) && close(y[3], 0.0), "{y:?}");

    let mut z = vec![0.5f32, -0.25, 1.5, 0.75, -2.0, 0.1, 0.0, 3.0];
    let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
    let n0 = norm(&z);
    rope_host(&mut z, 37, 1_000_000.0);
    assert!((norm(&z) - n0).abs() < 1e-3, "rotation keeps the norm");
}

#[test]
fn block_attention_with_equal_keys_is_the_mean_of_the_values_over_context_and_block() {
    // heads 2, kv 1, head_dim 2, context 2, block 2: keys all zero (equal scores), values 1..8 by row
    let (heads, kv, hd, ctx, block) = (2, 1, 2, 2, 2);
    let k = vec![0f32; (ctx + block) * kv * hd];
    let v: Vec<f32> = (1..=8).map(|x| x as f32).collect(); // rows [1,2] [3,4] [5,6] [7,8]
    let q = vec![0.3f32; block * heads * hd];
    let out = block_attention_host(&q, &k, &v, ctx, block, heads, kv, hd, None);
    // mean of rows: x = (1+3+5+7)/4 = 4, y = (2+4+6+8)/4 = 5, for every query row and head
    assert_eq!(out.len(), block * heads * hd);
    for row in out.chunks(heads * hd) {
        assert_eq!(row, &[4.0, 5.0, 4.0, 5.0]);
    }
}

#[test]
fn a_sliding_layer_keeps_only_keys_within_the_window_of_each_query() {
    // window 1: query j (position ctx + j) keeps the keys with q_pos - k_pos < 1, i.e. position >= q_pos
    let (heads, kv, hd, ctx, block) = (1, 1, 2, 2, 2);
    let k = vec![0f32; (ctx + block) * hd];
    let v: Vec<f32> = (1..=8).map(|x| x as f32).collect();
    let q = vec![0f32; block * hd];
    let out = block_attention_host(&q, &k, &v, ctx, block, heads, kv, hd, Some(1));
    assert_eq!(&out[..2], &[6.0, 7.0], "query at position 2 sees keys 2 and 3 only: (5+7)/2, (6+8)/2");
    assert_eq!(&out[2..], &[7.0, 8.0], "query at position 3 sees key 3 only");
    // a window wider than the sequence is the full (non-causal) attention
    let full = block_attention_host(&q, &k, &v, ctx, block, heads, kv, hd, Some(100));
    assert_eq!(&full[..2], &[4.0, 5.0]);
}

#[test]
fn grouped_query_heads_read_their_kv_head_as_h_over_the_group_size() {
    // 4 query heads over 2 kv heads (group 2), head_dim 1, context 1 + block 2 = 3 keys. kv head 0 holds the values p+1,
    // kv head 1 holds 100 (p+1): heads 0 and 1 average kv 0, heads 2 and 3 average kv 1.
    let (heads, kv, hd, ctx, block) = (4, 2, 1, 1, 2);
    let k = vec![0f32; (ctx + block) * kv * hd];
    let mut v = Vec::new();
    for p in 0..3 {
        v.push((p + 1) as f32);
        v.push(100.0 * (p + 1) as f32);
    }
    let q = vec![1.0f32; block * heads * hd];
    let out = block_attention_host(&q, &k, &v, ctx, block, heads, kv, hd, None);
    for row in out.chunks(heads * hd) {
        assert!(close(row[0], 2.0) && close(row[1], 2.0), "kv head 0: mean of 1,2,3");
        assert!(close(row[2], 200.0) && close(row[3], 200.0), "kv head 1: mean of 100,200,300");
    }
}

#[test]
fn the_markov_gate_is_not_inverted_and_the_candidate_and_output_are_tanh() {
    let r = 2;
    // gate = sigmoid(0) = 0.5: state' = 0.5 * state + 0.5 * tanh(0) = 0.5 * state; latent = tanh(0) = 0
    let (next, latent) = rnn_gates_host(&[0.0; 6], &[1.0, 1.0]);
    assert_eq!((next.as_slice(), latent.as_slice()), (&[0.5f32, 0.5][..], &[0.0f32, 0.0][..]));
    // a saturated gate keeps the state: gate ~ 1 => state' ~ state (not the candidate)
    let mut proj = vec![30.0f32; 2]; // gate
    proj.extend([5.0, 5.0]); // candidate tanh(5) ~ 1
    proj.extend([0.5, -0.5]); // output
    let (next, latent) = rnn_gates_host(&proj, &[0.25, -0.75]);
    assert!(close(next[0], 0.25) && close(next[1], -0.75), "gate near 1 keeps the state: {next:?}");
    assert!(close(latent[0], 0.5f32.tanh()) && close(latent[1], (-0.5f32).tanh()));
    assert_eq!(r, next.len());
}

#[test]
fn the_logit_softcap_is_tanh_over_the_cap_times_the_cap() {
    assert_eq!(softcap_host(0.0, 30.0), 0.0);
    assert!((softcap_host(1.0e6, 30.0) - 30.0).abs() < 1e-3, "saturates at the cap");
    assert!((softcap_host(0.5, 30.0) - 0.5).abs() < 1e-3, "is the identity near zero");
    assert!(softcap_host(-1.0e6, 30.0) > -30.0 - 1e-3);
}

#[test]
fn a_draft_round_accepts_the_leading_run_of_matches_and_no_more() {
    // the engine keeps the anchor row plus the accepted drafts: a round that drafts 7 and accepts 3 keeps 4 rows
    assert_eq!(accept_len_host(&[11, 12, 13, 14, 15, 16, 17], &[11, 12, 13, 9, 15, 16, 17]), 3, "a mismatch ends the run");
    assert_eq!(accept_len_host(&[5, 6], &[5, 6]), 2);
    assert_eq!(accept_len_host(&[7], &[8]), 0, "a first-token miss accepts nothing");
    assert_eq!(accept_len_host(&[], &[]), 0);
    let drafted = MAX_DRAFTS;
    let accepted = accept_len_host(&[1, 2, 3, 4, 5, 6, 7], &[1, 2, 3, 4, 5, 6, 7]);
    assert_eq!((drafted, accepted, accepted + 1), (7, 7, 8), "a full accept keeps the whole block of 8 rows");
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// The speculative rollback decision, the prefix cache's byte layout and the drafter choice. These are pure: the device copies they
// describe run only on a GPU, and the GPU gate is what proves them bit-exact.

use gb_model::families::inkling2_loop::alloc::{KvMode, State};
use gb_model::families::inkling2_loop::backend::{
    kv_snapshot_bytes, namespace_of, prefix_snapshot_bytes, recurrent_bytes, rollback_plan, Rollback, PREFIX_CAP_TOKENS,
};
use gb_model::families::inkling2_loop::config::Inkling2Config;
use gb_model::families::inkling2_loop::engine::{draft_source, prefix_slots, DraftSource};
use gb_model::families::inkling2_loop::memory::full_passes;
use gb_spec::SpecMode;
use std::path::Path;

fn testdata_config() -> Inkling2Config {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/families/inkling2_loop/testdata");
    Inkling2Config::from_dir(&dir).expect("the testdata config parses")
}

#[test]
fn a_round_keeps_all_its_rows_or_replays_exactly_the_kept_ones() {
    // the engine keeps the anchor plus the accepted drafts: a block of 8 that accepts 3 keeps 4 rows and replays them
    assert_eq!(rollback_plan(8, 8), Ok(Rollback::Keep), "a full accept runs nothing twice");
    assert_eq!(rollback_plan(8, 4), Ok(Rollback::Replay(4)));
    assert_eq!(rollback_plan(8, 1), Ok(Rollback::Replay(1)), "a first-token miss keeps the anchor only");
    assert!(rollback_plan(8, 0).is_err(), "the anchor is always kept, so zero is a bug");
    assert!(rollback_plan(8, 9).is_err(), "keeping more rows than ran is a bug");
    assert!(rollback_plan(300, 3).is_err(), "a round past one page is outside the ring margin the rollback relies on");
}

#[test]
fn the_prefix_snapshot_is_exactly_the_device_state_a_slot_owns_for_the_cap() {
    // `State::planned_bytes` prices the whole device state; a one-slot state of `cap` tokens owns the same KV, the same short-conv
    // histories and an 8-byte block table per page pair, so subtracting the tables must leave the snapshot's bytes exactly
    let cfg = testdata_config();
    for cap in [256usize, 1024, 4096] {
        let max_pages = cap / 256;
        let tables = 2 * (max_pages * 4) as u64;
        let planned = State::planned_bytes(&cfg, 1, cap, KvMode::Bf16, false);
        assert_eq!(prefix_snapshot_bytes(&cfg, KvMode::Bf16, cap, false), planned - tables, "cap {cap}");
    }
    // the Q4 KV is smaller than BF16 and the snapshot follows it
    assert!(prefix_snapshot_bytes(&cfg, KvMode::Q4, 4096, false) < prefix_snapshot_bytes(&cfg, KvMode::Bf16, 4096, false));
}

#[test]
fn the_snapshot_grows_by_whole_pages_of_every_full_pass_and_the_drafter_adds_only_its_taps() {
    let cfg = testdata_config();
    // one page of K and of V for every full-attention pass; the SWA rings are the same at every cap
    let per_page = full_passes(&cfg) * 2 * KvMode::Bf16.page_bytes(cfg.kv_heads) as u64;
    assert_eq!(kv_snapshot_bytes(&cfg, KvMode::Bf16, 512) - kv_snapshot_bytes(&cfg, KvMode::Bf16, 256), per_page);
    assert_eq!(kv_snapshot_bytes(&cfg, KvMode::Bf16, 1024) - kv_snapshot_bytes(&cfg, KvMode::Bf16, 512), 2 * per_page);
    assert_eq!(
        kv_snapshot_bytes(&cfg, KvMode::Bf16, 768),
        kv_snapshot_bytes(&cfg, KvMode::Bf16, 1024) - per_page,
        "a partial page is a whole page"
    );
    // the drafter's snapshot adds its taps plus its context KV caches (full layer paged + SWA rings)
    let taps = (cfg.mtp.target_layer_ids.len() * cfg.hidden * 2) as u64;
    let dspark_kv = gb_model::families::inkling2_loop::backend::dspark_kv_snapshot_bytes(&cfg, 4096);
    assert_eq!(
        prefix_snapshot_bytes(&cfg, KvMode::Bf16, 4096, true) - prefix_snapshot_bytes(&cfg, KvMode::Bf16, 4096, false),
        taps + dspark_kv
    );
    assert_eq!(recurrent_bytes(&cfg, true) - recurrent_bytes(&cfg, false), taps);
    assert!(PREFIX_CAP_TOKENS % 256 == 0, "the cap is a whole number of pages");
}

#[test]
fn the_snapshot_fits_a_region_and_the_region_holds_whole_snapshots_only() {
    let cfg = testdata_config();
    let snap = prefix_snapshot_bytes(&cfg, KvMode::Bf16, PREFIX_CAP_TOKENS, false);
    assert!(snap > 0);
    assert_eq!(prefix_slots(1024, snap), ((1024u64 << 20) / snap) as usize, "whole snapshots only");
    assert_eq!(prefix_slots(0, snap), 0);
    assert_eq!(prefix_slots(1, 0), 0, "a zero-byte snapshot is refused rather than divided by");
}

#[test]
fn the_namespace_separates_every_layout_the_snapshot_depends_on() {
    let cfg = testdata_config();
    let a = namespace_of(&cfg, KvMode::Bf16, 1024, false);
    assert_eq!(a, namespace_of(&cfg, KvMode::Bf16, 1024, false), "stable for the same layout");
    assert_ne!(a, namespace_of(&cfg, KvMode::Q4, 1024, false), "the KV dtype changes the snapshot");
    assert_ne!(a, namespace_of(&cfg, KvMode::Bf16, 2048, false), "the cap changes the snapshot size");
    assert_ne!(a, namespace_of(&cfg, KvMode::Bf16, 1024, true), "a drafter adds its taps");
}

#[test]
fn the_drafter_is_the_sidecar_then_the_copy_drafter_then_none_and_copy_never_loads_the_sidecar() {
    // the sidecar drafts only when the spec allows the MTP head
    assert_eq!(draft_source(true, SpecMode::Auto, true), DraftSource::Dspark);
    assert_eq!(draft_source(true, SpecMode::Mtp, true), DraftSource::Dspark);
    // `--spec copy` is the copy drafter alone, even with a sidecar in the pack
    assert_eq!(draft_source(true, SpecMode::Copy, true), DraftSource::Copy);
    // no sidecar: `auto` and `copy` draft with the copy drafter, `mtp` runs serially (a clean fallback, not an error)
    assert_eq!(draft_source(true, SpecMode::Auto, false), DraftSource::Copy);
    assert_eq!(draft_source(true, SpecMode::Copy, false), DraftSource::Copy);
    assert_eq!(draft_source(true, SpecMode::Mtp, false), DraftSource::Serial);
    // `--spec none` and `--no-drafts` are serial whatever the pack holds
    assert_eq!(draft_source(true, SpecMode::None, true), DraftSource::Serial);
    assert_eq!(draft_source(false, SpecMode::Auto, true), DraftSource::Serial);
}

#[test]
fn msg_pass_slab_offset_rejects_prelude_and_coda_layers_without_underflow() {
    use gb_model::families::inkling2_loop::model::msg_pass_slab_offset;

    let cfg = testdata_config();
    let lc = &cfg.loop_config;
    let slab = cfg.hidden * 4;
    // Prelude (0..core_start) and coda (core_end..layers) have no pass-wide message slab;
    // calling on phys < core_start must return None instead of wrapping `phys - core_start`.
    for phys in 0..lc.core_start {
        for which in 0..4 {
            assert_eq!(msg_pass_slab_offset(phys, lc.core_start, lc.core_end, which, slab), None);
        }
    }
    for phys in lc.core_end..cfg.layers {
        for which in 0..4 {
            assert_eq!(msg_pass_slab_offset(phys, lc.core_start, lc.core_end, which, slab), None);
        }
    }
    // Every looped-core layer maps contiguously to `(j * 4 + which) * slab`, and invalid `which` is rejected.
    for phys in lc.core_start..lc.core_end {
        let j = phys - lc.core_start;
        for which in 0..4 {
            assert_eq!(msg_pass_slab_offset(phys, lc.core_start, lc.core_end, which, slab), Some((j * 4 + which) * slab));
        }
        assert_eq!(msg_pass_slab_offset(phys, lc.core_start, lc.core_end, 4, slab), None);
    }
}
