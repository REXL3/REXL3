#![allow(clippy::needless_range_loop)]
//! Model-level parity tests for `Lfm3Model::forward_tree_batch` vs. serial `Lfm3Model::forward_tree`.
//!
//! Runs uneven multi-stream trees (including both linear chains and branching trees) with `candidates = 32`
//! (covering both greedy and sampling candidate sets), asserts 0-ULP bit-for-bit equality of all 32 candidate
//! IDs and logit bits, commits distinct paths on each stream via `commit_tree_path`, and verifies the next
//! step matches bit-for-bit as well. Also verifies error isolation on malformed requests and `> 64`-row fallback.
//!
//!     REXL3_LFM3_DIR=/path/to/LFM3-1.7B-SAGE-REXL3-8.00bpw \
//!       cargo test --release -p gb-model --test lfm3_tree_batch_exact -- --ignored --nocapture

use gb_engine::{Backend, RowOutput, TreeRequest};
use gb_model::families::lfm3::alloc::{Scratch, State};
use gb_model::families::lfm3::backend::Lfm3Backend;
use gb_model::families::lfm3::config::Lfm3Config;
use gb_model::families::lfm3::device::DeviceWeights;
use gb_model::families::lfm3::inventory;
use gb_model::families::lfm3::model::{Lfm3Model, MAX_TREE_ROWS};
use gb_model::families::lfm3::weights::Lfm3Weights;
use std::path::PathBuf;
use std::sync::Mutex;

static GPU_LOCK: Mutex<()> = Mutex::new(());

const CAND: usize = 32;

fn load_lfm3(slots: usize) -> Option<Lfm3Model> {
    let dir = PathBuf::from(std::env::var("REXL3_LFM3_DIR").ok()?);
    if !gb_cuda::device_available() {
        return None;
    }
    let cfg = Lfm3Config::from_dir(&dir).unwrap();
    let main = inventory::read_main(&dir).unwrap();
    let weights = Lfm3Weights::new(&cfg, &dir, main).unwrap();
    let dev_weights = DeviceWeights::load(&weights, &cfg).unwrap();
    let state = State::alloc(&cfg, slots, 2048).unwrap();
    let scratch = Scratch::alloc(&cfg, 256, true).unwrap();
    let mut model = Lfm3Model::new(cfg, dev_weights, state, scratch).unwrap();
    model.enable_trees().unwrap();
    Some(model)
}

fn assert_rows_bit_exact(label: &str, got: &[RowOutput], want: &[RowOutput]) {
    assert_eq!(got.len(), want.len(), "{label}: row count differs");
    for (r, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g.ids, w.ids, "{label} row {r}: candidate ids differ");
        let gb: Vec<u32> = g.values.iter().map(|v| v.to_bits()).collect();
        let wb: Vec<u32> = w.values.iter().map(|v| v.to_bits()).collect();
        assert_eq!(gb, wb, "{label} row {r}: candidate logit bits differ");
    }
}

fn chain_parents(n: usize) -> Vec<i32> {
    (0..n as i32).map(|i| i - 1).collect()
}

fn branching_parents(n: usize) -> Vec<i32> {
    let mut p = vec![-1i32; n];
    for i in 1..n {
        p[i] = match i % 4 {
            0 => (i - 3).max(0) as i32,
            3 => (i - 2).max(0) as i32,
            _ => (i - 1) as i32,
        };
    }
    p
}

fn make_toks(seed: u32, n: usize, vocab: usize) -> Vec<u32> {
    let v = vocab.saturating_sub(1000).max(1000) as u32;
    (0..n as u32).map(|i| 1000 + (seed.wrapping_mul(2654435761) ^ (i * 7919)) % v).collect()
}

#[test]
#[ignore]
fn lfm3_forward_tree_batch_equals_serial_across_candidates_and_commits() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 6 slots: [0, 1, 2] run forward_tree_batch; [3, 4, 5] are identical mirrors running serial forward_tree.
    let Some(mut model) = load_lfm3(6) else { return };
    let vocab = model.vocab_size();

    let prompts = [make_toks(11, 29, vocab), make_toks(23, 17, vocab), make_toks(37, 41, vocab)];
    for s in 0..3 {
        let p = &prompts[s];
        model.forward_serial(s, 0, p, &[], CAND, false, false).unwrap();
        model.state.seq_lens[s] = p.len();
        model.forward_serial(s + 3, 0, p, &[], CAND, false, false).unwrap();
        model.state.seq_lens[s + 3] = p.len();
    }

    // Step 1: uneven stream lengths (32, 11, 7 -> total 50, mixed chain + branching trees, non-ascending slot order!)
    let t1_0 = make_toks(101, 32, vocab);
    let p1_0 = chain_parents(32);
    let t1_1 = make_toks(102, 11, vocab);
    let p1_1 = branching_parents(11);
    let t1_2 = make_toks(103, 7, vocab);
    let p1_2 = branching_parents(7);

    // Deliberately pass out-of-order slots [2, 0, 1] to verify canonical slot sorting & result restoration.
    let batch1 = model
        .forward_tree_batch(
            &[(2, prompts[2].len(), &t1_2, &p1_2), (0, prompts[0].len(), &t1_0, &p1_0), (1, prompts[1].len(), &t1_1, &p1_1)],
            CAND,
        )
        .unwrap();
    let exact_path = |parents: &[i32], leaf: usize| -> Vec<usize> {
        let mut path = Vec::new();
        let mut cur = leaf as i32;
        while cur >= 0 {
            path.push(cur as usize);
            cur = parents[cur as usize];
        }
        path.reverse();
        path
    };
    let path0: Vec<usize> = (0..18).collect();
    let path1 = exact_path(&p1_1, 9);
    let path2 = exact_path(&p1_2, 5);

    // Commit batched slots immediately before serial mirror passes reuse shared TreeBufs.
    model.commit_tree_path(0, &path0).unwrap();
    model.commit_tree_path(1, &path1).unwrap();
    model.commit_tree_path(2, &path2).unwrap();

    let ser1_2 = model.forward_tree(5, prompts[2].len(), &t1_2, &p1_2, CAND, 0).unwrap();
    model.commit_tree_path(5, &path2).unwrap();
    let ser1_0 = model.forward_tree(3, prompts[0].len(), &t1_0, &p1_0, CAND, 0).unwrap();
    model.commit_tree_path(3, &path0).unwrap();
    let ser1_1 = model.forward_tree(4, prompts[1].len(), &t1_1, &p1_1, CAND, 0).unwrap();
    model.commit_tree_path(4, &path1).unwrap();

    assert_rows_bit_exact("step1 stream2 (len=7)", &batch1[0], &ser1_2);
    assert_rows_bit_exact("step1 stream0 (len=32)", &batch1[1], &ser1_0);
    assert_rows_bit_exact("step1 stream1 (len=11)", &batch1[2], &ser1_1);

    let pos0 = prompts[0].len() + path0.len();
    let pos1 = prompts[1].len() + path1.len();
    let pos2 = prompts[2].len() + path2.len();

    // Step 2: uneven lengths that hit uniform graphed bucket (15, 12, 9 -> 3x16=48) AND verify post-commit parity!
    let t2_0 = make_toks(201, 15, vocab);
    let p2_0 = branching_parents(15);
    let t2_1 = make_toks(202, 12, vocab);
    let p2_1 = chain_parents(12);
    let t2_2 = make_toks(203, 9, vocab);
    let p2_2 = branching_parents(9);

    let batch2 =
        model.forward_tree_batch(&[(0, pos0, &t2_0, &p2_0), (1, pos1, &t2_1, &p2_1), (2, pos2, &t2_2, &p2_2)], CAND).unwrap();
    let ser2_0 = model.forward_tree(3, pos0, &t2_0, &p2_0, CAND, 0).unwrap();
    let ser2_1 = model.forward_tree(4, pos1, &t2_1, &p2_1, CAND, 0).unwrap();
    let ser2_2 = model.forward_tree(5, pos2, &t2_2, &p2_2, CAND, 0).unwrap();

    assert_rows_bit_exact("step2 post-commit stream0 (len=15)", &batch2[0], &ser2_0);
    assert_rows_bit_exact("step2 post-commit stream1 (len=12)", &batch2[1], &ser2_1);
    assert_rows_bit_exact("step2 post-commit stream2 (len=9)", &batch2[2], &ser2_2);

    // Step 3: Guardrails — duplicate slots and > MAX_TREE_ROWS (64) must be rejected cleanly.
    assert!(
        model.forward_tree_batch(&[(0, pos0, &t2_0, &p2_0), (0, pos0, &t2_1, &p2_1)], CAND).is_err(),
        "duplicate slot must be rejected"
    );
    let t33 = make_toks(301, 33, vocab);
    let p33 = chain_parents(33);
    assert!(
        model.forward_tree_batch(&[(0, pos0, &t33, &p33), (1, pos1, &t33, &p33)], CAND).is_err(),
        "total > MAX_TREE_ROWS ({MAX_TREE_ROWS}) must be rejected"
    );
}

#[test]
#[ignore]
fn lfm3_backend_step_tree_isolates_invalid_request_via_serial_fallback() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model) = load_lfm3(4) else { return };
    let vocab = model.vocab_size();
    let mut backend = Lfm3Backend::new(model, 256);

    let p0 = make_toks(41, 16, vocab);
    let p1 = make_toks(42, 16, vocab);
    backend.prefill(0, 0, &p0, CAND);
    backend.prefill(1, 0, &p1, CAND);
    backend.prefill(2, 0, &p0, CAND);

    let t_good = make_toks(501, 8, vocab);
    let p_good = chain_parents(8);
    let t_bad = make_toks(502, 4, vocab);
    let p_bad = vec![0, -1, 0, 1]; // invalid root parent (must be -1)

    // Reference valid output on mirror slot 2 alone
    let want = backend.step_tree(
        &[TreeRequest { slot: 2, first_position: p0.len() as u64, tokens: t_good.clone(), parents: p_good.clone() }],
        CAND,
    );
    assert!(backend.take_error().is_none());

    // Mixed batch with 1 valid stream (slot 0) + 1 malformed stream (slot 1): must fall back to serial
    // so slot 0 still gets exact bit-identical candidates while only slot 1 fails.
    let got = backend.step_tree(
        &[
            TreeRequest { slot: 0, first_position: p0.len() as u64, tokens: t_good, parents: p_good },
            TreeRequest { slot: 1, first_position: p1.len() as u64, tokens: t_bad, parents: p_bad },
        ],
        CAND,
    );
    assert_rows_bit_exact("valid sibling stream survives malformed peer", &got[0], &want[0]);
    assert!(got[1].iter().all(|r| r.values.iter().all(|v| v.is_nan())), "malformed stream returns NaN rows");
    assert!(backend.take_error().is_some(), "malformed stream latches its error");
}
