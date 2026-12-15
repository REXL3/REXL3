//! Real-weights check of Ling-3.1 decode/verify windows wider than 16 rows (the fragment input layout of the decode
//! plan, `group_tiles(m) >= 2`): a row's result must not depend on how many rows share its window. Every row of a wide
//! window must be rankable (finite) and its candidates (ids and f32 bits, in order) must equal the same row's from narrow
//! windows of at most 16 rows.
//!
//! - `one_slot_wide_windows` (`REXL3_LING_WIDTHS`, default `17,33`): slot 0 runs one window of `w` rows right after its
//!   prefill; slot 1, on the same prompt, runs the same tokens as consecutive windows of at most 16 rows, committing each.
//! - `many_slot_wide_windows`: the served shape (several slots' MTP verify rows in one step): 3 slots x 6 rows (18) and
//!   4 slots x 9 rows (36; 9 = eight drafts and the pending token, the most one slot verifies) in one step, against each
//!   slot's rows run alone after the same prefill.
//!
//! Before the fix, every row of a window over 16 rows differed from the narrow windows, and rows 16 on were non-finite (the
//! fused SwiGLU + down projection rotated its input into the plain layout while the decode plan read the fragment layout).
//!
//! Run: `REXL3_LING_DIR=<Ling-3.1-flash-1019 pack> cargo test --release -p gb-model --test ling31_wide_window -- --ignored
//! --test-threads=1 --nocapture`. Optional `REXL3_LING_IDS` (a folder with `ids_0.u32`, little-endian u32 token ids of
//! real text; synthetic ids otherwise), `REXL3_LING_WIDTHS` (default `17,33`). Prefill chunk 512 rows (the scratch scales with
//! it, the bits do not), a KV pool of 8192 tokens, at most 4 slots (a full-pack process with more slot states can fall under
//! the floor on a 128 GB box); an in-process 1536 MiB `MemAvailable` guard.
#[path = "ling31_support/mod.rs"]
mod ling31_support;

use gb_engine::{Backend, PrefillJob, RowOutput, RowRequest};
use gb_model::families::bailing_moe_v3::backend::BailingBackend;
use gb_model::families::bailing_moe_v3::config::BailingConfig;
use gb_model::families::bailing_moe_v3::device::BailingDevice;
use gb_model::families::bailing_moe_v3::inventory::PackInventory;
use gb_model::families::bailing_moe_v3::load::{load_pack, BailingPack};
use gb_model::families::bailing_moe_v3::model::BailingModel;
use ling31_support::*;

const CAND: usize = 64;
const CHUNK: usize = 512;
const KV: usize = 8192;

fn rankable(c: &RowOutput) -> bool {
    c.values.first().is_some_and(|v| v.is_finite())
}

fn bits(c: &RowOutput) -> (Vec<u32>, Vec<u32>) {
    (c.ids.clone(), c.values.iter().map(|v| v.to_bits()).collect())
}

fn backend(slots: usize) -> Option<BailingBackend> {
    let dir = pack_dir()?;
    let cfg = BailingConfig::from_dir(&dir).unwrap();
    let mtp = cfg.has_mtp();
    let ck = gb_exl3::checkpoint::scan(&dir, false).unwrap();
    let inv = PackInventory::from_checkpoint(&ck).unwrap();
    let pack = BailingPack::from_inventory(&inv, cfg.clone()).unwrap();
    let loaded = load_pack(&dir, &pack, &mut |_, _| {}).unwrap();
    let dev = BailingDevice::build(&cfg, &pack.weights, loaded.regions).unwrap();
    let m = BailingModel::new(cfg, dev, loaded.embedding, slots, KV, mtp, CHUNK).unwrap();
    Some(BailingBackend::new(m, mtp))
}

fn text(n: usize) -> Vec<u32> {
    if let Ok(d) = std::env::var("REXL3_LING_IDS") {
        // the first `ids_<k>.u32` long enough
        for k in 0..16 {
            let Ok(b) = std::fs::read(std::path::Path::new(&d).join(format!("ids_{k}.u32"))) else { continue };
            let v: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            if v.len() >= n {
                eprintln!("real-text ids from ids_{k}.u32");
                return v[..n].to_vec();
            }
        }
        panic!("no ids_<k>.u32 in {d} holds {n} ids");
    }
    ids(0x1171, n)
}

fn check(tag: &str, wide: &[RowOutput], narrow: &[RowOutput], g: &Guard) {
    assert_eq!(wide.len(), narrow.len());
    let bad: Vec<usize> = (0..wide.len()).filter(|&r| !rankable(&wide[r])).collect();
    let differ: Vec<usize> = (0..wide.len()).filter(|&r| bits(&wide[r]) != bits(&narrow[r])).collect();
    eprintln!(
        "{tag}: non-finite rows {bad:?}, rows differing from the narrow windows {differ:?}; low MemAvailable {:.2} GiB",
        gib(g.low())
    );
    assert!(bad.is_empty(), "{tag}: rows {bad:?} are non-finite");
    assert!(differ.is_empty(), "{tag}: rows {differ:?} differ from the same rows run in narrow windows");
}

/// Prefill `prompts[i]` into slot `slots[i]` (one burst) and return each slot's first token.
fn prefill(be: &mut BailingBackend, slots: &[usize], prompts: &[&[u32]]) -> Vec<u32> {
    let jobs: Vec<PrefillJob<'_>> = slots
        .iter()
        .zip(prompts)
        .map(|(&s, &prompt)| PrefillJob { slot: s, prompt, images: &[], done: 0, candidates: CAND })
        .collect();
    let steps = be.prefill_slices(&jobs);
    if let Some(e) = be.take_error() {
        panic!("prefill failed: {e}");
    }
    steps.iter().map(|s| s.row.as_ref().expect("one slice").ids[0]).collect()
}

fn step(be: &mut BailingBackend, reqs: &[RowRequest]) -> Vec<Vec<RowOutput>> {
    let out = be.step(reqs, CAND);
    if let Some(e) = be.take_error() {
        panic!("step of {} rows failed: {e}", reqs.iter().map(|r| r.tokens.len()).sum::<usize>());
    }
    out
}

const PROMPT: usize = 1500;

#[test]
#[ignore]
fn one_slot_wide_windows() {
    let g = Guard::start(1536 << 20);
    let widths: Vec<usize> =
        std::env::var("REXL3_LING_WIDTHS").unwrap_or_else(|_| "17,33".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let Some(mut be) = backend(2) else { return };
    eprintln!("loaded; MemAvailable {:.2} GiB (low {:.2})", gib(mem_available()), gib(g.low()));
    for &w in &widths {
        assert!(w > 16, "widths are over 16 rows");
        let all = text(PROMPT + w);
        let prompt = &all[..PROMPT];
        let first = prefill(&mut be, &[0, 1], &[prompt, prompt]);
        assert_eq!(first[0], first[1], "the two slots disagree after the same prefill");
        // the window: the pending token, then the text that follows the prompt
        let mut toks = vec![first[0]];
        toks.extend_from_slice(&all[PROMPT..PROMPT + w - 1]);
        let wide = step(&mut be, &[RowRequest { slot: 0, tokens: toks.clone(), first_position: PROMPT as u64 }]);
        be.commit(0, w);
        let mut narrow: Vec<RowOutput> = Vec::with_capacity(w);
        let mut at = 0usize;
        while at < w {
            let rows = (w - at).min(16);
            let req = RowRequest { slot: 1, tokens: toks[at..at + rows].to_vec(), first_position: (PROMPT + at) as u64 };
            narrow.extend(step(&mut be, &[req]).into_iter().next().unwrap());
            be.commit(1, rows);
            at += rows;
        }
        check(&format!("one slot, window {w}"), &wide.into_iter().next().unwrap(), &narrow, &g);
        be.release(0);
        be.release(1);
    }
}

#[test]
#[ignore]
fn many_slot_wide_windows() {
    let g = Guard::start(1536 << 20);
    let Some(mut be) = backend(4) else { return };
    eprintln!("loaded; MemAvailable {:.2} GiB (low {:.2})", gib(mem_available()), gib(g.low()));
    for (n, per) in [(3usize, 6usize), (4, 9)] {
        let all = text(PROMPT + 8 * n + per);
        // slot i: a prompt that starts 8 * i tokens in, so the slots hold different contexts
        let prompts: Vec<&[u32]> = (0..n).map(|i| &all[8 * i..8 * i + PROMPT]).collect();
        let slots: Vec<usize> = (0..n).collect();
        let reqs = |first: &[u32]| -> Vec<RowRequest> {
            (0..n)
                .map(|i| {
                    let mut t = vec![first[i]];
                    t.extend_from_slice(&all[8 * i + PROMPT..8 * i + PROMPT + per - 1]);
                    RowRequest { slot: i, tokens: t, first_position: PROMPT as u64 }
                })
                .collect()
        };
        // narrow: each slot's rows alone
        let first = prefill(&mut be, &slots, &prompts);
        let mut narrow: Vec<RowOutput> = Vec::new();
        for r in reqs(&first) {
            narrow.extend(step(&mut be, &[r]).into_iter().next().unwrap());
        }
        for &s in &slots {
            be.release(s);
        }
        // wide: every slot's rows in one step, after the same prefill
        let again = prefill(&mut be, &slots, &prompts);
        assert_eq!(first, again, "the same prefill gave different first tokens");
        let wide: Vec<RowOutput> = step(&mut be, &reqs(&again)).into_iter().flatten().collect();
        check(&format!("{n} slots x {per} rows (window {})", n * per), &wide, &narrow, &g);
        for &s in &slots {
            be.release(s);
        }
    }
}
