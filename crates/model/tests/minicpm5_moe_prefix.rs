//! MiniCPM5-MoE pure-KV prefix cache on the synthetic full-geometry pack.
//!
//! The pack is deterministic noise, so this file makes no model-quality claim. What it proves is the cache contract:
//! a warm prefill resumed from a snapshot is bit-for-bit the cold prefill of the same prompt, on a page-aligned cut and
//! on a cut inside a page (the copy-on-write path); the pool mode's entries live in the KV pool's pages, which the
//! release of a handle returns exactly; and a continuation that would change arithmetic arms is refused, never silently
//! resumed. Every comparison is bit-for-bit.
//!
//! ```text
//! REXL3_MINICPM5_SYNTH_PACK=<pack> \
//!   cargo test --release -p gb-model --test minicpm5_moe_prefix -- --nocapture --test-threads=1
//! ```

use gb_engine::{Backend, CutStep, RowRequest};
use gb_model::families::minicpm5_moe::backend::MiniCpm5Backend;
use gb_model::families::minicpm5_moe::boot::boot;
use gb_model::serve::{PrefixCacheOption, ServeOptions};
use gb_sched::prefix::Captured;
use std::path::PathBuf;

fn pack_dir() -> Option<PathBuf> {
    let dir = std::env::var("REXL3_MINICPM5_SYNTH_PACK")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/wikiwayne/.hermes/cache/scratch/minicpm5/synth-pack-1bit"));
    (dir.join("config.json").exists() && dir.join("model.safetensors").exists()).then_some(dir)
}

fn serve_options(dir: PathBuf) -> ServeOptions {
    let mut o = ServeOptions::new(dir);
    o.slots = 2;
    o.slots_auto = false;
    o.max_model_len = 4096;
    o.prefill_chunk = 512;
    o.floor_bytes = 1 << 30;
    o.allow_unvalidated_pack = true;
    o.prefix_cache = PrefixCacheOption::Mib(512);
    o.vision = None;
    o.drafting = false;
    o
}

fn region_backend(o: &ServeOptions) -> MiniCpm5Backend {
    let loaded = boot(o).unwrap();
    let budget = loaded.plan.memory.cache;
    let fingerprint = loaded.report.fingerprint.clone();
    assert!(budget.enabled(), "a 512 MiB region cache at this scale holds its entries");
    MiniCpm5Backend::new(loaded.model, o.prefill_chunk).with_prefix_cache(budget, &fingerprint).unwrap()
}

fn pool_backend(o: &ServeOptions) -> MiniCpm5Backend {
    let mut o = o.clone();
    o.slots = 1; // the pool planner is single-sequence by design
    o.prefix_cache = PrefixCacheOption::On;
    o.prefix_pool = true;
    let loaded = boot(&o).unwrap();
    let budget = loaded.plan.memory.cache;
    let fingerprint = loaded.report.fingerprint.clone();
    assert!(budget.enabled() && budget.page_blocks == 0, "a pool cache owns no pages of its own");
    MiniCpm5Backend::new(loaded.model, o.prefill_chunk).with_pool_prefix_cache(budget, &fingerprint).unwrap()
}

fn prompt(n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i as u64 * 2_654_435_761 + 17) % (vocab as u64 - 32) + 16) as u32).collect()
}

fn decode_tokens(n: usize) -> Vec<u32> {
    (0..n as u32).map(|j| 32 + j * 7).collect()
}

/// Drive one prompt's prefill in backend slices from `done`, following whatever grid the backend applies. Returns the
/// final-row output and everything captured on the way.
fn prefill_rest(
    b: &mut MiniCpm5Backend,
    slot: usize,
    prompt: &[u32],
    mut done: usize,
    cuts: &[usize],
) -> (gb_engine::RowOutput, Vec<Captured>) {
    let mut captured = Vec::new();
    loop {
        let CutStep { step, captured: caps } = b.prefill_slice_cuts(slot, prompt, &[], done, 8, cuts);
        assert!(step.done > done, "slot {slot}: a slice made no progress at {done}");
        done = step.done;
        captured.extend(caps);
        if let Some(row) = step.row {
            assert!(done == prompt.len(), "candidates before the prompt end at {done} of {}", prompt.len());
            return (row, captured);
        }
    }
}

/// Prefill `prompt` cold in `slot` with a capture planned at `cut`, then decode `rows` tokens one at a time. The
/// caller releases or reuses the slot afterwards.
fn cold_reference(
    b: &mut MiniCpm5Backend,
    slot: usize,
    prompt: &[u32],
    cut: usize,
    rows: &[u32],
) -> (gb_engine::RowOutput, Vec<gb_engine::RowOutput>, Vec<Captured>) {
    let (final_row, captured) = prefill_rest(b, slot, prompt, 0, &[cut]);
    assert!(
        captured.iter().any(|c| c.len == cut),
        "the cut at {cut} was captured (got lengths {:?})",
        captured.iter().map(|c| c.len).collect::<Vec<_>>()
    );
    let mut outs = Vec::new();
    let mut pos = prompt.len() as u64;
    for &tok in rows {
        let got = b.step(&[RowRequest { slot, tokens: vec![tok], first_position: pos }], 8);
        b.commit(slot, 1);
        pos += 1;
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].len(), 1);
        assert!(got[0][0].values.iter().all(|v| v.is_finite()), "cold decode row is not finite");
        outs.push(got[0][0].clone());
    }
    (final_row, outs, captured)
}

/// Restore `slot` from the capture at `len`, finish the prompt and decode the same rows; the caller compares.
fn warm_continuation(
    b: &mut MiniCpm5Backend,
    slot: usize,
    prompt: &[u32],
    capture: &Captured,
    rows: &[u32],
) -> (gb_engine::RowOutput, Vec<gb_engine::RowOutput>) {
    b.prefix_restore(slot, &capture.handle, capture.len).map_err(|e| format!("restore: {e}")).unwrap();
    let (final_row, extra) = prefill_rest(b, slot, prompt, capture.len, &[]);
    assert!(extra.is_empty(), "no cuts were planned on the warm prefill");
    let mut outs = Vec::new();
    let mut pos = prompt.len() as u64;
    for &tok in rows {
        let got = b.step(&[RowRequest { slot, tokens: vec![tok], first_position: pos }], 8);
        b.commit(slot, 1);
        pos += 1;
        outs.push(got[0][0].clone());
    }
    (final_row, outs)
}

fn assert_same_rows(what: &str, cold: &[gb_engine::RowOutput], warm: &[gb_engine::RowOutput]) {
    assert_eq!(cold.len(), warm.len(), "{what}: row count");
    for (j, (c, w)) in cold.iter().zip(warm).enumerate() {
        assert!(c.bits_eq(w), "{what}: row {j} differs");
    }
}

/// One boot of the region cache, then every cold/warm check on it: a page-aligned cut and a partial-page cut, and the
/// cross-arm refusal. (One boot, like the forward test, because the 13,157-linear pack is expensive to load.)
#[test]
fn warm_prefill_is_bit_identical_to_cold_through_the_region_cache() {
    let Some(dir) = pack_dir() else {
        eprintln!("not run: no synthetic pack (write one with minicpm5_moe_boot::write_a_synthetic_pack --ignored)");
        return;
    };
    if !gb_cuda::device_available() {
        eprintln!("not run: no CUDA device");
        return;
    }
    let o = serve_options(dir);
    let mut b = region_backend(&o);
    let vocab = b.m.cfg.vocab;

    // 700 rows: the pinned-GEMM arm (total > 128), three partial chunks of the 512-row serving chunk.
    let total = 700usize;
    let p = prompt(total, vocab);
    let rows = decode_tokens(6);

    for (cut, kind) in [(512usize, "page-aligned"), (600usize, "partial-page")] {
        let (cold_final, cold_rows, captured) = cold_reference(&mut b, 0, &p, cut, &rows);
        assert!(cold_final.values.iter().all(|v| v.is_finite()), "{kind}: cold final row is not finite");
        let capture = captured.iter().find(|c| c.len == cut).unwrap().clone();
        b.release(0);

        // the warm prefill of the same prompt in another slot resumes at the cut; every bit is the cold prefill's
        let (warm_final, warm_rows) = warm_continuation(&mut b, 1, &p, &capture, &rows);
        assert!(cold_final.bits_eq(&warm_final), "{kind}: final prefill row differs cold vs warm");
        assert_same_rows(&format!("{kind} cut at {cut}"), &cold_rows, &warm_rows);
        eprintln!("ran: {kind} cut at {cut} of {total} rows: warm prefill and 6 decode rows bit-identical to cold");

        b.release(1);
        b.prefix_release(capture.handle);
        for c in captured {
            if c.len != cut {
                b.prefix_release(c.handle);
            }
        }
    }

    // A snapshot made under the pinned-GEMM arm resumed into a prompt short enough for the GEMV arm is refused, never
    // silently continued: the rows would be bit-different arithmetic.
    let cut = 100usize; // inside the GEMV rows band, but the donor prompt of 700 rows is a GEMM-arm prompt
    let (cold_final, cold_rows, captured) = cold_reference(&mut b, 0, &p, cut, &rows);
    assert!(cold_final.values.iter().all(|v| v.is_finite()));
    let capture = captured.iter().find(|c| c.len == cut).unwrap().clone();
    b.release(0);
    b.prefix_restore(1, &capture.handle, cut).map_err(|e| format!("restore: {e}")).unwrap();
    let short = p[..120].to_vec(); // total 120 <= 128: the GEMV arm
    let step = b.prefill_slice(1, &short, &[], cut, 8);
    let row = step.row.expect("a failed slice still answers a terminal row");
    assert!(row.values.iter().all(|v| v.is_nan()), "a cross-arm continuation must be NaN rows, not silent wrong bits");
    let err = b.take_error().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("arithmetic"), "the refusal names the arithmetic arm, got: {err}");
    eprintln!("ran: a cross-arm restore was refused with NaN rows and a named error");

    // the same snapshot resumed into a prompt of the same arm is the exact warm path again; the cold reference of
    // this same prompt was recorded above and is slot-invariant (positions, not slots, decide the arithmetic)
    let (warm_final, warm_rows) = warm_continuation(&mut b, 1, &p, &capture, &rows);
    assert!(cold_final.bits_eq(&warm_final), "same-arm restore after the refusal: final row differs");
    assert_same_rows("same-arm restore after the refusal", &cold_rows, &warm_rows);
    eprintln!("ran: the same snapshot resumed in-arm is bit-identical again");
    b.release(1);
    b.prefix_release(capture.handle);
}

/// One boot of `--prefix-cache pool`: entries hold the KV pool's own pages, a release returns every one of them, and
/// the warm path is bit-identical there too.
#[test]
fn pool_entries_share_the_kv_pool_and_released_pages_are_reused() {
    let Some(dir) = pack_dir() else {
        eprintln!("not run: no synthetic pack");
        return;
    };
    if !gb_cuda::device_available() {
        eprintln!("not run: no CUDA device");
        return;
    }
    let o = serve_options(dir);
    let mut b = pool_backend(&o);
    assert!(b.prefix_pool_room().is_some(), "pool mode reports the room the engine evicts against");
    let vocab = b.m.cfg.vocab;

    let total = 700usize;
    let p = prompt(total, vocab);
    let rows = decode_tokens(4);
    let cut = 600usize; // 2 full pages + a partial one: 3 pages held by the entry

    let free0 = b.m.kv_tab.free_blocks();
    let (cold_final, cold_rows, captured) = cold_reference(&mut b, 0, &p, cut, &rows);
    assert!(cold_final.values.iter().all(|v| v.is_finite()));
    let capture = captured.iter().find(|c| c.len == cut).unwrap().clone();
    let held_pages = capture.handle.pages.len();
    assert_eq!(held_pages, 3, "600 tokens span 3 pages of 256");

    // the donor's release frees nothing the entry holds: exactly the pages past the cut return to the pool
    let donor_pages = b.m.kv_tab.blocks_of(0).len();
    b.release(0);
    let free_after_release = b.m.kv_tab.free_blocks();
    assert_eq!(
        free_after_release,
        free0 - held_pages,
        "the entry keeps its {held_pages} pages out of the pool (donor had {donor_pages}, free {free0} -> {free_after_release})"
    );

    // warm restore in the same (now empty) slot: the copy-on-write page is a pool allocation on top of the entry's pages
    let (warm_final, warm_rows) = warm_continuation(&mut b, 0, &p, &capture, &rows);
    assert!(cold_final.bits_eq(&warm_final), "pool: final prefill row differs cold vs warm");
    assert_same_rows("pool cut at 600", &cold_rows, &warm_rows);
    eprintln!("ran: pool-mode warm prefill and 4 decode rows bit-identical to cold");

    // eviction is the engine calling release: every page of the entry returns, and a later sequence can use them
    b.release(0);
    b.prefix_release(capture.handle.clone());
    for c in captured {
        if c.len != cut {
            b.prefix_release(c.handle);
        }
    }
    assert_eq!(b.m.kv_tab.free_blocks(), free0, "every page returned after the handles were released");

    let (again_final, _c) = prefill_rest(&mut b, 0, &p, 0, &[]);
    assert!(again_final.values.iter().all(|v| v.is_finite()), "the reused pool serves a fresh prefill");
    assert!(cold_final.bits_eq(&again_final), "a fresh prefill on the reused pages is the same cold bits");
    eprintln!("ran: released entry pages returned to the pool and serve a bit-identical fresh prefill");
    b.release(0);
}
