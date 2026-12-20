//! MiniCPM5-MoE deep-prefix cache integration of the positional tensor-core attention path.
//!
//! `minicpm5_moe_prefix` proves cold == warm below the attention arithmetic threshold. This file repeats the contract
//! above it: a 2,500-row prompt is captured at the exact position-1,024 arithmetic boundary and inside a deep page,
//! then the warm continuation and following decode rows are compared bit-for-bit with the cold prefill. The synthetic
//! pack is deterministic noise, so this is an engine-contract test, never a model-quality claim.
//!
//! ```text
//! REXL3_MINICPM5_SYNTH_PACK=<pack> \
//!   cargo test --release -p gb-model --test minicpm5_moe_prefix_deep -- --nocapture --test-threads=1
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

fn prompt(n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i as u64 * 2_654_435_761 + 17) % (vocab as u64 - 32) + 16) as u32).collect()
}

/// Drive one prompt's prefill in backend slices from `done`, following whatever grid the backend applies.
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

fn cold_reference(
    b: &mut MiniCpm5Backend,
    slot: usize,
    prompt: &[u32],
    cut: usize,
    rows: &[u32],
) -> (gb_engine::RowOutput, Vec<gb_engine::RowOutput>, Vec<Captured>) {
    let (final_row, captured) = prefill_rest(b, slot, prompt, 0, &[cut]);
    let capture = captured.iter().find(|c| c.len == cut).unwrap_or_else(|| {
        panic!("the cut at {cut} was captured (got lengths {:?})", captured.iter().map(|c| c.len).collect::<Vec<_>>())
    });
    assert_eq!(capture.len, cut);
    let mut outs = Vec::new();
    let mut pos = prompt.len() as u64;
    for &tok in rows {
        let got = b.step(&[RowRequest { slot, tokens: vec![tok], first_position: pos }], 8);
        b.commit(slot, 1);
        pos += 1;
        outs.push(got[0][0].clone());
    }
    (final_row, outs, captured)
}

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

#[test]
fn deep_warm_prefill_is_bit_identical_to_cold_through_the_region_cache() {
    let Some(dir) = pack_dir() else {
        eprintln!("not run: no synthetic pack (write one with minicpm5_moe_boot::write_a_synthetic_pack --ignored)");
        return;
    };
    if !gb_cuda::device_available() {
        eprintln!("not run: no CUDA device");
        return;
    }
    let o = serve_options(dir);
    let loaded = boot(&o).unwrap();
    let budget = loaded.plan.memory.cache;
    let fingerprint = loaded.report.fingerprint.clone();
    assert!(budget.enabled(), "a 512 MiB region cache at this scale holds its entries");
    let mut b = MiniCpm5Backend::new(loaded.model, o.prefill_chunk).with_prefix_cache(budget, &fingerprint).unwrap();
    let vocab = b.m.cfg.vocab;

    let total = 2500usize;
    let p = prompt(total, vocab);
    let rows = [32u32, 39, 46, 53, 60, 67];
    // 1,024 is both page-aligned and the exact shallow/deep attention boundary; 1,500 is deep inside a page and
    // exercises copy-on-write with tensor-core rows on both sides of the restore.
    for (cut, kind) in [(1024usize, "boundary page-aligned"), (1500usize, "deep partial-page")] {
        let (cold_final, cold_rows, captured) = cold_reference(&mut b, 0, &p, cut, &rows);
        assert!(cold_final.values.iter().all(|v| v.is_finite()), "{kind}: cold final row is not finite");
        let capture = captured.iter().find(|c| c.len == cut).unwrap().clone();
        b.release(0);

        let (warm_final, warm_rows) = warm_continuation(&mut b, 1, &p, &capture, &rows);
        assert!(cold_final.bits_eq(&warm_final), "{kind}: final prefill row differs cold vs warm");
        assert_same_rows(&format!("{kind} cut at {cut}"), &cold_rows, &warm_rows);
        eprintln!("ran: {kind} cut at {cut} of {total} deep rows: warm prefill and 6 decode rows bit-identical to cold");

        b.release(1);
        b.prefix_release(capture.handle);
        for c in captured {
            if c.len != cut {
                b.prefix_release(c.handle);
            }
        }
    }
}
