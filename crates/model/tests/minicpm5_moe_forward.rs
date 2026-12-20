//! MiniCPM5-MoE serial-forward self-consistency on the synthetic full-geometry pack.
//!
//! The pack is deterministic noise, so this file deliberately makes no model-quality or reference-oracle claim. What it
//! proves is the engine contract that does not depend on the weights' meaning: one prompt is one function of its tokens
//! no matter how prefill is chunked, and a verification window is exactly the same rows decoded one at a time. Every
//! comparison is bit-for-bit.
//!
//! ```text
//! REXL3_MINICPM5_SYNTH_PACK=<pack> \
//!   cargo test --release -p gb-model --test minicpm5_moe_forward -- --nocapture --test-threads=1
//! ```

use gb_engine::RowRequest;
use gb_model::families::minicpm5_moe::boot::boot;
use gb_model::families::minicpm5_moe::model::{MiniCpm5MoeModel, PrefillPath};
use gb_model::forward::{Candidates, HeadMode};
use gb_model::rows::RowBatch;
use gb_model::serve::{PrefixCacheOption, ServeOptions};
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
    o.prefix_cache = PrefixCacheOption::Off;
    o.vision = None;
    o.drafting = false;
    o
}

fn prompt(n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i as u64 * 2_654_435_761 + 17) % (vocab as u64 - 32) + 16) as u32).collect()
}

fn chain(slot: usize, first: usize, tokens: &[u32]) -> RowBatch {
    RowBatch::from_requests(&[RowRequest { slot, first_position: first as u64, tokens: tokens.to_vec() }])
}

fn prefill_grid(m: &mut MiniCpm5MoeModel, slot: usize, tokens: &[u32], grid: usize, count: usize) -> Candidates {
    m.release(slot);
    let total = tokens.len();
    let mut at = 0usize;
    let mut last = None;
    while at < total {
        let n = grid.min(total - at);
        let head = if at + n == total { HeadMode::Candidates(count) } else { HeadMode::None };
        let got = m.prefill_chunk(slot, at, &tokens[at..at + n], total, head).unwrap();
        if at + n == total {
            last = got;
        }
        at += n;
    }
    last.expect("the final chunk was asked for candidates")
}

fn assert_same_candidates(what: &str, a: &Candidates, b: &Candidates) {
    assert_eq!((a.rows, a.count), (b.rows, b.count), "{what}: shape");
    assert_eq!(a.ids, b.ids, "{what}: candidate ids");
    assert_eq!(a.vals, b.vals, "{what}: candidate value bits");
}

fn assert_finite(c: &Candidates, what: &str) {
    assert!(c.vals.iter().all(|v| v.is_finite()), "{what}: non-finite candidate value");
    assert!(c.ids.iter().all(|&id| id >= 0), "{what}: negative candidate id");
}

/// One boot, then every forward self-consistency check on it. (Keeping this one GPU test monolithic avoids loading the
/// 13,157-linear pack once per assertion.)
#[test]
fn serial_forward_is_chunk_and_window_exact_on_the_synthetic_pack() {
    let Some(dir) = pack_dir() else {
        eprintln!("not run: no synthetic pack (write one with minicpm5_moe_boot::write_a_synthetic_pack --ignored)");
        return;
    };
    if !gb_cuda::device_available() {
        eprintln!("not run: no CUDA device");
        return;
    }
    let mut loaded = boot(&serve_options(dir)).unwrap();
    let m = &mut loaded.model;
    let vocab = m.cfg.vocab;

    // Both arithmetic arms, cut several ways. 100 rows exercises the <=128 GEMV arm past the fused MoE kernel's 64-row
    // launch width; 390 rows exercises the pinned-GEMM arm and the grouped MoE prefill.
    for (total, grids) in [(100usize, vec![100usize, 5, 17, 64]), (390usize, vec![390usize, 3, 97, 128, 257])] {
        assert_eq!(PrefillPath::for_prompt(total), if total <= 128 { PrefillPath::Gemv } else { PrefillPath::Gemm });
        let p = prompt(total, vocab);
        let whole = prefill_grid(m, 0, &p, total, 8);
        assert_finite(&whole, &format!("{total}-row whole prefill"));
        for grid in grids.iter().copied().skip(1) {
            let cut = prefill_grid(m, 0, &p, grid, 8);
            assert_same_candidates(&format!("{total} rows as {grid}-row chunks"), &whole, &cut);
        }
        eprintln!("ran: {total} rows, identical last-row bits on {} chunk grids", grids.len());
    }

    // A wide window is the same function as the same rows decoded one at a time. Widths include the fused MoE decode
    // kernel's full 64-row launch width.
    let total = 390usize;
    let p = prompt(total, vocab);
    for width in [1usize, 2, 7, 16, 64] {
        let rows = prompt(width, vocab).into_iter().map(|t| t / 3 + 11).collect::<Vec<_>>();
        prefill_grid(m, 0, &p, total, 1);
        let wide = m.window_candidates(&chain(0, total, &rows), 8).unwrap();
        m.commit(0, total, width).unwrap();
        m.flush().unwrap();
        assert_finite(&wide, &format!("window of {width}"));

        prefill_grid(m, 0, &p, total, 1);
        for (j, &tok) in rows.iter().enumerate() {
            let one = m.window_candidates(&chain(0, total + j, &[tok]), 8).unwrap();
            m.commit(0, total + j, 1).unwrap();
            let c = wide.count;
            let want_ids = &wide.ids[j * c..(j + 1) * c];
            let want_vals = &wide.vals[j * c..(j + 1) * c];
            assert_eq!(&one.ids[..c], want_ids, "width {width}, serial row {j}: candidate ids");
            assert_eq!(&one.vals[..c], want_vals, "width {width}, serial row {j}: candidate value bits");
        }
        m.flush().unwrap();
        eprintln!("ran: a window of {width} rows equals the same rows decoded serially, bit for bit");
    }

    // A window may mix sequence slots. Prefill two different prompts, read serial one-row answers as the reference,
    // then run the same rows as one mixed 16-row window and compare row for row.
    let len0 = 100usize;
    let len1 = 390usize;
    let p0 = prompt(len0, vocab);
    let p1 = prompt(len1, vocab).into_iter().map(|t| (t + 997) % (vocab as u32 - 1)).collect::<Vec<_>>();
    let rows0 = prompt(8, vocab).into_iter().map(|t| t / 5 + 23).collect::<Vec<_>>();
    let rows1 = prompt(8, vocab).into_iter().map(|t| t / 7 + 31).collect::<Vec<_>>();
    let mut serial_ids = Vec::new();
    let mut serial_vals = Vec::new();
    for (slot, len, base, rows) in [(0usize, len0, &p0, &rows0), (1usize, len1, &p1, &rows1)] {
        prefill_grid(m, slot, base, len0.min(len1), 1);
        for (j, &tok) in rows.iter().enumerate() {
            let one = m.window_candidates(&chain(slot, len + j, &[tok]), 8).unwrap();
            serial_ids.extend_from_slice(&one.ids);
            serial_vals.extend_from_slice(&one.vals);
        }
    }
    for (slot, base) in [(0usize, &p0), (1usize, &p1)] {
        prefill_grid(m, slot, base, len0.min(len1), 1);
    }
    let mixed = gb_model::rows::RowBatch::from_requests(&[
        RowRequest { slot: 0, first_position: len0 as u64, tokens: rows0.clone() },
        RowRequest { slot: 1, first_position: len1 as u64, tokens: rows1.clone() },
    ]);
    let wide = m.window_candidates(&mixed, 8).unwrap();
    assert_eq!(wide.ids, serial_ids, "mixed-slot window: candidate ids");
    assert_eq!(wide.vals, serial_vals, "mixed-slot window: candidate value bits");
    eprintln!("ran: a mixed-slot window of 16 rows equals per-slot serial rows, bit for bit");
}
