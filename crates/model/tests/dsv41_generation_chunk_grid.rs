//! Real-pack generation-prefill coverage for the attention-only selection compaction.
//!
//! Run on an idle single-node CUDA target:
//! `REXL3_TEST_TARGET_PACK=/models/dsv41 cargo test --release -p gb-model --test dsv41_generation_chunk_grid -- --ignored --nocapture --test-threads=1`
//! The prompt crosses the 1,152-token wide-path boundary. Every arm compares full-vocabulary logits by bits;
//! the cached arm restores a real snapshot and finishes the same prompt on a different chunk grid.

use gb_engine::{Backend, RowOutput};
use gb_model::families::deepseek_v41::engine::{build_engine, Dsv41Engine};
use gb_model::serve::{PrefixCacheOption, ServeOptions};

fn pack_options() -> Option<ServeOptions> {
    let dir = std::env::var("REXL3_TEST_TARGET_PACK").ok()?;
    let mut o = ServeOptions::new(dir.into());
    o.allow_unvalidated_pack = true;
    o.slots = 2;
    o.max_model_len = 4096;
    o.kv_tokens = None;
    o.prefill_chunk = 512;
    o.drafting = false;
    o.vision = None;
    o.prefix_cache = PrefixCacheOption::On;
    Some(o)
}

fn generation_prefill(e: &mut Dsv41Engine, slot: usize, prompt: &[u32], done: usize, chunk: usize) -> Vec<f32> {
    let b = &mut e.backend;
    if done == 0 {
        b.m.begin_slot(slot).unwrap();
    }
    let mut at = done;
    let mut last = Vec::new();
    while at < prompt.len() {
        let end = (at + chunk).min(prompt.len());
        last = b.m.prefill_logits_last_row(slot, at, &prompt[at..end]).unwrap();
        at = end;
    }
    b.m.end_slot(slot);
    last
}

fn difference(a: &[f32], b: &[f32]) -> (usize, Option<usize>, f64) {
    assert_eq!(a.len(), b.len());
    let mut count = 0;
    let mut first = None;
    let mut max_abs = 0f64;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        if x.to_bits() != y.to_bits() {
            count += 1;
            first.get_or_insert(i);
            max_abs = max_abs.max((x as f64 - y as f64).abs());
        }
    }
    (count, first, max_abs)
}

fn assert_same_row(what: &str, a: &RowOutput, b: &RowOutput) {
    assert!(a.bits_eq(b), "{what}: generation candidates differ");
}

#[test]
#[ignore = "needs REXL3_TEST_TARGET_PACK and a single-node CUDA device"]
fn generation_prefill_is_chunk_grid_and_prefix_cache_bit_invariant_past_1152_tokens() {
    let Some(o) = pack_options() else {
        eprintln!("not run: REXL3_TEST_TARGET_PACK is not set");
        return;
    };
    assert!(gb_cuda::device_available(), "a stub run is not a qualification");
    let mut e = build_engine(&o).unwrap();
    let vocab = e.backend.vocab_size();
    let prompt: Vec<u32> = (0..1_400).map(|j| 8 + ((j * 191 + j / 7) % (vocab - 16)) as u32).collect();

    let served = generation_prefill(&mut e, 0, &prompt, 0, 512);
    // Stay within the 512-row generation API contract: compare multi-row grids against the
    // 512-row served baseline. A 1,400-row single call is unsupported.
    for (label, grid) in [("64", 64), ("37", 37)] {
        let got = generation_prefill(&mut e, 0, &prompt, 0, grid);
        let (different, first, max_abs) = difference(&served, &got);
        eprintln!(
            "DSV41_GENERATION_GRID n={} served=512 chunk={label}: differing_logits={different} first={first:?} max_abs={max_abs:e}",
            prompt.len()
        );
        assert_eq!(different, 0, "generation prefill chunk {label} differs from served chunk 512");
    }

    // Measure and retain the documented single-row GEMV vs multi-row MLA/MoE residual.
    // Unlike the multi-row arms above, chunk=1 is not expected to be bit-invariant.
    let got = generation_prefill(&mut e, 0, &prompt, 0, 1);
    let (different, first, max_abs) = difference(&served, &got);
    eprintln!(
        "DSV41_GENERATION_GRID n={} served=512 chunk=1 residual=single-row-GEMV-vs-multi-row-MLA-MoE: differing_logits={different} first={first:?} max_abs={max_abs:e}",
        prompt.len()
    );
    // Print the residual without asserting: a bit-invariant chunk=1 arm is a future improvement, not a regression.

    // Take a real prefix snapshot at 1,152 tokens through the served candidate-prefill path. Restore it into another
    // slot and finish on 64-row pieces; this exercises cached generation rather than a readout-only replay.
    const CUT: usize = 1_152;
    let b = &mut e.backend;
    let mut done = 0;
    let mut captured = Vec::new();
    let mut donor_row = None;
    while done < prompt.len() {
        let step = b.prefill_slice_cuts(0, &prompt, &[], done, 20, &[CUT]);
        assert!(b.take_error().is_none(), "donor prefill failed");
        done = step.step.done;
        captured.extend(step.captured);
        donor_row = step.step.row.or(donor_row);
    }
    assert_eq!(captured.len(), 1, "the 1,152-token prefix snapshot was not taken");
    assert_eq!(captured[0].len, CUT);
    let donor_row = donor_row.expect("the donor's final generation row");
    b.release(0);

    b.prefix_restore(1, &captured[0].handle, CUT).unwrap();
    b.prefix_release(captured.remove(0).handle);
    let cached = generation_prefill(&mut e, 1, &prompt, CUT, 64);
    let (different, first, max_abs) = difference(&served, &cached);
    eprintln!(
        "DSV41_GENERATION_CACHE n={} cut={CUT} cold=512 cached_suffix=64: differing_logits={different} first={first:?} max_abs={max_abs:e}",
        prompt.len()
    );
    assert_eq!(different, 0, "cached generation differs from cold generation");

    // The candidate view of the same cold served prefill is checked independently of the full-logit comparisons above.
    let mut cold_row = None;
    let mut done = 0;
    while done < prompt.len() {
        let step = e.backend.prefill_slice(0, &prompt, &[], done, 20);
        done = step.done;
        cold_row = step.row.or(cold_row);
    }
    assert!(e.backend.take_error().is_none(), "cold candidate prefill failed");
    assert_same_row("snapshot donor vs cold", &donor_row, &cold_row.expect("cold final generation row"));
}

/// The aliased scratch price is what `Scratch::new` allocates: `Dsv4Scratch::own_bytes` charges the Dsv4-owned block
/// once and the MoE arena's shared `q`/`o`/`qr`/`kv` views zero extra at the shipping rows; 32 and 128 rows exercise
/// the fallback where the MoE arena cannot hold the shared layout. Both contract contexts are checked against explicit
/// expected byte totals. A pure CPU check (no pack, no device), so it runs in stub CI too.
#[test]
fn scratch_price_charges_the_aliased_dsv4_own_block_at_every_chunk_depth() {
    use gb_cuda::dsv4_attn::{Dsv4Config, Dsv4Scratch};
    use gb_cuda::dsv4_moe::MoeScratch;
    use gb_model::families::deepseek_v41::config::DeepseekV41Config;
    use gb_model::families::deepseek_v41::model::Scratch;

    let cfg =
        DeepseekV41Config::from_json(&serde_json::from_str(include_str!("../../../testdata/deepseek_v41/config.json")).unwrap())
            .unwrap();
    let dcfg = Dsv4Config::v41();
    let align4k = |n: usize| (n + 4095) & !4095;
    let hd = |n: usize| n * 2;
    // in a CUDA build `exl3_linear::linear_workspace_bytes` adds its real decode workspace inside `MoeScratch`
    // at 32, 128, 512 and 1,024 rows (the smaller fast-path workspace still dominates at 2,048 and 4,096)
    let expected = if gb_cuda::rt::kernels_built() {
        [
            (32usize, 262_144usize, 77_784_960u64),
            (32, 1_048_576, 123_922_304),
            (128, 262_144, 168_352_000),
            (128, 1_048_576, 168_352_000),
            (512, 262_144, 237_475_584),
            (512, 1_048_576, 237_475_584),
            (1024, 262_144, 421_723_904),
            (1024, 1_048_576, 421_723_904),
            (2048, 262_144, 812_138_752),
            (2048, 1_048_576, 812_138_752),
            (4096, 262_144, 1_595_367_680),
            (4096, 1_048_576, 1_595_367_680),
        ]
    } else {
        [
            (32usize, 262_144usize, 70_446_976u64),
            (32, 1_048_576, 116_584_320),
            (128, 262_144, 161_608_448),
            (128, 1_048_576, 161_608_448),
            (512, 262_144, 233_109_760),
            (512, 1_048_576, 233_109_760),
            (1024, 262_144, 420_528_384),
            (1024, 1_048_576, 420_528_384),
            (2048, 262_144, 812_138_752),
            (2048, 1_048_576, 812_138_752),
            (4096, 262_144, 1_595_367_680),
            (4096, 1_048_576, 1_595_367_680),
        ]
    };
    for (rows, ctx, want) in expected {
        let base_moe =
            MoeScratch::bytes_for(rows, cfg.moe.experts_per_token, cfg.hidden, cfg.moe.intermediate, cfg.moe.routed_experts)
                as usize;
        // `Scratch` floors the shared MoE arena to `shared_prefix_bytes` plus the scratch the widest query projection reads
        // prompts with, and the Dsv4-owned block to the shared expert's, so both keep one arithmetic at small chunks
        // (`+0 B` at `rows >= 1024`; a stub build has no scratch to hold).
        let exact =
            |k: usize, n: usize| gb_cuda::exl3_linear::prefill_scratch_bytes(gb_cuda::fp8_linear::EXACT_PREFILL_MIN_ROWS, k, n);
        let wq_b = exact(cfg.q_lora_rank, cfg.heads * cfg.head_dim);
        let floor = if wq_b > 0 { align4k(Dsv4Scratch::shared_prefix_bytes(&dcfg, rows, ctx) + wq_b) } else { 0 };
        let ffn = exact(cfg.hidden, cfg.moe.intermediate).max(exact(cfg.moe.intermediate, cfg.hidden));
        let moe = base_moe.max(floor);
        let base_own = Dsv4Scratch::own_bytes(&dcfg, rows, ctx, base_moe, 0);
        let floored_own = Dsv4Scratch::own_bytes(&dcfg, rows, ctx, moe, ffn);
        if rows >= 1024 {
            assert_eq!(moe, base_moe, "rows {rows} ctx {ctx}: MLA arena floor must add 0 bytes at wide chunks");
            assert_eq!(floored_own, base_own, "rows {rows} ctx {ctx}: the shared expert's floor must add 0 bytes at wide chunks");
        } else if rows == 512 {
            assert_eq!(
                Dsv4Scratch::own_bytes(&dcfg, rows, ctx, base_moe, ffn),
                base_own,
                "the shared expert's floor adds nothing at 512"
            );
        }
        let want_total = (want as i64 + (moe as i64 - base_moe as i64) + (floored_own as i64 - base_own as i64)) as u64;
        assert_eq!(Scratch::bytes_for(&cfg, rows, ctx), want_total, "rows {rows} ctx {ctx}: the aliased scratch price moved");
        // explicit expected `own_bytes` from the geometry: the Dsv4-owned block (`oq_olora` + `out` + `compact_idxs`,
        // each 4,096-aligned) plus the raw `qo`/`qr`/`kv` only when the MoE arena cannot hold the shared layout
        let score_rows = Dsv4Scratch::score_rows(&dcfg, rows, ctx);
        let nc = gb_cuda::dsv4_attn::compress_slots_max(&dcfg, ctx);
        let win_stage = align4k((dcfg.window + rows) * dcfg.head_dim * 2);
        let topk_stage = align4k(rows * (dcfg.window + dcfg.index_topk) * 4);
        let cand_off = win_stage + topk_stage;
        let olora_bytes = (hd(rows * dcfg.o_groups * dcfg.o_lora) + 15) & !15;
        let cand_bytes = (score_rows * nc + 15) & !15;
        let bscore_bytes = align4k(score_rows * nc.div_ceil(8) * 4);
        let oq_olora = cand_off + olora_bytes.max(cand_bytes) + bscore_bytes;
        let out_b = hd(rows * dcfg.dim);
        let compact = rows * (dcfg.window + dcfg.index_topk) * 4;
        let own_block = align4k(oq_olora) + align4k(out_b) + align4k(compact);
        let qo_b = hd(rows * dcfg.n_heads * dcfg.head_dim).max(
            align4k(hd(rows * dcfg.head_dim)) * 3
                + align4k(hd(rows * dcfg.index_dim))
                + align4k(hd(rows * dcfg.index_heads * dcfg.index_dim))
                + align4k(rows * dcfg.index_heads * 4)
                + align4k(score_rows * nc * 4),
        );
        let total_shared = align4k(qo_b) + align4k(hd(rows * dcfg.q_lora)) + align4k(hd(rows * dcfg.head_dim));
        let want_own = if moe > total_shared {
            own_block
        } else if moe >= qo_b {
            own_block + hd(rows * dcfg.q_lora) + hd(rows * dcfg.head_dim)
        } else {
            own_block + qo_b + hd(rows * dcfg.q_lora) + hd(rows * dcfg.head_dim)
        };
        assert_eq!(
            Dsv4Scratch::own_bytes(&dcfg, rows, ctx, moe, 0),
            want_own,
            "rows {rows} ctx {ctx}: own_bytes must equal the explicit block-plus-fallback geometry"
        );
        let unaliased = Dsv4Scratch::bytes(&dcfg, rows, ctx);
        if moe > total_shared {
            assert!(want_own < unaliased, "rows {rows} ctx {ctx}: the aliased own bytes must be below the unaliased sum");
            assert!(moe >= unaliased - want_own, "rows {rows} ctx {ctx}: the arena must be able to hold the shared views");
        } else {
            assert!(
                moe <= total_shared,
                "rows {rows} ctx {ctx}: the fallback only runs when the MoE arena cannot hold the shared layout"
            );
            assert!(
                want_own >= unaliased,
                "rows {rows} ctx {ctx}: the fallback adds alignment padding to the separate allocations"
            );
        }
    }
    // the 270 MiB the fix buys at the shipping chunk (270 MiB exactly, old price less new):
    assert_eq!(1_878_483_200u64 - Scratch::bytes_for(&cfg, 4096, 1_048_576), 270 << 20);
}

/// Print-only probe of the one-row tail piece at the shipped chunk 512. A 513-token prompt stays below the 1,152-token
/// wide-path boundary. A 1,537-token prompt (512 x 3 + 1) crosses it and ends in a one-row piece at chunk 512. Each
/// length is compared with arms that have no one-row piece (257-row and 171-row grids) and with chunk 1. Nothing is
/// asserted.
#[test]
#[ignore = "needs REXL3_TEST_TARGET_PACK and a single-node CUDA device"]
fn generation_one_row_tail_probe_at_shipped_chunk_512_prints_residual() {
    let Some(o) = pack_options() else {
        eprintln!("not run: REXL3_TEST_TARGET_PACK is not set");
        return;
    };
    assert!(gb_cuda::device_available(), "a stub run is not a qualification");
    let mut e = build_engine(&o).unwrap();
    let vocab = e.backend.vocab_size();
    for (n, pieces) in [(513usize, "512+1"), (1_537, "512x3+1")] {
        let prompt: Vec<u32> = (0..n).map(|j| 8 + ((j * 191 + j / 7) % (vocab - 16)) as u32).collect();
        let served = generation_prefill(&mut e, 0, &prompt, 0, 512);
        for (label, chunk) in [("257", 257), ("171", 171), ("1", 1)] {
            let got = generation_prefill(&mut e, 0, &prompt, 0, chunk);
            let (different, first, max_abs) = difference(&served, &got);
            eprintln!(
                "DSV41_ONE_ROW_TAIL n={n} served=512 (pieces {pieces}) chunk={label}: differing_logits={different} first={first:?} max_abs={max_abs:e}"
            );
        }

        // A single call above the generation API's 512-row contract; record how it is refused.
        e.backend.m.begin_slot(0).unwrap();
        let whole = e.backend.m.prefill_logits_last_row(0, 0, &prompt);
        match &whole {
            Ok(v) => eprintln!("DSV41_ONE_ROW_TAIL n={n} whole single call: accepted, {} logits", v.len()),
            Err(err) => eprintln!("DSV41_ONE_ROW_TAIL n={n} whole single call: refused: {err:?}"),
        }
        e.backend.m.end_slot(0);
    }
}
