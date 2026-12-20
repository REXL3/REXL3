//! MiniCPM5-MoE deep-prefill integration of the positional tensor-core attention path.
//!
//! `minicpm5_moe_forward` proves chunk exactness below the attention arithmetic threshold. This file is deliberately
//! above it: a 2,500-row prompt crosses absolute position 1,024, exercises the hybrid shallow/deep launch and the
//! deep-only launch, and compares the final row's raw bf16 logits bit-for-bit across outer prefill chunkings. The
//! synthetic pack is deterministic noise, so this is an engine-contract test, never a model-quality claim.
//!
//! ```text
//! REXL3_MINICPM5_SYNTH_PACK=<pack> \
//!   cargo test --release -p gb-model --test minicpm5_moe_prefill_deep -- --nocapture --test-threads=1
//! ```

use gb_model::families::minicpm5_moe::boot::boot;
use gb_model::families::minicpm5_moe::model::{MiniCpm5MoeModel, PrefillPath};
use gb_model::forward::HeadMode;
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
    o.slots = 1;
    o.slots_auto = false;
    o.max_model_len = 4096;
    o.prefill_chunk = 4096;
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

/// Prefill `tokens` in outer chunks of `grid` rows and return the final row's raw bf16 logits.  Non-final chunks write
/// K/V only; the final chunk runs the head on its last row.
fn prefill_grid_logits(m: &mut MiniCpm5MoeModel, slot: usize, tokens: &[u32], grid: usize) -> Vec<u16> {
    m.release(slot);
    let total = tokens.len();
    let mut at = 0usize;
    while at < total {
        let n = grid.min(total - at);
        let head = if at + n == total { HeadMode::FullLastRow } else { HeadMode::None };
        m.prefill_chunk(slot, at, &tokens[at..at + n], total, head).unwrap();
        at += n;
    }
    let mut logits = vec![0u16; m.cfg.vocab];
    m.logits_row(0, &mut logits).unwrap();
    logits
}

#[test]
fn deep_prefill_logits_are_bit_identical_across_positional_attention_chunkings() {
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
    let total = 2500usize;
    assert_eq!(PrefillPath::for_prompt(total), PrefillPath::Gemm);
    let p = prompt(total, m.cfg.vocab);

    let whole = prefill_grid_logits(m, 0, &p, total);
    assert!(whole.iter().any(|&x| x != 0), "deep whole-prefill logits are all zero");
    // 1,024 lands exactly on the shallow/deep positional boundary and then uses deep-only pieces; 900 makes one outer
    // prefill call straddle it; 512 and 77 cover smaller power-of-two and irregular chunkings.
    for grid in [1024usize, 900, 512, 77] {
        let cut = prefill_grid_logits(m, 0, &p, grid);
        assert_eq!(cut, whole, "{total} rows as {grid}-row chunks: final logits differ");
        eprintln!("ran: {total}-row deep prefill as {grid}-row chunks, final logits bit-identical");
    }
}
