//! `Scratch::planned_bytes` is the allocation: the bytes the boot plan (`--plan`) prices for the attention scratch are what
//! `Scratch::alloc` holds, at the prefill row counts a boot takes. GPU test (`#[ignore]`, needs `REXL3_INKLING2_DIR` (any
//! Inkling-2-Mini pack: its `config.json` only, no weight loads) and a CUDA device; run with `-- --ignored --nocapture`).

use gb_model::families::inkling2_loop::alloc::Scratch;
use gb_model::families::inkling2_loop::config::Inkling2Config;
use std::path::Path;

#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack's config) and a CUDA device"]
fn the_planned_scratch_is_the_allocated_scratch() {
    let Some(dir) = std::env::var_os("REXL3_INKLING2_DIR") else {
        eprintln!("not run: REXL3_INKLING2_DIR is unset");
        return;
    };
    let cfg = Inkling2Config::from_dir(Path::new(&dir)).expect("config");
    for rows in [64usize, 512, 1024, 4096] {
        let planned = Scratch::planned_bytes(&cfg, rows);
        let held = Scratch::alloc(&cfg, rows)
            .expect("these tests need a CUDA device; none is available (a skip is not a pass)")
            .total_bytes;
        assert_eq!(held, planned, "the plan prices {rows} rows at {planned} bytes; the allocation holds {held}");
    }
}
