//! Inkling-2-Mini prompt prefill: one arithmetic for every prompt row ([`PassKind::Prompt`]), so the bits of a prompt's last row do not
//! depend on how the prompt was cut.
//!
//! * chunked == whole: the same prompt prefilled in slices of different sizes (one device pass per slice, and passes of at most 512 rows)
//!   gives the same last-row logits, bit for bit: a 300-token prompt in one slice vs 64-row and 1-row slices; a 9,217-token prompt (past
//!   the 1,024 window, the 1,536-row ring and 8,192) in slices of 512 (a 1-row tail), 485 (a 2-row tail), 256 (slices ending at 1,024,
//!   1,536 and 8,192) and 300;
//! * cached == cold with a PARTIAL hit: a snapshot taken at a cut N of a prompt, restored into a slot that another prompt filled, and
//!   the prompt's remaining M tokens prefilled from N as a tail give the cold prefill's last-row logits bit for bit (N mid-page and
//!   mid-tile; M of 1, 2 and 300).
//!
//! GPU tests: they need an Inkling-2-Mini pack in `REXL3_INKLING2_DIR` and a CUDA device. Without the variable they print `not run`
//! and pass. Run on the GB10 with:
//! `REXL3_INKLING2_DIR=<pack> cargo test --release -p gb-model --test inkling2_loop_prefill -- --ignored --nocapture`

use gb_engine::{Backend, RowOutput};
use gb_model::families::inkling2_loop::alloc::{KvMode, Scratch, State};
use gb_model::families::inkling2_loop::backend::Inkling2Backend;
use gb_model::families::inkling2_loop::config::Inkling2Config;
use gb_model::families::inkling2_loop::device::DeviceWeights;
use gb_model::families::inkling2_loop::inventory;
use gb_model::families::inkling2_loop::model::Inkling2Model;
use gb_model::families::inkling2_loop::weights::Inkling2Weights;
use gb_model::families::inkling2_loop::SIDECAR;
use std::path::{Path, PathBuf};

const SLOTS: usize = 2;
const SCRATCH_ROWS: usize = 512;

fn backend(dir: &Path, prefill_chunk: usize, max_ctx: usize) -> Result<Inkling2Backend, String> {
    let cfg = Inkling2Config::from_dir(dir)?;
    let main = inventory::read_main(dir)?;
    let sidecar_path = dir.join(SIDECAR);
    let sidecar = if sidecar_path.is_file() { Some(inventory::read_shard(&sidecar_path)?) } else { None };
    let meta = Inkling2Weights::new(&cfg, dir, main, sidecar)?;
    let cfg = meta.config().clone();
    let dev = DeviceWeights::load(dir, &meta, false, false)?;
    let state = State::alloc(&cfg, SLOTS, max_ctx, KvMode::Bf16, false).map_err(|e| e.to_string())?;
    let scratch = Scratch::alloc(&cfg, SCRATCH_ROWS).map_err(|e| e.to_string())?;
    let model = Inkling2Model::new(cfg, dev, state, scratch).map_err(|e| e.to_string())?;
    Ok(Inkling2Backend::new(model, prefill_chunk))
}

/// A deterministic prompt of `n` token ids below `vocab` (ids 0..99 are left to the specials).
fn prompt(n: usize, vocab: u32) -> Vec<u32> {
    (0..n).map(|i| 100 + ((i as u32).wrapping_mul(7919).wrapping_add(13) % (vocab - 100))).collect()
}

/// Prefill `toks` into `slot` from `done` in the slices the backend's `prefill_chunk` gives, and return the prompt's last row.
fn prefill_from(b: &mut Inkling2Backend, slot: usize, toks: &[u32], mut done: usize) -> RowOutput {
    let mut last = None;
    while done < toks.len() {
        let step = b.prefill_slice(slot, toks, &[], done, 8);
        assert!(b.take_error().is_none(), "prefill failed at {done}: a device pass refused the rows");
        assert!(step.done > done, "the prefill made no progress at {done}");
        done = step.done;
        if step.row.is_some() {
            last = step.row;
        }
    }
    last.expect("the prompt's last row")
}

fn prefill_all(b: &mut Inkling2Backend, slot: usize, toks: &[u32]) -> RowOutput {
    prefill_from(b, slot, toks, 0)
}

fn bits(r: &RowOutput) -> (Vec<u32>, Vec<u32>) {
    (r.ids.clone(), r.values.iter().map(|v| v.to_bits()).collect())
}

/// The GPU tests of this file run one at a time: the family's small-pass kernels keep process-global device scratch (`g_route_lg`,
/// `g_mg`, `g_topk_*` in `csrc/inkling2_loop.cu`), so two models stepping at once in one process would race on it.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

fn pack_dir() -> Option<PathBuf> {
    let d = std::env::var_os("REXL3_INKLING2_DIR").map(PathBuf::from);
    if d.is_none() {
        eprintln!("not run: REXL3_INKLING2_DIR is unset");
    }
    d
}

#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack) and a CUDA device"]
fn a_prompt_longer_than_one_device_pass_prefills_to_the_same_bits_as_small_slices() {
    let _gpu = gpu_lock();
    let Some(dir) = pack_dir() else { return };
    let vocab = Inkling2Config::from_dir(&dir).expect("config").unpadded_vocab as u32;
    let toks = prompt(300, vocab);

    // one slice: 300 rows in one device pass
    let mut whole = backend(&dir, SCRATCH_ROWS, 4096).expect("the whole-prompt backend");
    let a = prefill_all(&mut whole, 0, &toks);
    // one copy of the weights at a time: two engines do not fit a 24 GiB card side by side
    drop(whole);
    // 64-row slices, and 1-row slices (every prompt row its own pass: still the prompt arithmetic, not the decode scan)
    for chunk in [64usize, 1] {
        let mut sliced = backend(&dir, chunk, 4096).expect("the sliced backend");
        let b = prefill_all(&mut sliced, 0, &toks);
        assert_eq!(bits(&a), bits(&b), "the last row of a prompt depends on how it is sliced ({chunk}-row slices)");
        eprintln!("prefill of {} tokens: the whole slice and {chunk}-row slices agree bit for bit", toks.len());
    }
}

#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack) and a CUDA device"]
fn a_long_prompt_prefills_to_the_same_bits_at_every_chunk_size() {
    let _gpu = gpu_lock();
    let Some(dir) = pack_dir() else { return };
    let vocab = Inkling2Config::from_dir(&dir).expect("config").unpadded_vocab as u32;
    // 9,217 = 2 x 4,096 + 1,025 = 18 x 512 + 1 = 19 x 485 + 2: past the window, the ring and 8,192
    let toks = prompt(9217, vocab);
    let mut want: Option<(usize, (Vec<u32>, Vec<u32>))> = None;
    for chunk in [4096usize, 2048, 512, 485, 256, 300] {
        let t0 = std::time::Instant::now();
        let mut b = backend(&dir, chunk, 16384).expect("the backend");
        let r = bits(&prefill_all(&mut b, 0, &toks));
        eprintln!(
            "prefill of {} tokens in {chunk}-row slices: {:.2} s (boot included), top-1 id {}",
            toks.len(),
            t0.elapsed().as_secs_f64(),
            r.0[0]
        );
        match &want {
            None => want = Some((chunk, r)),
            Some((c0, w)) => assert_eq!(w, &r, "{} tokens: {chunk}-row slices != {c0}-row slices", toks.len()),
        }
    }
    eprintln!("prefill of {} tokens: slices of 4096, 2048, 512, 485, 256 and 300 rows agree bit for bit", toks.len());
}

#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack) and a CUDA device"]
fn a_partial_prefix_hit_prefills_the_tail_to_the_cold_bits() {
    let _gpu = gpu_lock();
    let Some(dir) = pack_dir() else { return };
    let cfg = Inkling2Config::from_dir(&dir).expect("config");
    let vocab = cfg.unpadded_vocab as u32;
    let mut b =
        backend(&dir, SCRATCH_ROWS, 16384).expect("the backend").with_prefix_cache(&cfg, 2, 16384).expect("the prefix cache");
    // (N, M): N mid-page and mid-tile (1,061 = 4 x 256 + 37; 8,227 = 32 x 256 + 35), tails of 1, 2 and 300 tokens
    for &(n, m) in &[(1061usize, 1usize), (1061, 2), (1061, 300), (8227, 1), (8227, 300)] {
        let toks = prompt(n + m, vocab);
        // cold: the whole prompt in slot 0
        let cold = bits(&prefill_all(&mut b, 0, &toks));
        // the same prompt in slot 1 with a snapshot cut at N (the slice is split there)
        let (mut done, mut snap, mut last) = (0usize, None, None);
        while done < toks.len() {
            let c = b.prefill_slice_cuts(1, &toks, &[], done, 8, &[n]);
            assert!(b.take_error().is_none(), "the cut prefill failed at {done}");
            assert!(c.step.done > done, "no progress at {done}");
            done = c.step.done;
            for cap in c.captured {
                assert_eq!(cap.len, n, "a snapshot at another length");
                snap = Some(cap.handle);
            }
            if c.step.row.is_some() {
                last = c.step.row;
            }
        }
        let cut = bits(&last.expect("the cut prefill's last row"));
        assert_eq!(cold, cut, "N {n} M {m}: a prefill split at the snapshot cut != the cold prefill");
        let handle = snap.expect("the snapshot at N");
        // overwrite slot 0 with ANOTHER prompt, longer than N + M (every page and ring slot the restore must bring back now holds other
        // keys), then restore N tokens into it and prefill the M-token tail as prompt rows
        let other: Vec<u32> =
            (0..n + m + 300).map(|i| 100 + ((i as u32).wrapping_mul(104_729).wrapping_add(17) % (vocab - 100))).collect();
        let _ = prefill_all(&mut b, 0, &other);
        b.prefix_restore(0, &handle, n).expect("the restore");
        let hit = bits(&prefill_from(&mut b, 0, &toks, n));
        assert_eq!(cold, hit, "N {n} M {m}: the tail after a partial hit != the cold prefill");
        b.prefix_release(handle);
        b.release(0);
        b.release(1);
        eprintln!(
            "partial hit N {n} + tail {m}: the restored tail's last row == cold, bit for bit (and the cut prefill == cold)"
        );
    }
}
