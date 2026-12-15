//! Inkling-2-Mini `prompt_logprobs` readout (`Backend::score_slice` with `score_begin(.., all_rows = true)`): every prompt row's
//! log-sum-exp, chosen logit and top 20 are reduced on the device from the row's softcapped f32 logits.
//!
//! * the device records equal the records of the full logits rows reduced on the host in f64 (`RowRecords::from_rows`): the same top
//!   ids and top logits and chosen logits bit for bit, the log-sum-exp within 2e-6 relative (fp32 against f64);
//! * the records do not depend on the readout's slice size (128 and 300 rows give the same bits), as a prompt row's arithmetic does not.
//!
//! GPU tests: they need an Inkling-2-Mini pack in `REXL3_INKLING2_DIR` and a CUDA device (without the variable they print `not run`).
//! `REXL3_INKLING2_DIR=<pack> cargo test --release -p gb-model --test inkling2_loop_readout -- --ignored --nocapture`

use gb_engine::score::RowRecords;
use gb_engine::Backend;
use gb_model::families::inkling2_loop::alloc::{KvMode, Scratch, State};
use gb_model::families::inkling2_loop::backend::Inkling2Backend;
use gb_model::families::inkling2_loop::config::Inkling2Config;
use gb_model::families::inkling2_loop::device::DeviceWeights;
use gb_model::families::inkling2_loop::inventory;
use gb_model::families::inkling2_loop::model::{Inkling2Model, PassKind};
use gb_model::families::inkling2_loop::weights::Inkling2Weights;
use gb_model::families::inkling2_loop::SIDECAR;
use std::path::{Path, PathBuf};

const SCRATCH_ROWS: usize = 512;

fn backend(dir: &Path, prefill_chunk: usize) -> Result<Inkling2Backend, String> {
    let cfg = Inkling2Config::from_dir(dir)?;
    let main = inventory::read_main(dir)?;
    let sidecar_path = dir.join(SIDECAR);
    let sidecar = if sidecar_path.is_file() { Some(inventory::read_shard(&sidecar_path)?) } else { None };
    let meta = Inkling2Weights::new(&cfg, dir, main, sidecar)?;
    let dev = DeviceWeights::load(dir, &meta, false, false)?;
    let state = State::alloc(&cfg, 2, 4096, KvMode::Bf16, false).map_err(|e| e.to_string())?;
    let scratch = Scratch::alloc(&cfg, SCRATCH_ROWS).map_err(|e| e.to_string())?;
    let model = Inkling2Model::new(cfg, dev, state, scratch).map_err(|e| e.to_string())?;
    Ok(Inkling2Backend::new(model, prefill_chunk))
}

fn prompt(n: usize, vocab: u32) -> Vec<u32> {
    (0..n).map(|i| 100 + ((i as u32).wrapping_mul(7919).wrapping_add(13) % (vocab - 100))).collect()
}

fn pack_dir() -> Option<PathBuf> {
    let d = std::env::var_os("REXL3_INKLING2_DIR").map(PathBuf::from);
    if d.is_none() {
        eprintln!("not run: REXL3_INKLING2_DIR is unset");
    }
    d
}

/// The readout of `toks` in slot 0 through the backend's score path; also the last row's logits it returned.
fn readout(b: &mut Inkling2Backend, toks: &[u32]) -> (RowRecords, Vec<f32>) {
    b.score_begin(0, true);
    let mut done = 0;
    let mut last = None;
    while done < toks.len() {
        let step = b.score_slice(0, toks, done, &[]).expect("a readout slice");
        assert!(step.done > done, "the readout made no progress at {done}");
        done = step.done;
        if step.row.is_some() {
            last = step.row;
        }
    }
    let rec = b.take_score_records(0).expect("the records");
    b.release(0);
    (rec, last.expect("the last row's logits"))
}

#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack) and a CUDA device"]
fn the_device_readout_equals_the_host_reduction_of_the_full_rows_at_every_slice_size() {
    let Some(dir) = pack_dir() else { return };
    let cfg = Inkling2Config::from_dir(&dir).expect("config");
    let (vocab, padded) = (cfg.unpadded_vocab, cfg.lm_head_width());
    let toks = prompt(700, vocab as u32);
    let mut b = backend(&dir, 128).expect("the backend");
    let (rec, last) = readout(&mut b, &toks);
    assert_eq!(rec.rows(), toks.len());
    assert_eq!(rec.k, 20);

    // the full rows: the same prompt passes with every row emitting, the logits read whole (128-row passes, as the readout's)
    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(toks.len());
    let mut at = 0;
    while at < toks.len() {
        let end = (at + 128).min(toks.len());
        b.model.forward_slot(1, at, &toks[at..end], &[], 1, true, PassKind::Prompt).expect("a full-row pass");
        b.model.commit(1, end - at);
        let mut buf = vec![0f32; (end - at) * padded];
        b.model.scratch.logits.download_range(0, &mut buf).expect("logits");
        rows.extend(buf.chunks_exact(padded).map(|r| r[..vocab].to_vec()));
        at = end;
    }
    let want = RowRecords::from_rows(&rows, &toks);
    assert_eq!(rec.top_ids, want.top_ids, "top ids");
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    assert_eq!(bits(&rec.top_logits), bits(&want.top_logits), "top logits");
    assert_eq!(bits(&rec.chosen), bits(&want.chosen), "chosen logits");
    let worst = rec.lse.iter().zip(&want.lse).map(|(a, b)| ((a - b) / b).abs()).fold(0f32, f32::max);
    assert!(worst < 2e-6, "log-sum-exp off by {worst} relative");
    assert_eq!(bits(&last), bits(&rows[toks.len() - 1]), "the last row's logits");
    eprintln!("readout of {} rows: device records == host f64 reduction (lse worst {worst:e} relative)", toks.len());

    // another slice size, a fresh backend: the same bits
    drop(b);
    let mut b2 = backend(&dir, 300).expect("the backend");
    let (rec2, _) = readout(&mut b2, &toks);
    assert_eq!(rec2, rec, "the readout depends on its slice size");
    eprintln!("readout of {} rows: 128- and 300-row slices give the same records bit for bit", toks.len());
}
