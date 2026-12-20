//! MiniCPM5-MoE window-graph replay and logits readout on the synthetic full-geometry pack.
//!
//! The pack is deterministic noise, so this file makes no model-quality claim. It proves the two serving contracts that
//! do not depend on the weights' meaning: replaying a captured decode window is bit-for-bit the eager window, a deep
//! DSpark block replays bit-for-bit through the tensor-core deep-attention path, every full logits row the engine may
//! read is the row the device's top-k was cut from, and the compact `prompt_logprobs` records are the host reduction of
//! those rows.
//!
//! ```text
//! REXL3_MINICPM5_SYNTH_PACK=<pack> \
//!   cargo test --release -p gb-model --test minicpm5_moe_graphs_and_readout -- --nocapture --test-threads=1
//! ```

mod full_row_support;
mod readout_support;

use full_row_support::{drive, report};
use gb_engine::score::RowRecords;
use gb_engine::{Backend, FullRows, GraphTelemetry, RowRequest};
use gb_model::families::minicpm5_moe::backend::MiniCpm5Backend;
use gb_model::families::minicpm5_moe::boot::boot;
use gb_model::families::minicpm5_moe::dspark::graph_attn_window;
use gb_model::families::minicpm5_moe::engine::engine_from;
use gb_model::families::minicpm5_moe::model::MiniCpm5MoeModel;
use gb_model::families::minicpm5_moe::spec::SpecAsk;
use gb_model::forward::{Candidates, HeadMode};
use gb_model::rows::RowBatch;
use gb_model::serve::{PrefixCacheOption, ServeOptions};
use gb_sampling::Sampling;
use readout_support::{bits, check_against_row, check_rows, compare};
use std::path::{Path, PathBuf};

fn pack_dir() -> Option<PathBuf> {
    let dir = std::env::var("REXL3_MINICPM5_SYNTH_PACK")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/wikiwayne/.hermes/cache/scratch/minicpm5/synth-pack-1bit"));
    (dir.join("config.json").exists() && dir.join("model.safetensors").exists()).then_some(dir)
}

fn draft_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("REXL3_DSPARK5_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/wikiwayne/models/minicpm5-15b-a2.5b-dspark"));
    (dir.join("config.json").exists() && dir.join("model.safetensors").exists()).then_some(dir)
}

fn serve_options(dir: &Path, draft: Option<&Path>, slots: usize, max_ctx: usize) -> ServeOptions {
    let mut o = ServeOptions::new(dir.to_path_buf());
    o.slots = slots;
    o.slots_auto = false;
    o.allow_unvalidated_pack = true;
    o.max_model_len = max_ctx;
    o.kv_tokens = Some(slots * max_ctx);
    o.prefill_chunk = 512;
    o.floor_bytes = 0;
    o.prefix_cache = PrefixCacheOption::Off;
    o.vision = None;
    o.drafting = draft.is_some();
    o.draft_dir = draft.map(Path::to_path_buf);
    o
}

fn prompt(n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i as u64 * 2_654_435_761 + 17) % (vocab as u64 - 32) + 16) as u32).collect()
}

fn chain(slot: usize, first: usize, tokens: &[u32]) -> RowBatch {
    RowBatch::from_requests(&[RowRequest { slot, first_position: first as u64, tokens: tokens.to_vec() }])
}

/// Ten same-shaped decode windows at growing positions inside one power-of-two attention bucket.
fn window_trace(m: &mut MiniCpm5MoeModel, vocab: usize) -> Vec<Candidates> {
    const WIDTH: usize = 4;
    const ROUNDS: usize = 10;
    // 240 prompt rows plus ten 4-row rounds cross the first 256-token page: the replays exercise the dirty-table
    // upload outside the graph, not only a table that never changes.
    let p = prompt(240, vocab);
    m.release(0);
    m.prefill_chunk(0, 0, &p, p.len(), HeadMode::Candidates(8)).unwrap();
    let rows = prompt(WIDTH, vocab).into_iter().map(|t| t / 3 + 11).collect::<Vec<_>>();
    let mut out = Vec::new();
    for round in 0..ROUNDS {
        let pos = p.len() + round * WIDTH;
        let c = m.window_candidates(&chain(0, pos, &rows), 8).unwrap();
        assert_eq!((c.rows, c.count), (WIDTH, 8));
        m.commit(0, pos, WIDTH).unwrap();
        m.flush().unwrap();
        out.push(c);
    }
    m.release(0);
    out
}

fn trace_bits(trace: &[Candidates]) -> Vec<(usize, usize, Vec<i32>, Vec<u32>)> {
    trace.iter().map(|c| (c.rows, c.count, c.ids.clone(), c.vals.iter().map(|v| v.to_bits()).collect())).collect()
}

/// The compact readout of `toks` in slot 0 through the backend's score path.
fn readout(b: &mut MiniCpm5Backend, toks: &[u32]) -> (RowRecords, Vec<f32>) {
    b.score_begin(0, true);
    let mut done = 0;
    let mut last = None;
    while done < toks.len() {
        let step = b.score_slice(0, toks, done, &[]).unwrap_or_else(|e| panic!("readout at {done}: {e:?}"));
        assert!(step.done > done, "the readout made no progress at {done}");
        done = step.done;
        if step.row.is_some() {
            last = step.row;
        }
    }
    let rec = b.take_score_records(0).expect("the readout's records");
    b.release(0);
    (rec, last.expect("the last row's logits"))
}

#[test]
fn dspark_attention_graph_windows_are_power_of_two_buckets() {
    let cap = 524_288 + 7;
    assert_eq!(graph_attn_window(1, cap), 512);
    assert_eq!(graph_attn_window(512, cap), 512);
    assert_eq!(graph_attn_window(513, cap), 1024);
    assert_eq!(graph_attn_window(4097, cap), 8192);
    assert_eq!(graph_attn_window(524_288, cap), 524_288);
    // The seven positions past the whole power-of-two window cannot round up: the workspace ends at max_context + BLOCK.
    // They take their exact small window instead of reading past the allocation (the same shape rule as the target's grid).
    assert_eq!(graph_attn_window(524_295, cap), 524_295);
    for x in [1usize, 17, 512, 513, 4096, 4097, 8191, 8192, 8193, 100_000, 524_288] {
        let w = graph_attn_window(x, cap);
        assert!(w >= x && w <= cap && w % 512 == 0 && (w / 512).is_power_of_two(), "x {x}: window {w}");
    }
}

/// One eager boot and one graphing boot, then the readout and full-row contracts on the graphing backend. Keeping this
/// monolithic avoids loading the 13,157-linear pack once per assertion; `--test-threads=1` keeps the graph-disable env
/// var process-local in time.
#[test]
fn window_graphs_replay_exactly_and_the_readout_is_the_full_rows() {
    let Some(dir) = pack_dir() else {
        eprintln!("not run: no synthetic pack (write one with minicpm5_moe_boot::write_a_synthetic_pack --ignored)");
        return;
    };
    if !gb_cuda::device_available() {
        eprintln!("not run: no CUDA device");
        return;
    }

    // The eager reference: same pack, same prompts, same positions, with the capture decision disabled throughout.
    std::env::set_var("REXL3_NO_GRAPHS", "1");
    let eager_boot = boot(&serve_options(&dir, None, 4, 8192)).unwrap_or_else(|e| panic!("eager boot: {e}"));
    let vocab = eager_boot.model.cfg.vocab;
    let mut eager_model = eager_boot.model;
    let eager = window_trace(&mut eager_model, vocab);
    assert_eq!(eager_model.graph_count(), 0, "REXL3_NO_GRAPHS=1 did not bypass target capture");
    drop(eager_model);
    std::env::remove_var("REXL3_NO_GRAPHS");

    // The graphed serving shape: target window graphs on, and the DSpark draft attached when its checkpoint is here.
    let draft = draft_dir();
    let o = serve_options(&dir, draft.as_deref(), 4, 8192);
    let loaded = boot(&o).unwrap_or_else(|e| panic!("graph boot: {e}"));
    let mut eng = engine_from(loaded, &o).unwrap_or_else(|e| panic!("engine: {e}"));
    let be = &mut eng.backend;
    let graphed = window_trace(&mut be.m, vocab);
    assert_eq!(trace_bits(&graphed), trace_bits(&eager), "graph replay is not the eager window bit for bit");
    let target = be.m.graph_counters();
    assert_eq!(target.captures, 1, "ten same-shaped windows inside one attention bucket: captures {target:?}");
    assert_eq!(target.replays, 9, "ten same-shaped windows inside one attention bucket: replays {target:?}");
    assert_eq!(target.eager_windows, 0, "a window ran eagerly after its capture: {target:?}");
    eprintln!("ran: 10 graphed target windows == eager bits; target graph counters {target:?}");

    // `prompt_logprobs`: the compact device reduction is repeatable and invariant to the serving chunk.
    assert!(be.score_rows_supported());
    let sp = prompt(260, vocab);
    be.chunk = 512;
    let (whole, last_row) = readout(be, &sp);
    check_rows(&whole, &sp, vocab);
    assert_eq!(whole.rows(), sp.len());
    let (repeat, _) = readout(be, &sp);
    assert_eq!(bits(&repeat), bits(&whole), "a repeated readout differs");
    for grid in [97usize, 41] {
        be.chunk = grid;
        let (cut, _) = readout(be, &sp);
        let (max, first) = compare(&whole, &cut);
        assert_eq!(bits(&cut), bits(&whole), "{grid}-row readout slices differ by up to {max:e} from row {first:?}");
    }
    be.chunk = 512;
    eprintln!("ran: prompt_logprobs of 260 rows, repeatable and chunk-invariant bit for bit");

    // Sampled rows against a full-vocabulary row recomputed through the one-row head on the same prompt arithmetic path.
    let (mut worst, mut worst_lse) = (0f64, 0f64);
    for i in [0usize, 1, sp.len() / 3, sp.len() / 2, sp.len() - 2, sp.len() - 1] {
        let m = &mut be.m;
        m.release(0);
        m.prefill_chunk(0, 0, &sp[..=i], sp.len(), HeadMode::None).unwrap();
        let mut raw = vec![0u16; vocab];
        m.last_rows_logits(i, 1, &mut raw).unwrap();
        m.release(0);
        let row: Vec<f32> = raw.into_iter().map(gb_cuda::num::bf16_to_f32).collect();
        let (d, dl) = check_against_row(&whole, i, &row, sp.get(i + 1).copied());
        (worst, worst_lse) = (worst.max(d), worst_lse.max(dl));
    }
    assert!(worst <= 4e-6 && worst_lse <= 4e-6, "host f64 reduction differs: {worst:e} / {worst_lse:e}");
    let want_last: Vec<f32> = {
        let m = &mut be.m;
        m.release(0);
        m.prefill_chunk(0, 0, &sp, sp.len(), HeadMode::None).unwrap();
        let mut raw = vec![0u16; vocab];
        m.last_rows_logits(sp.len() - 1, 1, &mut raw).unwrap();
        m.release(0);
        raw.into_iter().map(gb_cuda::num::bf16_to_f32).collect()
    };
    assert_eq!(
        want_last.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        last_row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "the score path's last row is not the one-row head's row"
    );
    eprintln!("ran: six prompt rows match full-row host reductions (worst {worst:e}, lse {worst_lse:e})");

    if draft.is_some() {
        // Above 4,096 positions the draft block attends through the tensor-core deep path. Two identical rounds at
        // positions inside one power-of-two bucket are capture then replay; the proposals are bit-for-bit identical.
        let deep_len = 4_200usize;
        let deep = prompt(deep_len, vocab);
        let m = &mut be.m;
        m.release(0);
        let mut at = 0usize;
        while at < deep_len {
            let end = (at + 512).min(deep_len);
            m.prefill_chunk(0, at, &deep[at..end], deep_len, HeadMode::None).unwrap();
            at = end;
        }
        let mut seq = deep.clone();
        seq.push(123);
        let sampling = Sampling::default();
        let ask = SpecAsk { slot: 0, tokens: &seq, sampling: &sampling, max: 7 };
        let first = m.propose_round(std::slice::from_ref(&ask)).unwrap().remove(0).expect("deep draft round");
        let second = m.propose_round(&[ask]).unwrap().remove(0).expect("deep draft replay");
        assert_eq!(first, second, "deep DSpark graph replay differs");
        let dc = m.spec().unwrap().draft_graph_counters();
        assert_eq!((dc.captures, dc.replays), (1, 1), "deep DSpark graph counters {dc:?}");
        m.release(0);
        eprintln!("ran: a 4,200-context DSpark block replays exactly through deep attention; draft counters {dc:?}");
    }

    // Full rows: four prompts, plain decode rounds and verify windows; every watched row is checked against the device's
    // own candidates, and the unwatched slot's rows are refused. With the draft present the verify rows are its proposals.
    assert!(matches!(be.full_rows(), FullRows::Readable));
    let d = drive(be, &[100, 150, 77, 260], 64, 130_000, false, |b| b.full_row_copies());
    report("minicpm5-moe", &d, vocab, 64, &format!("draft {}", draft.is_some()));
    assert!(d.checked > 0 && d.nan_rows.is_empty(), "no full row was checked or a device row was NaN");

    match be.graph_counters() {
        GraphTelemetry::Counted(c) => {
            assert!(c.replays >= 9 && c.captures >= 1, "target counters missing from telemetry: {c:?}");
            if draft.is_some() {
                assert!(c.draft_captures >= 1 && c.draft_replays >= 1, "draft counters missing from telemetry: {c:?}");
            }
            eprintln!("ran: graph telemetry {c:?}");
        }
        other => panic!("graph telemetry is not counted: {other:?}"),
    }
}
