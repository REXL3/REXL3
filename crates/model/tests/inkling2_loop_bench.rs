//! Speed of the whole Inkling-2-Mini model on a CUDA host: serial decode at several context depths, the window step table (what the
//! engine's `STEP_MS` is read from), prefill, decode with the pack's DSpark sidecar, and a trace for `nsys profile
//! --capture-range=cudaProfilerApi`. All `#[ignore]`, env-gated (`REXL3_INKLING2_DIR` for the pack with its sidecar;
//! `REXL3_INKLING2_ORACLE_DIR` optional, for real token ids to feed), one model per process, `--test-threads=1`, under the GPU
//! lock. Numbers go to stderr; nothing here asserts a speed. Analyse the trace with `tools/nsys_decode_gaps.py` (kernel count and
//! busy time per step) and file the figures under S2/S3/S5/S6/S7 of the runtime's scorecard.
use gb_engine::{Backend, RowRequest};
use gb_model::families::inkling2_loop::alloc::{KvMode, Scratch, State};
use gb_model::families::inkling2_loop::backend::Inkling2Backend;
use gb_model::families::inkling2_loop::config::Inkling2Config;
use gb_model::families::inkling2_loop::device::DeviceWeights;
use gb_model::families::inkling2_loop::inventory;
use gb_model::families::inkling2_loop::model::Inkling2Model;
use gb_model::families::inkling2_loop::weights::Inkling2Weights;
use gb_model::families::inkling2_loop::SIDECAR;
use std::path::PathBuf;
use std::time::Instant;

const CHUNK: usize = 512;
const MAX_CONTEXT: usize = 32_768;

fn pack_dir() -> Option<PathBuf> {
    match std::env::var_os("REXL3_INKLING2_DIR") {
        Some(d) => Some(PathBuf::from(d)),
        None => {
            eprintln!("REXL3_INKLING2_DIR is not set: not run");
            None
        }
    }
}

/// The GPU tests of the family run one at a time: its small-pass kernels keep process-global device scratch.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// One bound backend (the weights loaded once): `Inkling2Config::from_dir`, the inventory, the device weights, the state and
/// the scratch, with the bound config's head width.
fn backend(dir: &std::path::Path, max_ctx: usize) -> Result<(Inkling2Config, Inkling2Backend), String> {
    let cfg = Inkling2Config::from_dir(dir).map_err(|e| e.to_string())?;
    let main = inventory::read_main(dir).map_err(|e| e.to_string())?;
    let sidecar = Some(inventory::read_shard(&dir.join(SIDECAR)).map_err(|e| e.to_string())?);
    let meta = Inkling2Weights::new(&cfg, dir, main, sidecar)?;
    let cfg = meta.config().clone();
    let dev = DeviceWeights::load(dir, &meta, true, false)?;
    let state = State::alloc(&cfg, 1, max_ctx, KvMode::Bf16, true).map_err(|e| e.to_string())?;
    let scratch = Scratch::alloc(&cfg, CHUNK).map_err(|e| e.to_string())?;
    let model = Inkling2Model::new(cfg.clone(), dev, state, scratch).map_err(|e| e.to_string())?;
    let b = Inkling2Backend::new(model, CHUNK).with_rounds(&cfg).map_err(|e| e.to_string())?;
    Ok((cfg, b))
}

/// `n` token ids: the oracle's real held-out ids when `REXL3_INKLING2_ORACLE_DIR` names them (decode runs on text that does not
/// repeat), else a deterministic non-repeating prompt below the vocabulary. The speed of a token does not depend on its identity
/// except through the MoE routing and the drafter's acceptance, which real text exercises as serving would.
fn tiled(n: usize, vocab: u32) -> Vec<u32> {
    if let Ok(d) = std::env::var("REXL3_INKLING2_ORACLE_DIR") {
        let raw = std::fs::read(PathBuf::from(d).join("holdout-tokens.i32")).expect("read holdout-tokens.i32");
        let ids: Vec<u32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32).collect();
        if !ids.is_empty() {
            return (0..n).map(|i| ids[i % ids.len()]).collect();
        }
    }
    (0..n).map(|i| 100 + ((i as u32).wrapping_mul(7919).wrapping_add(13) % (vocab - 100))).collect()
}

fn req(slot: usize, pos: usize, toks: &[u32]) -> RowRequest {
    RowRequest { slot, tokens: toks.to_vec(), first_position: pos as u64 }
}

/// Prefill `ids` into `slot` in the backend's slices: (seconds in all, milliseconds of the slowest slice).
fn timed_prefill(b: &mut Inkling2Backend, slot: usize, ids: &[u32]) -> (f64, f64) {
    let (mut done, mut worst) = (0usize, 0f64);
    let t0 = Instant::now();
    while done < ids.len() {
        let t = Instant::now();
        let step = b.prefill_slice(slot, ids, &[], done, 8);
        assert!(b.take_error().is_none(), "prefill failed at {done}");
        assert!(step.done > done, "the prefill made no progress at {done}");
        worst = worst.max(t.elapsed().as_secs_f64() * 1e3);
        done = step.done;
    }
    (t0.elapsed().as_secs_f64(), worst)
}

/// Mean milliseconds of `n` windows after two warm-up ones; `reqs(i)` the requests of the i-th, each committed in full (a commit
/// is applied inside the next forward, so its cost is in the mean).
fn time_windows(b: &mut Inkling2Backend, n: usize, reqs: &dyn Fn(usize) -> Vec<RowRequest>) -> f64 {
    let step = |b: &mut Inkling2Backend, i: usize| {
        let rs = reqs(i);
        b.step(&rs, 8);
        assert!(b.take_error().is_none(), "a window failed");
        for r in &rs {
            b.commit(r.slot, r.tokens.len());
        }
    };
    for i in 0..2 {
        step(b, i);
    }
    let t = Instant::now();
    for i in 2..2 + n {
        step(b, i);
    }
    t.elapsed().as_secs_f64() * 1e3 / n as f64
}

fn stats(times: &[f64]) -> (f64, f64, f64, f64) {
    let mut s = times.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = s.iter().sum::<f64>() / s.len() as f64;
    (mean, s[s.len() / 2], s[0], s[s.len() - 1])
}

/// Serial decode speed, the window step table and prefill speed at three context depths (dense attention, past the 1,024
/// sliding window, deep), then the step table by slots x rows at a short context.
#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack with the DSpark sidecar) and a CUDA device"]
fn bench_steps() {
    let _gpu = GPU.lock().unwrap();
    let Some(dir) = pack_dir() else { return };
    let vocab = Inkling2Config::from_dir(&dir).expect("config").unpadded_vocab as u32;
    let all = tiled(6400, vocab);
    let (cfg, mut b) = backend(&dir, MAX_CONTEXT).expect("backend");
    let depths = [128usize, 2300, 6144];
    for ctx in depths {
        let ids = &all[..ctx];
        let (secs, worst) = timed_prefill(&mut b, 0, ids);
        eprintln!(
            "ctx {ctx}: prefill {:.2} s = {:.0} tok/s ({} slices of {CHUNK}, slowest {:.0} ms)",
            secs,
            ctx as f64 / secs,
            ctx.div_ceil(CHUNK),
            worst
        );
        let mut tok = all[ctx];
        let mut times = Vec::new();
        for i in 0..28 {
            let t = Instant::now();
            let out = b.step(&[req(0, ctx + i, &[tok])], 8);
            assert!(b.take_error().is_none());
            b.commit(0, 1);
            tok = out[0][0].ids[0] as u32;
            if i >= 4 {
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let (mean, median, min, max) = stats(&times);
        eprintln!(
            "ctx {ctx}: decode R=1 {mean:.2} ms/step mean ({median:.2} median, {min:.2} min, {max:.2} max) = {:.2} tok/s",
            1e3 / mean
        );
        let mut line = String::new();
        let mut next = ctx + 28;
        for r in [1usize, 2, 4, 8, 12, 16, 32, 64] {
            let base = next;
            let ms = time_windows(&mut b, 5, &|i| {
                let at = (base + i * r) % 6000;
                vec![req(0, base + i * r, &all[at..at + r])]
            });
            next += 7 * r;
            line += &format!(" R{r}={ms:.1}");
        }
        eprintln!("ctx {ctx}: window ms by rows:{line}");
    }
    // deep context: prefill to just under the window this host's state holds, then decode inside it
    let deep = MAX_CONTEXT - 64;
    let ids = &tiled(MAX_CONTEXT, vocab)[..deep];
    let (secs, worst) = timed_prefill(&mut b, 0, ids);
    eprintln!("ctx {deep}: prefill {:.2} s = {:.0} tok/s (slowest slice {:.0} ms)", secs, deep as f64 / secs, worst);
    let mut tok = all[deep % all.len()];
    let mut times = Vec::new();
    for i in 0..16 {
        let t = Instant::now();
        let out = b.step(&[req(0, deep + i, &[tok])], 8);
        assert!(b.take_error().is_none());
        b.commit(0, 1);
        tok = out[0][0].ids[0] as u32;
        if i >= 4 {
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    let (mean, median, min, max) = stats(&times);
    eprintln!(
        "ctx {deep}: decode R=1 {mean:.2} ms/step mean ({median:.2} median, {min:.2} min, {max:.2} max) = {:.2} tok/s",
        1e3 / mean
    );
    let _ = cfg;
}

/// Decode with the pack's DSpark sidecar through the engine (what serving runs): greedy, on real text, the round count and the
/// drafter's acceptance with the wall time, at a short and a deep context. This is the S6 figure; `bench_steps` is S5/S7.
#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack with the DSpark sidecar) and a CUDA device"]
fn bench_speculative() {
    use gb_engine::{Drafter, Engine, EngineConfig, NoDrafts, Request};
    use gb_sampling::Sampling;
    use gb_sched::{Admission, CostModel, ModelMemory};
    use gb_spec::DraftPick;
    let _gpu = GPU.lock().unwrap();
    let Some(dir) = pack_dir() else { return };
    let vocab = Inkling2Config::from_dir(&dir).expect("config").unpadded_vocab as u32;
    let all = tiled(8400, vocab);
    let (cfg, b) = backend(&dir, 8192).expect("backend");
    let mut b = b;
    b.draft_pick = DraftPick::Keyed;
    let mm = ModelMemory { weights_bytes: 0, kv_bytes_per_token: 32768, state_bytes_per_slot: 256 << 20, activation_reserve: 0 };
    let admission = Admission::new(96 << 30, 0, mm, 1).unwrap().with_max_context(8192);
    // a flat cost: the budget keeps every draft, so every position of the head is verified
    let cost = CostModel::from_table(vec![(1, 1.0), (64, 1.0)]);
    let make: Box<dyn Fn() -> Box<dyn Drafter>> = Box::new(|| Box::new(NoDrafts));
    let mut e = Engine::new(b, admission, EngineConfig { max_rows: 64, max_drafts: 7, cost, drafting: true }, make);
    let one = |e: &mut Engine<Inkling2Backend>, r: Request| -> gb_engine::Output {
        let id = e.submit(r).unwrap();
        e.run().unwrap();
        assert!(e.take_failed().is_empty(), "no request may fail");
        let mut outs = e.take_outputs();
        outs.retain(|o| o.id == id);
        outs.remove(0)
    };
    for (prompt_len, max_new) in [(256usize, 160usize), (2300, 160), (6144, 128)] {
        let request = |max_new: usize, draft: bool| Request {
            prompt: all[..prompt_len].to_vec(),
            sampling: Sampling { seed: 7, temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 },
            max_new,
            stop: vec![],
            draft,
            images: vec![],
            cache: false,
        };
        // the prompt's prefill is timed once (one new token) and taken out of both decode walls
        let t = Instant::now();
        one(&mut e, request(1, false));
        let prefill_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let got = one(&mut e, request(max_new, true));
        let decode_s = t.elapsed().as_secs_f64() - prefill_s;
        let rounds = got.rounds.max(1) as f64;
        let new_tokens = got.tokens.len().saturating_sub(1).max(1) as f64;
        eprintln!(
            "prompt {prompt_len} (prefill {prefill_s:.2} s) + {} new: DSpark {:.2} tok/s over the decode ({:.2} ms a round, {} rounds, {} drafted, {} accepted = {:.2} a round){}",
            got.tokens.len(),
            new_tokens / decode_s,
            decode_s * 1e3 / rounds,
            got.rounds,
            got.drafted,
            got.accepted,
            got.accepted as f64 / rounds,
            if got.tokens.len() < max_new { " (stopped early)" } else { "" }
        );
        let t = Instant::now();
        let ser = one(&mut e, request(max_new, false));
        let ser_decode_s = t.elapsed().as_secs_f64() - prefill_s;
        eprintln!(
            "prompt {prompt_len} + {} new: serial {:.2} tok/s over the decode ({:.2} ms a step, {} rounds, {} drafted)",
            ser.tokens.len(),
            new_tokens / ser_decode_s,
            ser_decode_s * 1e3 / ser.rounds.max(1) as f64,
            ser.rounds,
            ser.drafted
        );
        assert_eq!(ser.tokens.len(), got.tokens.len(), "the drafter changed the stop");
    }
    // with REXL3_INKLING2_ROUTE_CENSUS=1 the fast MoE path counted the distinct experts of every visit: the verify windows above
    if let Some(line) = gb_model::families::inkling2_loop::model::route_census_line() {
        eprintln!("{line}");
    }
}

/// For `nsys profile --capture-range=cudaProfilerApi`: 40 single-row decode steps at context ~256 and 20 windows of 8, inside
/// two profiler ranges (the prefill, the warm-up and the weight load are outside them). Analyse with `tools/nsys_decode_gaps.py`.
#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack with the DSpark sidecar) and a CUDA device"]
fn bench_decode_trace() {
    let _gpu = GPU.lock().unwrap();
    let Some(dir) = pack_dir() else { return };
    let vocab = Inkling2Config::from_dir(&dir).expect("config").unpadded_vocab as u32;
    let all = tiled(1024, vocab);
    let (_, mut b) = backend(&dir, 8192).expect("backend");
    timed_prefill(&mut b, 0, &all[..256]);
    let mut pos = 256;
    for rows in [1usize, 8] {
        for _ in 0..6 {
            b.step(&[req(0, pos, &all[pos..pos + rows])], 8);
            assert!(b.take_error().is_none());
            b.commit(0, rows);
            pos += rows;
        }
        let steps = if rows == 1 { 40 } else { 20 };
        // nsys needs a moment after a range ends to arm the next one
        std::thread::sleep(std::time::Duration::from_secs(5));
        gb_cuda::rt::profiler_start();
        let t = Instant::now();
        for _ in 0..steps {
            b.step(&[req(0, pos, &all[pos..pos + rows])], 8);
            assert!(b.take_error().is_none());
            b.commit(0, rows);
            pos += rows;
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
        gb_cuda::rt::profiler_stop();
        eprintln!("traced {steps} windows of {rows} row(s): {ms:.2} ms each (under the profiler)");
    }
}

/// For `nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node`: four DSpark rounds at a 2,300-token context
/// inside one profiler range (the prompt prefill is outside it), so the drafter's kernels are named next to the verify step's.
#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack with the DSpark sidecar) and a CUDA device"]
fn bench_spec_trace() {
    use gb_engine::{Drafter, Engine, EngineConfig, NoDrafts, Request};
    use gb_sampling::Sampling;
    use gb_sched::{Admission, CostModel, ModelMemory};
    use gb_spec::DraftPick;
    let _gpu = GPU.lock().unwrap();
    let Some(dir) = pack_dir() else { return };
    let vocab = Inkling2Config::from_dir(&dir).expect("config").unpadded_vocab as u32;
    let all = tiled(8192, vocab);
    let prompt = 2300usize;
    let (_, b) = backend(&dir, 8192).expect("backend");
    let mut b = b;
    b.draft_pick = DraftPick::Keyed;
    let mm = ModelMemory { weights_bytes: 0, kv_bytes_per_token: 32768, state_bytes_per_slot: 256 << 20, activation_reserve: 0 };
    let admission = Admission::new(96 << 30, 0, mm, 1).unwrap().with_max_context(8192);
    let cost = CostModel::from_table(vec![(1, 1.0), (64, 1.0)]);
    let make: Box<dyn Fn() -> Box<dyn Drafter>> = Box::new(|| Box::new(NoDrafts));
    let mut e = Engine::new(b, admission, EngineConfig { max_rows: 64, max_drafts: 7, cost, drafting: true }, make);
    let one = |e: &mut Engine<Inkling2Backend>, prompt_len: usize, max_new: usize| -> gb_engine::Output {
        let id = e
            .submit(Request {
                prompt: all[..prompt_len].to_vec(),
                sampling: Sampling { seed: 7, temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 },
                max_new,
                stop: vec![],
                draft: true,
                images: vec![],
                cache: false,
            })
            .unwrap();
        e.run().unwrap();
        assert!(e.take_failed().is_empty(), "no request may fail");
        let mut outs = e.take_outputs();
        outs.retain(|o| o.id == id);
        outs.remove(0)
    };
    one(&mut e, prompt, 32); // warm-up rounds outside the range
    std::thread::sleep(std::time::Duration::from_secs(2));
    gb_cuda::rt::profiler_start();
    let got = one(&mut e, prompt, 32);
    gb_cuda::rt::profiler_stop();
    eprintln!(
        "traced {} DSpark rounds ({} new tokens, {} drafted, {} accepted)",
        got.rounds,
        got.tokens.len(),
        got.drafted,
        got.accepted
    );
}
