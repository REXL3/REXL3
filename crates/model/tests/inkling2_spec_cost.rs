//! Inkling-2-Mini spec round cost by context depth: what one DSpark draft of `k` picks costs, what a verify step of `r` rows costs and
//! what its commit (keep 1, the rest rewound) costs, at each depth of one growing context, on the real pack. This is the table the
//! engine's spec budget is priced from (`engine::DRAFT_MS_*`, `engine::VERIFY_MS_*`); rerun it when a kernel on the round path changes.
//!
//! GPU (`#[ignore]`): `REXL3_INKLING2_DIR` (a pack with the DSpark sidecar), optional `REXL3_SPEC_COST_DEPTHS` (comma list, ascending;
//! default `36,2400,8000,32000,128000,261000`), `REXL3_SPEC_COST_REPS` (default 9; the median is printed),
//! `REXL3_SPEC_COST_WINDOW` (default 262,144: one slot of the window; a 24 GiB card holds the pack beside about 65,536 tokens and
//! takes its depths up to that, `REXL3_SPEC_COST_DEPTHS=36,2400,8000,32000,61000`) and `REXL3_SPEC_COST_ROWS` (default `MAX_ROWS`;
//! the round never runs more than a verify window of rows, so a card that cannot hold the 4,096-row scratch runs `16`).
//! Prints one `cost depth=.. kind=draft|verify|commit n=.. ms=..` line per cell (median of the reps, plus min and max).
//!
//! The context is synthetic (a fixed token cycle): costs, not acceptance (acceptance is read from served runs, `/metrics`).

#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack with the DSpark sidecar) and a CUDA device"]
fn spec_round_cost_by_depth() {
    use gb_engine::{Backend, RowRequest};
    use gb_model::families::inkling2_loop::alloc::{KvMode, Scratch, State, MAX_ROWS};
    use gb_model::families::inkling2_loop::backend::Inkling2Backend;
    use gb_model::families::inkling2_loop::config::Inkling2Config;
    use gb_model::families::inkling2_loop::device::DeviceWeights;
    use gb_model::families::inkling2_loop::inventory;
    use gb_model::families::inkling2_loop::model::Inkling2Model;
    use gb_model::families::inkling2_loop::weights::Inkling2Weights;
    use gb_model::families::inkling2_loop::SIDECAR;
    use gb_sampling::Sampling;
    use std::path::PathBuf;
    use std::time::Instant;

    let Some(dir) = std::env::var_os("REXL3_INKLING2_DIR").map(PathBuf::from) else {
        eprintln!("not run: REXL3_INKLING2_DIR is unset");
        return;
    };
    let depths: Vec<usize> = std::env::var("REXL3_SPEC_COST_DEPTHS")
        .unwrap_or_else(|_| "36,2400,8000,32000,128000,261000".into())
        .split(',')
        .map(|s| s.trim().parse().expect("a depth"))
        .collect();
    assert!(depths.windows(2).all(|w| w[0] < w[1]), "depths ascend");
    let reps: usize = std::env::var("REXL3_SPEC_COST_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(9).max(1);
    let window: usize = std::env::var("REXL3_SPEC_COST_WINDOW").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(262_144);
    assert!(
        depths.last().map_or(true, |&d| d + 64 <= window),
        "the deepest depth {} does not fit a window of {window} tokens (raise REXL3_SPEC_COST_WINDOW or lower the depths)",
        depths.last().unwrap()
    );

    let cfg = Inkling2Config::from_dir(&dir).expect("config");
    let main = inventory::read_main(&dir).expect("main");
    let sidecar = Some(inventory::read_shard(&dir.join(SIDECAR)).expect("the DSpark sidecar"));
    let meta = Inkling2Weights::new(&cfg, &dir, main, sidecar).expect("weights");
    let dev = DeviceWeights::load(&dir, &meta, true, false).expect("load");
    let state = State::alloc(&cfg, 1, window, KvMode::Bf16, true).expect("state");
    let rows: usize = std::env::var("REXL3_SPEC_COST_ROWS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(MAX_ROWS).max(16);
    let scratch = Scratch::alloc(&cfg, rows).expect("scratch");
    let model = Inkling2Model::new(cfg.clone(), dev, state, scratch).expect("model");
    let mut b = Inkling2Backend::new(model, rows).with_rounds(&cfg).expect("rounds");
    let vocab = cfg.unpadded_vocab as u32;
    let tok = |i: usize| 1000 + ((i as u32 % 997) * 131) % (vocab - 1000);
    let greedy = Sampling { seed: 1, temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0 };
    let cand = 1usize;
    let slot = 0usize;
    let med = |mut v: Vec<f64>| -> (f64, f64, f64) {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (v[v.len() / 2], v[0], v[v.len() - 1])
    };

    let mut tokens: Vec<u32> = Vec::new(); // committed tokens of the slot (its KV holds exactly these)
    for &d in &depths {
        // grow the context to d with prompt slices from where it stands
        let start = tokens.len();
        assert!(d > start, "depth {d} below the context ({start}) the earlier cells left");
        tokens.extend((start..d).map(tok));
        let t0 = Instant::now();
        let mut done = start;
        while done < d {
            done = b.prefill_slice(slot, &tokens, &[], done, cand).done;
        }
        assert!(b.take_error().is_none(), "prefill to {d}");
        eprintln!("prefill depth={d} from={start} s={:.2}", t0.elapsed().as_secs_f64());
        let mut last = tok(tokens.len());

        // the draft: k picks after `last` (sits at position len); propose syncs once at its end
        for k in 1..=7usize {
            let mut ms = Vec::new();
            for rep in 0..reps + 1 {
                let mut toks = tokens.clone();
                toks.push(last);
                let t = Instant::now();
                let got = b.propose(slot, &toks, &greedy, k).expect("drafts");
                let e = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(got.len(), k);
                if rep > 0 {
                    ms.push(e);
                }
            }
            let (m, lo, hi) = med(ms);
            eprintln!("cost depth={d} kind=draft n={k} ms={m:.3} min={lo:.3} max={hi:.3}");
        }
        // the verify step of r rows at position len, then its commit of one row (the rest rewound); each rep commits one token
        for r in 1..=8usize {
            let (mut vms, mut cms) = (Vec::new(), Vec::new());
            for rep in 0..reps + 1 {
                let pos = tokens.len();
                let row: Vec<u32> = (0..r).map(|j| if j == 0 { last } else { tok(pos + j + 7) }).collect();
                let req = RowRequest { slot, tokens: row, first_position: pos as u64 };
                let t = Instant::now();
                let out = b.step_verified(std::slice::from_ref(&req), cand, &[true]);
                let v = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(out[0].len(), r);
                let t = Instant::now();
                b.commit(slot, 1);
                b.model.quiesce().expect("sync"); // the rewind runs on the stream: its time belongs to the commit, not the next verify
                let c = t.elapsed().as_secs_f64() * 1e3;
                assert!(b.take_error().is_none(), "verify r={r} at {pos}");
                tokens.push(last);
                last = out[0][0].ids[0];
                if rep > 0 {
                    vms.push(v);
                    cms.push(c);
                }
            }
            let (m, lo, hi) = med(vms);
            eprintln!("cost depth={d} kind=verify n={r} ms={m:.3} min={lo:.3} max={hi:.3}");
            let (m, lo, hi) = med(cms);
            eprintln!("cost depth={d} kind=commit n={r} ms={m:.3} min={lo:.3} max={hi:.3}");
        }
    }
}
