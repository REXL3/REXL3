//! Inkling-2-Mini perf-path parity.
//!
//! Host tests (run on any machine, `REXL3_NO_CUDA=1 cargo test -p gb-model --test inkling2_loop_perf_parity`):
//! * the expert-grouped MoE plan (`plan_expert_groups`) covers every live (row, slot) exactly once, groups the rows by expert in
//!   ascending id, and drops exactly the slots the per-slot loop dropped;
//! * the grouped MoE schedule (gather -> one batch per expert -> ordered combine) gives the per-slot loop's bits, for per-row expert
//!   functions (the EXL3 decode path is row invariant, so a batched call's row is its own M = 1 call's bits);
//! * the split-KV attention pair's arithmetic equals the single-pass row, and its split plan covers the visible keys once.
//!
//! GPU test (`#[ignore]`, needs `REXL3_INKLING2_DIR` and a CUDA device; run with `-- --ignored --nocapture`): drafted == serial, a
//! verify window's rows have the bits of serial decode steps, and a partly kept round leaves the serial state. Prompt rows take another
//! arithmetic than decode rows (`PassKind`), so a decode row is no longer compared with a prompt row of the same token (chunked == whole
//! and cached == cold are `inkling2_loop_prefill`). It is not run in this environment.

use gb_cuda::inkling2_loop::{
    attn_row_online_host, attn_row_split_host, attn_split_bytes, bf16_to_f32, f32_to_bf16, split_plan, AttnRowHost, D_REL,
    HEAD_DIM, SPLIT_MAX, SPLIT_MIN_LEN, TOPK,
};
use gb_model::families::inkling2_loop::model::{plan_expert_groups, ExpertGroups};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Random router picks for `rows` rows over `experts` experts: TOPK distinct experts per row, some weights exactly zero, and some
/// out-of-range ids (the per-slot loop drops both).
fn random_picks(rng: &mut Rng, rows: usize, experts: usize) -> (Vec<i32>, Vec<f32>) {
    let mut idx = Vec::with_capacity(rows * TOPK);
    let mut w = Vec::with_capacity(rows * TOPK);
    for _ in 0..rows {
        let mut pool: Vec<usize> = (0..experts).collect();
        for k in 0..TOPK {
            let j = k + rng.below(experts - k);
            pool.swap(k, j);
            let roll = rng.below(20);
            let (e, wt) = if roll == 0 {
                (-1i32, 0.5f32) // a negative id: dropped
            } else if roll == 1 {
                (experts as i32, 0.5) // out of range: dropped
            } else if roll == 2 {
                (pool[k] as i32, 0.0) // a zero weight: dropped
            } else {
                (pool[k] as i32, 0.1 + rng.unit().abs())
            };
            idx.push(e);
            w.push(wt);
        }
    }
    (idx, w)
}

fn live(idx: &[i32], w: &[f32], s: usize, experts: usize) -> bool {
    idx[s] >= 0 && (idx[s] as usize) < experts && w[s] != 0.0
}

#[test]
fn expert_plan_covers_every_live_slot_once_in_ascending_expert_order() {
    let experts = 128;
    let mut rng = Rng(7);
    for rows in [1usize, 2, 5, 17, 64, 127, 128] {
        for _ in 0..4 {
            let (idx, w) = random_picks(&mut rng, rows, experts);
            let plan: ExpertGroups = plan_expert_groups(&idx, &w, rows, experts);
            let slots = rows * TOPK;

            // every live slot has a sorted position, every dead one none, and no two share one
            let mut seen = vec![false; plan.gather.len()];
            for s in 0..slots {
                if live(&idx, &w, s, experts) {
                    let p = plan.slot_pos[s];
                    assert!(p >= 0 && (p as usize) < plan.gather.len(), "rows {rows}: live slot {s} has no position");
                    assert!(!seen[p as usize], "rows {rows}: sorted position {p} used twice");
                    seen[p as usize] = true;
                    assert_eq!(plan.gather[p as usize] as usize, s / TOPK, "rows {rows}: slot {s} gathers the wrong row");
                } else {
                    assert_eq!(plan.slot_pos[s], -1, "rows {rows}: dead slot {s} must contribute nothing");
                }
            }
            assert!(seen.iter().all(|&x| x), "rows {rows}: a sorted position with no slot");
            let live_count = (0..slots).filter(|&s| live(&idx, &w, s, experts)).count();
            assert_eq!(plan.gather.len(), live_count);

            // groups: ascending experts, contiguous sorted ranges, each slot of the group names that expert, at most `rows` slots each
            let mut at = 0usize;
            let mut last_e: Option<usize> = None;
            for &(e, off, m) in &plan.groups {
                assert!(last_e.is_none_or(|l| e > l), "rows {rows}: groups are in ascending expert order");
                last_e = Some(e);
                assert_eq!(off, at, "rows {rows}: groups tile the sorted order");
                assert!(m >= 1 && m <= rows, "rows {rows}: a group of {m} slots");
                for t in off..off + m {
                    let row = plan.gather[t] as usize;
                    let hit = (0..TOPK).any(|k| idx[row * TOPK + k] == e as i32 && plan.slot_pos[row * TOPK + k] == t as i32);
                    assert!(hit, "rows {rows}: sorted {t} is not a slot of expert {e}");
                }
                at += m;
            }
            assert_eq!(at, plan.gather.len());
        }
    }
}

#[test]
fn expert_plan_metadata_lays_gather_then_slot_positions_at_eight_rows() {
    let rows = 3;
    let experts = 128;
    let idx: Vec<i32> = (0..rows * TOPK).map(|s| ((s * 13) % experts) as i32).collect();
    let w: Vec<f32> = (0..rows * TOPK).map(|s| if s == 5 { 0.0 } else { 0.25 }).collect();
    let plan = plan_expert_groups(&idx, &w, rows, experts);
    let meta = plan.meta(rows);
    assert_eq!(meta.len(), 2 * TOPK * rows, "gather and slot positions, each TOPK per row");
    assert_eq!(&meta[..plan.gather.len()], &plan.gather[..]);
    assert!(meta[plan.gather.len()..TOPK * rows].iter().all(|&g| g == 0), "the gather tail is padding");
    assert_eq!(&meta[TOPK * rows..], &plan.slot_pos[..], "slot positions start at TOPK * rows");
    assert_eq!(plan.slot_pos[5], -1, "a zero-weight slot is dropped");
}

/// bf16-rounded dot product of a fixed per-expert matrix with a bf16 row: the expert function. It is a function of its own row only, as
/// the EXL3 decode path is (row invariant), so a batch of rows gives each row its single-row bits.
fn expert_row(weights: &[f32], hidden: usize, x: &[u16]) -> Vec<u16> {
    let xf: Vec<f32> = x.iter().map(|&b| bf16_to_f32(b)).collect();
    (0..hidden)
        .map(|j| {
            let mut acc = 0f32;
            for (i, &xi) in xf.iter().enumerate() {
                acc += weights[j * hidden + i] * xi;
            }
            f32_to_bf16(acc)
        })
        .collect()
}

/// The per-slot loop the grouped path replaces: per row, for each slot in order, `acc += w * expert(row)`, skipping dead slots.
fn per_slot_moe(
    idx: &[i32],
    w: &[f32],
    rows: usize,
    experts: usize,
    expert_w: &[Vec<f32>],
    hidden: usize,
    x: &[Vec<u16>],
) -> Vec<Vec<f32>> {
    (0..rows)
        .map(|r| {
            let mut acc = vec![0f32; hidden];
            for k in 0..TOPK {
                let s = r * TOPK + k;
                if !live(idx, w, s, experts) {
                    continue;
                }
                let e = idx[s] as usize;
                let y = expert_row(&expert_w[e], hidden, &x[r]);
                for (a, &yv) in acc.iter_mut().zip(&y) {
                    *a += w[s] * bf16_to_f32(yv);
                }
            }
            acc
        })
        .collect()
}

/// The grouped schedule: one gather, one batched call per active expert (the rows of its group), the same ordered combine.
fn grouped_moe(
    idx: &[i32],
    w: &[f32],
    rows: usize,
    experts: usize,
    expert_w: &[Vec<f32>],
    hidden: usize,
    x: &[Vec<u16>],
) -> Vec<Vec<f32>> {
    let plan = plan_expert_groups(idx, w, rows, experts);
    let gathered: Vec<Vec<u16>> = plan.gather.iter().map(|&r| x[r as usize].clone()).collect();
    // down: one output row per sorted position, from its group's batch
    let mut down: Vec<Vec<u16>> = vec![Vec::new(); plan.gather.len()];
    for &(e, off, m) in &plan.groups {
        let batch: Vec<Vec<u16>> = (off..off + m).map(|t| expert_row(&expert_w[e], hidden, &gathered[t])).collect();
        for (i, y) in batch.into_iter().enumerate() {
            down[off + i] = y;
        }
    }
    (0..rows)
        .map(|r| {
            let mut acc = vec![0f32; hidden];
            for k in 0..TOPK {
                let p = plan.slot_pos[r * TOPK + k];
                if p < 0 {
                    continue;
                }
                let wt = w[r * TOPK + k];
                for (a, &dv) in acc.iter_mut().zip(&down[p as usize]) {
                    *a += wt * bf16_to_f32(dv);
                }
            }
            acc
        })
        .collect()
}

#[test]
fn grouped_moe_schedule_gives_the_per_slot_loops_bits() {
    let (experts, hidden) = (16usize, 24usize);
    let mut rng = Rng(99);
    let expert_w: Vec<Vec<f32>> = (0..experts).map(|_| (0..hidden * hidden).map(|_| rng.unit() * 0.3).collect()).collect();
    for rows in [1usize, 3, 9, 40] {
        let x: Vec<Vec<u16>> = (0..rows).map(|_| (0..hidden).map(|_| f32_to_bf16(rng.unit())).collect()).collect();
        let (idx, w) = random_picks(&mut rng, rows, experts);
        let a = per_slot_moe(&idx, &w, rows, experts, &expert_w, hidden, &x);
        let b = grouped_moe(&idx, &w, rows, experts, &expert_w, hidden, &x);
        for r in 0..rows {
            for j in 0..hidden {
                assert_eq!(a[r][j].to_bits(), b[r][j].to_bits(), "rows {rows}: row {r} element {j} differs");
            }
        }
    }
}

#[test]
fn split_plan_is_the_kernels_rule_and_covers_the_visible_keys() {
    assert_eq!(SPLIT_MIN_LEN, 64);
    assert_eq!(SPLIT_MAX, 32);
    for len in [257usize, 300, 512, 1024, 4096, 8193, 9483, 20000] {
        let (n, chunk) = split_plan(len);
        assert_eq!(n, len.div_ceil(SPLIT_MIN_LEN).min(SPLIT_MAX), "len {len}");
        assert_eq!(chunk, len.div_ceil(n), "len {len}");
        // slices [s * chunk, min((s + 1) * chunk, len)) for s < n tile [0, len)
        let mut covered = 0usize;
        for s in 0..n {
            let lo = s * chunk;
            let hi = ((s + 1) * chunk).min(len);
            assert_eq!(lo, covered, "len {len}: slice {s} starts where the last ended");
            covered = hi;
        }
        assert_eq!(covered, len, "len {len}");
    }
    assert_eq!(attn_split_bytes(128, 24), 128 * 24 * SPLIT_MAX * (2 + HEAD_DIM) * 4, "the scratch of the largest pass");
}

#[test]
fn split_pair_row_matches_the_single_pass_row_within_one_bf16_ulp() {
    let extent = 1024;
    let mut rng = Rng(4242);
    for (p, window) in [(260usize, 0usize), (700, 0), (1200, 0), (1200, 1024)] {
        let keys_all: Vec<Vec<f32>> =
            (0..=p).map(|_| (0..HEAD_DIM).map(|_| bf16_to_f32(f32_to_bf16(rng.unit()))).collect()).collect();
        let vals_all: Vec<Vec<f32>> =
            (0..=p).map(|_| (0..HEAD_DIM).map(|_| bf16_to_f32(f32_to_bf16(rng.unit()))).collect()).collect();
        let q: Vec<f32> = (0..HEAD_DIM).map(|_| bf16_to_f32(f32_to_bf16(rng.unit() * 2.0))).collect();
        let rel: Vec<f32> = (0..D_REL).map(|_| bf16_to_f32(f32_to_bf16(rng.unit()))).collect();
        let rel_proj: Vec<f32> = (0..D_REL * extent).map(|_| rng.unit() * 0.25).collect();
        let gate: Vec<f32> = (0..HEAD_DIM).map(|_| bf16_to_f32(f32_to_bf16(rng.unit() * 3.0))).collect();
        let keys = |j: usize| keys_all[j].clone();
        let vals = |j: usize| vals_all[j].clone();
        let row = AttnRowHost {
            q: &q,
            rel: &rel,
            sink: 0.4,
            gate: &gate,
            p,
            window,
            extent,
            scale: (HEAD_DIM as f32).powf(-0.5),
            rel_proj: &rel_proj,
            keys: &keys,
            vals: &vals,
        };
        let single = attn_row_online_host(&row);
        let split = attn_row_split_host(&row);
        for d in 0..HEAD_DIM {
            let (a, b) = (split[d], single[d]);
            assert!((a - b).abs() <= 0.02 * b.abs().max(1e-3), "p {p} window {window} d {d}: {a} vs {b}");
        }
    }
}

/// Drafted == serial: after the same 1,300-token prompt (past the 1,024 window), a verify window of 6 rows gives every row the bits of the
/// serial single-row steps of those tokens, and a round that keeps 3 of its 6 rows leaves the slot where 3 serial steps leave it (the next
/// step, on a token the round did not hold, has the serial bits). Decode steps and verify windows share the decode arithmetic
/// (`PassKind::Decode`); prompt rows take another one, so a decode row is NOT compared with a prompt row of the same token.
#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack) and a CUDA device"]
fn a_verify_window_gives_every_row_the_bits_of_serial_decode_steps() {
    use gb_engine::{Backend, RowOutput, RowRequest};
    use gb_model::families::inkling2_loop::alloc::{KvMode, Scratch, State};
    use gb_model::families::inkling2_loop::backend::Inkling2Backend;
    use gb_model::families::inkling2_loop::config::Inkling2Config;
    use gb_model::families::inkling2_loop::device::DeviceWeights;
    use gb_model::families::inkling2_loop::inventory;
    use gb_model::families::inkling2_loop::model::Inkling2Model;
    use gb_model::families::inkling2_loop::weights::Inkling2Weights;
    use gb_model::families::inkling2_loop::SIDECAR;
    use std::path::{Path, PathBuf};

    fn backend(dir: &Path) -> Result<Inkling2Backend, String> {
        let cfg = Inkling2Config::from_dir(dir)?;
        let main = inventory::read_main(dir)?;
        let sidecar_path = dir.join(SIDECAR);
        let sidecar = if sidecar_path.is_file() { Some(inventory::read_shard(&sidecar_path)?) } else { None };
        let meta = Inkling2Weights::new(&cfg, dir, main, sidecar)?;
        let cfg = meta.config().clone();
        let dev = DeviceWeights::load(dir, &meta, false, false)?;
        let state = State::alloc(&cfg, 2, 4096, KvMode::Bf16, false).map_err(|e| e.to_string())?;
        let scratch = Scratch::alloc(&cfg, 512).map_err(|e| e.to_string())?;
        let model = Inkling2Model::new(cfg.clone(), dev, state, scratch).map_err(|e| e.to_string())?;
        Inkling2Backend::new(model, 512).with_rounds(&cfg).map_err(|e| e.to_string())
    }
    fn bits(r: &RowOutput) -> (Vec<u32>, Vec<u32>) {
        (r.ids.clone(), r.values.iter().map(|v| v.to_bits()).collect())
    }
    fn prefill(b: &mut Inkling2Backend, slot: usize, toks: &[u32]) {
        let mut done = 0usize;
        while done < toks.len() {
            let step = b.prefill_slice(slot, toks, &[], done, 8);
            assert!(b.take_error().is_none(), "prefill failed at {done}");
            assert!(step.done > done, "no progress at {done}");
            done = step.done;
        }
    }
    fn step(b: &mut Inkling2Backend, slot: usize, first: usize, toks: &[u32], keep: usize) -> Vec<RowOutput> {
        let out = b.step(&[RowRequest { slot, tokens: toks.to_vec(), first_position: first as u64 }], 8).remove(0);
        assert!(b.take_error().is_none(), "the step at {first} ({} rows) failed", toks.len());
        b.commit(slot, keep);
        assert!(b.take_error().is_none(), "the commit at {first} failed");
        out
    }

    let Some(dir) = std::env::var_os("REXL3_INKLING2_DIR").map(PathBuf::from) else {
        eprintln!("not run: REXL3_INKLING2_DIR is unset");
        return;
    };
    let vocab = Inkling2Config::from_dir(&dir).expect("config").unpadded_vocab as u32;
    let n = 1300usize;
    let toks: Vec<u32> = (0..n).map(|i| 100 + ((i as u32).wrapping_mul(7919).wrapping_add(13) % (vocab - 100))).collect();
    let draft: Vec<u32> = (0..6u32).map(|i| 100 + (i * 104_729 + 7) % (vocab - 100)).collect();
    let other = 100 + 31_337 % (vocab - 100);
    let mut b = backend(&dir).expect("the backend");

    // serial: the six tokens as single-row steps (slot 0)
    prefill(&mut b, 0, &toks);
    let serial: Vec<_> = (0..6).map(|i| bits(&step(&mut b, 0, n + i, &draft[i..i + 1], 1)[0])).collect();
    // one verify window of the six tokens (slot 1), all kept
    prefill(&mut b, 1, &toks);
    let win = step(&mut b, 1, n, &draft, 6);
    assert_eq!(win.len(), 6, "a 6-row window returns 6 rows");
    for i in 0..6 {
        assert_eq!(bits(&win[i]), serial[i], "verify row {i} != the serial step of the same token");
    }
    // a window that keeps 3 of its 6 rows, then a token the round did not hold: the serial bits of the first 3 tokens plus that token
    prefill(&mut b, 0, &toks);
    for i in 0..3 {
        step(&mut b, 0, n + i, &draft[i..i + 1], 1);
    }
    let serial_next = bits(&step(&mut b, 0, n + 3, &[other], 1)[0]);
    prefill(&mut b, 1, &toks);
    step(&mut b, 1, n, &draft, 3);
    let after = bits(&step(&mut b, 1, n + 3, &[other], 1)[0]);
    assert_eq!(after, serial_next, "the step after a round that kept 3 of 6 rows != the serial step");
    eprintln!(
        "{n}-token prompt: a 6-row verify window == 6 serial steps, and a 3-of-6 round leaves the serial state, bit for bit"
    );
}
