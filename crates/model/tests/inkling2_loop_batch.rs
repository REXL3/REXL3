//! Inkling-2-Mini batched multi-slot decode: the batch invariance contract.
//!
//! GPU test (`#[ignore]`, needs `REXL3_INKLING2_DIR` and a CUDA device; run with `-- --ignored --nocapture`): eight slots with prompts
//! of eight lengths (40 to 8,200 tokens) decode greedily, joining and leaving at different steps, so a step batches 1 to 8 of them, in a
//! shuffled row order, over a non-contiguous slot set. Every row of every step has the bits of the same slot decoding alone (the
//! per-request path, one slot in the backend), and with the DSpark sidecar the drafter's proposal after each slot's last step (its
//! taps and absorbed context, written by the batched passes) is the solo run's. The batched-pass counter must show every group size
//! 2..=8 ran, so the test cannot pass by never batching.
//!
//! `REXL3_INKLING2_BATCH_TEST_SLOTS` (default 8) is how many of the eight run: a 24 GiB card cannot hold eight slots of the pack
//! (about 0.8 GiB of rings and drafter context a slot beside the KV, which do not shrink with the window) and runs the first `n`
//! prompts in the first `n` slots of the mapping below, covering 2..=`n`. The default is the whole schedule, unchanged.

#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack) and a CUDA device"]
fn every_slot_of_a_batched_decode_gets_the_bits_of_its_solo_decode() {
    use gb_engine::{Backend, RowOutput, RowRequest};
    use gb_model::families::inkling2_loop::alloc::{KvMode, Scratch, State};
    use gb_model::families::inkling2_loop::backend::Inkling2Backend;
    use gb_model::families::inkling2_loop::config::Inkling2Config;
    use gb_model::families::inkling2_loop::device::DeviceWeights;
    use gb_model::families::inkling2_loop::inventory;
    use gb_model::families::inkling2_loop::model::Inkling2Model;
    use gb_model::families::inkling2_loop::weights::Inkling2Weights;
    use gb_model::families::inkling2_loop::SIDECAR;
    use gb_sampling::Sampling;
    use std::path::{Path, PathBuf};

    let slots: usize =
        std::env::var("REXL3_INKLING2_BATCH_TEST_SLOTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8).clamp(2, 8);
    const CTX: usize = 12_288;

    fn backend(dir: &Path, slots: usize) -> Result<Inkling2Backend, String> {
        let cfg = Inkling2Config::from_dir(dir)?;
        let main = inventory::read_main(dir)?;
        let sidecar_path = dir.join(SIDECAR);
        let sidecar = if sidecar_path.is_file() { Some(inventory::read_shard(&sidecar_path)?) } else { None };
        let with_ds = sidecar.is_some();
        let meta = Inkling2Weights::new(&cfg, dir, main, sidecar)?;
        let dev = DeviceWeights::load(dir, &meta, with_ds, false)?;
        let has_ds = dev.dspark.is_some();
        let state = State::alloc(&cfg, slots, CTX, KvMode::Bf16, has_ds).map_err(|e| e.to_string())?;
        let scratch = Scratch::alloc(&cfg, 512).map_err(|e| e.to_string())?;
        let model = Inkling2Model::new(cfg.clone(), dev, state, scratch).map_err(|e| e.to_string())?;
        Inkling2Backend::new(model, 512).with_rounds(&cfg).map_err(|e| e.to_string())
    }
    fn bits(r: &RowOutput) -> (Vec<u32>, Vec<u32>) {
        (r.ids.clone(), r.values.iter().map(|v| v.to_bits()).collect())
    }
    fn prefill(b: &mut Inkling2Backend, slot: usize, toks: &[u32]) -> RowOutput {
        let mut done = 0usize;
        loop {
            let step = b.prefill_slice(slot, toks, &[], done, 16);
            assert!(b.take_error().is_none(), "prefill of slot {slot} failed at {done}");
            assert!(step.done > done, "no progress at {done}");
            done = step.done;
            if let Some(r) = step.row {
                return r;
            }
        }
    }
    fn greedy() -> Sampling {
        Sampling { temperature: 0.0, ..Sampling::default() }
    }

    let Some(dir) = std::env::var_os("REXL3_INKLING2_DIR").map(PathBuf::from) else {
        eprintln!("not run: REXL3_INKLING2_DIR is unset");
        return;
    };
    let vocab = Inkling2Config::from_dir(&dir).expect("config").unpadded_vocab as u32;
    let lens = [40usize, 300, 1300, 5000, 77, 2049, 600, 8200];
    // (start tick, steps) per prompt: joins and leaves at different ticks, so every group size from 1 to 8 runs
    let plan = [(0usize, 70usize), (0, 40), (2, 60), (4, 50), (6, 44), (8, 30), (9, 52), (10, 25)];
    // slot of each prompt in the batched run: not its index, and slot 3 stays free until prompt 7 (a non-contiguous set). With
    // fewer slots than eight, the mapping keeps its slots that exist, in its order: as many as there are prompts, none the index.
    let slot_of: Vec<usize> = [5usize, 0, 7, 2, 6, 1, 4, 3].into_iter().filter(|&s| s < slots).collect();
    assert_eq!(slot_of.len(), slots, "the mapping must give every prompt its own slot");
    let lens = &lens[..slots];
    let plan = &plan[..slots];
    let prompts: Vec<Vec<u32>> = lens
        .iter()
        .enumerate()
        .map(|(p, &n)| (0..n).map(|i| 100 + ((i as u32 * 7919 + p as u32 * 104_729 + 13) % (vocab - 100))).collect::<Vec<u32>>())
        .collect();
    let mut b = backend(&dir, slots).expect("the backend");
    let has_ds = b.model.has_dspark();

    // solo: each prompt alone in slot 0, `steps` greedy one-row steps, then (with a drafter) a proposal
    let mut solo_rows: Vec<Vec<(Vec<u32>, Vec<u32>)>> = Vec::new();
    let mut solo_drafts: Vec<Option<Vec<u32>>> = Vec::new();
    for (p, toks) in prompts.iter().enumerate() {
        let mut seq = toks.clone();
        let mut next = prefill(&mut b, 0, toks).ids[0];
        let mut rows = Vec::new();
        for _ in 0..plan[p].1 {
            seq.push(next);
            let out = b.step(&[RowRequest { slot: 0, tokens: vec![next], first_position: (seq.len() - 1) as u64 }], 8).remove(0);
            assert!(b.take_error().is_none(), "solo step of prompt {p} failed");
            b.commit(0, 1);
            rows.push(bits(&out[0]));
            next = out[0].ids[0];
        }
        seq.push(next);
        solo_drafts.push(if has_ds { b.propose(0, &seq, &greedy(), 7) } else { None });
        b.release(0);
        solo_rows.push(rows);
    }
    let before = b.model.batched_passes;
    assert!(before.iter().all(|&c| c == 0), "the solo runs never batch");

    // batched: every prompt in its own slot, the active ones stepped together each tick, rows in a rotating order
    let mut seqs: Vec<Vec<u32>> = vec![Vec::new(); lens.len()];
    let mut next: Vec<u32> = vec![0; lens.len()];
    let mut done: Vec<usize> = vec![0; lens.len()];
    let mut drafts: Vec<Option<Vec<u32>>> = vec![None; lens.len()];
    let mut tick = 0usize;
    while done.iter().zip(plan.iter()).any(|(&d, &(_, n))| d < n) {
        for p in 0..lens.len() {
            if plan[p].0 == tick {
                seqs[p] = prompts[p].clone();
                next[p] = prefill(&mut b, slot_of[p], &prompts[p]).ids[0];
            }
        }
        let mut active: Vec<usize> = (0..lens.len()).filter(|&p| tick >= plan[p].0 && done[p] < plan[p].1).collect();
        let k = active.len().max(1);
        active.rotate_left(tick % k);
        if tick % 3 == 1 {
            active.reverse();
        }
        let reqs: Vec<RowRequest> = active
            .iter()
            .map(|&p| {
                seqs[p].push(next[p]);
                RowRequest { slot: slot_of[p], tokens: vec![next[p]], first_position: (seqs[p].len() - 1) as u64 }
            })
            .collect();
        if !reqs.is_empty() {
            let outs = b.step(&reqs, 8);
            assert!(b.take_error().is_none(), "the step at tick {tick} ({} slots) failed", reqs.len());
            for (&p, out) in active.iter().zip(&outs) {
                b.commit(slot_of[p], 1);
                assert_eq!(
                    bits(&out[0]),
                    solo_rows[p][done[p]],
                    "prompt {p} (slot {}, {} tokens) step {} in a {}-slot step at tick {tick}: not its solo bits",
                    slot_of[p],
                    lens[p],
                    done[p],
                    reqs.len()
                );
                next[p] = out[0].ids[0];
                done[p] += 1;
                if done[p] == plan[p].1 {
                    let mut seq = seqs[p].clone();
                    seq.push(next[p]);
                    drafts[p] = if has_ds { b.propose(slot_of[p], &seq, &greedy(), 7) } else { None };
                }
            }
        }
        tick += 1;
    }
    for p in 0..lens.len() {
        assert_eq!(
            drafts[p], solo_drafts[p],
            "prompt {p}: the drafter's proposal after the batched decode != after the solo one"
        );
    }
    let ran = b.model.batched_passes;
    eprintln!("batched passes by slot count (index = slots): {:?}; drafter: {has_ds}", &ran[..]);
    for (n, &c) in ran.iter().enumerate().skip(2).take(slots - 2) {
        assert!(c > 0, "no batched pass of {n} slots ran: the schedule must cover 2..={slots}");
    }
    eprintln!(
        "batch invariance: {} rows over {tick} ticks, every row == its solo decode bit for bit (drafts too: {has_ds})",
        plan.iter().map(|p| p.1).sum::<usize>()
    );
}
