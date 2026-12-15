//! Inkling-2-Mini DSpark draft head: the once-a-round base logits with the per-step Markov correction on their candidates, and the keyed
//! (coupled) draft pick for sampled requests.
//!
//! Host tests (any machine, `REXL3_NO_CUDA=1 cargo test -p gb-model --test inkling2_loop_draft`): the keyed record a round carries, and the
//! `REXL3_INKLING2_DRAFT_NOISE` setting.
//!
//! GPU tests (`#[ignore]`, run with `-- --ignored --nocapture` on a CUDA device):
//! * `the_markov_pick_kernel_matches_its_host_mirror`: `dspark_markov_pick` against `dspark_markov_pick_host` on random candidates, folds
//!   and latents, argmax and keyed, several seeds (no pack needed);
//! * `drafted_equals_serial_greedy_and_sampled` (needs `REXL3_INKLING2_DIR`, a pack with the DSpark sidecar): the engine's replies with the
//!   DSpark drafter equal its serial replies, token for token, at temperature 0 and at temperature 1 for several seeds, with the keyed and
//!   the argmax pick; it prints the speculation counters of each arm (proposals change acceptance only, never a token).

use gb_cuda::inkling2_loop::DraftKeyed;
use gb_model::families::inkling2_loop::backend::draft_noise_from;
use gb_model::families::inkling2_loop::dspark::draft_keying;
use gb_sampling::Sampling;
use gb_spec::DraftPick;

#[test]
fn a_sampled_request_keys_its_drafts_at_the_verify_position_and_a_greedy_one_does_not() {
    let s = Sampling { seed: 42, temperature: 0.8, top_k: 20, top_p: 0.95, min_p: 0.05 };
    let k = draft_keying(Some((&s, 1234)), DraftPick::Keyed);
    // draft 0 of a 1,234-token sequence is verified at position 1,234 (`gb_spec::draft_position`)
    assert_eq!(
        k,
        DraftKeyed { seed: 42, first_position: 1234, temperature: 0.8, top_p: 0.95, min_p: 0.05, top_k: 20, keyed: 1 },
        "a sampled request carries its sampler"
    );
    assert_eq!(draft_keying(Some((&s, 1234)), DraftPick::Argmax).keyed, 0, "the argmax pick never keys");
    let g = Sampling { temperature: 0.0, ..s };
    assert_eq!(draft_keying(Some((&g, 1234)), DraftPick::Keyed).keyed, 0, "temperature 0 is the argmax");
    assert_eq!(draft_keying(None, DraftPick::Keyed), DraftKeyed::default());
}

#[test]
fn the_draft_noise_setting_is_keyed_by_default_and_refuses_anything_but_on_or_off() {
    assert_eq!(draft_noise_from(None).unwrap(), DraftPick::Keyed);
    assert_eq!(draft_noise_from(Some("0")).unwrap(), DraftPick::Argmax);
    assert_eq!(draft_noise_from(Some("1")).unwrap(), DraftPick::Keyed);
    assert!(draft_noise_from(Some("2")).is_err());
}

#[test]
#[ignore = "GPU: needs a CUDA device"]
fn the_markov_pick_kernel_matches_its_host_mirror() {
    use gb_cuda::inkling2_loop::{
        bf16_to_f32, dspark_markov_logits, dspark_markov_pick, f32_to_bf16, PickCorrection, DRAFT_CANDIDATES,
    };
    use gb_cuda::rt::{DevBuf, Stream};
    use gb_model::families::inkling2_loop::dspark::dspark_markov_pick_host;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unit(&mut self) -> f32 {
            ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }
    let st = Stream::new().expect("stream");
    let (rank, valid, ld) = (256usize, 3000usize, 3072usize);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let fold: Vec<f32> = (0..rank * ld).map(|_| rng.unit() * 0.05).collect();
    let fold_b: Vec<f32> = (0..ld).map(|_| rng.unit()).collect();
    let d_fold = DevBuf::from_slice(&fold).unwrap();
    let d_fold_b = DevBuf::from_slice(&fold_b).unwrap();
    let mut d_prev = DevBuf::zeroed(4).unwrap();
    let mut d_arr = DevBuf::zeroed(8 * 4).unwrap();
    let (mut checked, mut keyed_checked) = (0usize, 0usize);
    for trial in 0..64 {
        let k = [1usize, 5, 28, DRAFT_CANDIDATES][trial % 4];
        // distinct candidate ids, base values in descending order (as topk_f32 leaves them), one -inf pad sometimes
        let mut ids: Vec<i32> = Vec::with_capacity(k);
        while ids.len() < k {
            let id = (rng.next() % valid as u64) as i32;
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        let mut vals: Vec<f32> = (0..k).map(|_| rng.unit() * 4.0).collect();
        vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
        if k > 4 && trial % 3 == 0 {
            vals[k - 1] = f32::NEG_INFINITY;
            ids[k - 1] = valid as i32;
        }
        let latent_bf: Vec<u16> = (0..rank).map(|_| f32_to_bf16(rng.unit())).collect();
        let latent: Vec<f32> = latent_bf.iter().map(|&b| bf16_to_f32(b)).collect();
        let d_ids = DevBuf::from_slice(&ids).unwrap();
        let d_vals = DevBuf::from_slice(&vals).unwrap();
        let d_lat = DevBuf::from_slice(&latent_bf).unwrap();
        let col = |id: usize| (0..rank).map(|r| fold[r * ld + id]).collect::<Vec<f32>>();
        for (seed, temp) in [(0u64, 0.0f64), (1, 1.0), (2, 0.7), (3, 1.0), (4, 1.3)] {
            let p = DraftKeyed {
                seed,
                first_position: 1000 + trial as u64,
                temperature: temp,
                top_p: if seed % 2 == 0 { 0.95 } else { 1.0 },
                min_p: if seed == 4 { 0.05 } else { 0.0 },
                top_k: if seed == 3 { 0 } else { 20 },
                keyed: (temp > 0.0) as i32,
            };
            let step = (trial + seed as usize) % 7;
            let corr = PickCorrection { fold: &d_fold, fold_b: &d_fold_b, latent: &d_lat, rank, ld, softcap: 30.0 };
            dspark_markov_pick(&d_ids, &d_vals, k, Some(&corr), valid, &p, step, &mut d_prev, &mut d_arr, &st).expect("launch");
            st.sync().unwrap();
            let (mut prev, mut arr) = ([0i32; 1], [0i32; 8]);
            d_prev.download(&mut prev).unwrap();
            d_arr.download(&mut arr).unwrap();
            let want = dspark_markov_pick_host(&ids, &vals, &col, &fold_b, &latent, valid, 30.0, &p, step);
            assert_eq!(prev[0], want, "trial {trial} k {k} seed {seed} T {temp}: the kernel's pick != the host mirror's");
            assert_eq!(arr[step], want, "trial {trial}: draft slot {step} not written");
            checked += 1;
            keyed_checked += p.keyed as usize;
        }
    }
    eprintln!("markov pick: {checked} picks ({keyed_checked} keyed) equal the host mirror");

    // the serving path: the whole-vocabulary corrected logits (bf16 fold), then the pick over candidates taken as they are
    let fold16: Vec<u16> = fold.iter().map(|&f| f32_to_bf16(f)).collect();
    let d_fold16 = DevBuf::from_slice(&fold16).unwrap();
    let mut d_out = DevBuf::zeroed(ld * 4).unwrap();
    let mut worst = 0f32;
    for trial in 0..8 {
        let base: Vec<f32> = (0..ld).map(|_| rng.unit() * 4.0).collect();
        let latent_bf: Vec<u16> = (0..rank).map(|_| f32_to_bf16(rng.unit())).collect();
        let d_base = DevBuf::from_slice(&base).unwrap();
        let d_lat = DevBuf::from_slice(&latent_bf).unwrap();
        dspark_markov_logits(&d_base, &d_fold16, &d_fold_b, &d_lat, rank, ld, valid, 30.0, &mut d_out, &st).expect("launch");
        st.sync().unwrap();
        let mut got = vec![0f32; ld];
        d_out.download(&mut got).unwrap();
        for v in 0..ld {
            if v >= valid {
                assert_eq!(got[v], f32::NEG_INFINITY, "trial {trial}: column {v} past the vocabulary is not -inf");
                continue;
            }
            let mut acc = 0f32;
            for r in 0..rank {
                acc = bf16_to_f32(fold16[r * ld + v]).mul_add(bf16_to_f32(latent_bf[r]), acc);
            }
            let x = base[v] + fold_b[v] + acc;
            let want = 30.0 * (x / 30.0).tanh();
            worst = worst.max((got[v] - want).abs());
        }
    }
    assert!(worst < 1e-4, "the corrected logits differ from the host by {worst}");
    eprintln!("markov logits: 8 x {valid} corrected logits within {worst:e} of the host");
}

/// Every buffer the draft round and the fold build take row windows of with `subview` is a view into a block (`subview` of an allocation
/// of its own panics, which is how the first build of this change failed at boot); the top-k outputs, allocations of their own, are only
/// ever `slice`d. Needs a device (no allocation without CUDA), not a pack: the testdata config (or `REXL3_INKLING2_DIR`'s) sizes the buffers.
#[test]
#[ignore = "GPU: needs a CUDA device"]
fn the_draft_buffers_that_are_windowed_are_views_into_blocks() {
    use gb_model::families::inkling2_loop::alloc::{KvMode, Scratch, State};
    use gb_model::families::inkling2_loop::config::Inkling2Config;
    use gb_model::families::inkling2_loop::dspark::DsparkScratch;
    // the pack's config when the run names one (a test binary copied to another machine has no source tree), else the testdata copy
    let dir = std::env::var_os("REXL3_INKLING2_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/families/inkling2_loop/testdata"));
    let cfg = Inkling2Config::from_dir(&dir).unwrap_or_else(|e| panic!("config at {}: {e}", dir.display()));
    let ds = DsparkScratch::alloc(&cfg, 8).expect("draft scratch");
    for (name, b) in
        [("x", &ds.x), ("normed", &ds.normed), ("fold", &ds.fold), ("fold_b", &ds.fold_b), ("ctx_f_tap", &ds.ctx_f_tap)]
    {
        assert!(b.block().is_some(), "DsparkScratch::{name} is windowed with subview, so it must be a view into a block");
        let _ = b.subview(0, b.bytes().min(64));
    }
    let sc = Scratch::alloc(&cfg, 8).expect("scratch");
    let _ = sc.topk_ids.slice(0, 64 * 4);
    let _ = sc.topk_vals.slice(0, 64 * 4);
    let st = State::alloc(&cfg, 1, 1024, KvMode::Bf16, true).expect("state");
    let ds_st = st.dspark.as_ref().expect("drafter state");
    let _ = ds_st.last_taps.subview(0, 64);
    let _ = ds_st.rnn_state.subview(0, 64);
    // the fold build's own temporaries are made the same way (`DevBuf::zeroed_view`), and its row windows of them work
    let tmp = gb_cuda::rt::DevBuf::zeroed_view(256 * 2304 * 2).expect("view");
    let _ = tmp.subview(8 * 2304 * 2, 8 * 2304 * 2);
}

#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack with the DSpark sidecar) and a CUDA device"]
fn drafted_equals_serial_greedy_and_sampled() {
    use gb_engine::{Drafter, Engine, EngineConfig, NoDrafts, Output, Request};
    use gb_model::families::inkling2_loop::alloc::{KvMode, Scratch, State};
    use gb_model::families::inkling2_loop::backend::Inkling2Backend;
    use gb_model::families::inkling2_loop::config::Inkling2Config;
    use gb_model::families::inkling2_loop::device::DeviceWeights;
    use gb_model::families::inkling2_loop::inventory;
    use gb_model::families::inkling2_loop::model::Inkling2Model;
    use gb_model::families::inkling2_loop::weights::Inkling2Weights;
    use gb_model::families::inkling2_loop::SIDECAR;
    use gb_sched::{Admission, CostModel, ModelMemory};
    use std::path::{Path, PathBuf};

    fn engine(dir: &Path, drafting: bool, pick: DraftPick) -> Engine<Inkling2Backend> {
        let cfg = Inkling2Config::from_dir(dir).expect("config");
        let main = inventory::read_main(dir).expect("main");
        let sidecar = Some(inventory::read_shard(&dir.join(SIDECAR)).expect("the DSpark sidecar"));
        let meta = Inkling2Weights::new(&cfg, dir, main, sidecar).expect("weights");
        let cfg = meta.config().clone();
        let dev = DeviceWeights::load(dir, &meta, true, false).expect("load");
        let state = State::alloc(&cfg, 1, 8192, KvMode::Bf16, true).expect("state");
        let scratch = Scratch::alloc(&cfg, 512).expect("scratch");
        let model = Inkling2Model::new(cfg.clone(), dev, state, scratch).expect("model");
        let mut b = Inkling2Backend::new(model, 512).with_rounds(&cfg).expect("rounds");
        b.draft_pick = pick;
        let mm =
            ModelMemory { weights_bytes: 0, kv_bytes_per_token: 32768, state_bytes_per_slot: 256 << 20, activation_reserve: 0 };
        let admission = Admission::new(96 << 30, 0, mm, 1).unwrap().with_max_context(8192);
        let make: Box<dyn Fn() -> Box<dyn Drafter>> = Box::new(|| Box::new(NoDrafts));
        // a flat cost: the budget keeps every draft, so every position of the head is verified
        let cost = CostModel::from_table(vec![(1, 1.0), (64, 1.0)]);
        Engine::new(b, admission, EngineConfig { max_rows: 64, max_drafts: 7, cost, drafting }, make)
    }
    fn one(e: &mut Engine<Inkling2Backend>, r: Request) -> Output {
        let id = e.submit(r).unwrap();
        e.run().unwrap();
        assert!(e.take_failed().is_empty(), "no request may fail");
        let mut outs = e.take_outputs();
        outs.retain(|o| o.id == id);
        outs.remove(0)
    }

    let Some(dir) = std::env::var_os("REXL3_INKLING2_DIR").map(PathBuf::from) else {
        eprintln!("not run: REXL3_INKLING2_DIR is unset");
        return;
    };
    let vocab = Inkling2Config::from_dir(&dir).expect("config").unpadded_vocab as u32;
    // a repetitive prompt (the draft has something to predict) past the 1,024 window
    let prompt: Vec<u32> = (0..1200u32).map(|i| 1000 + (i % 97) * 13 % (vocab - 1000)).collect();
    // one engine (one copy of the weights): `draft: false` is its serial reference path, and the pick is switched on the backend
    let mut e = engine(&dir, true, DraftPick::Keyed);
    for (seed, temp) in [(7u64, 0.0f64), (1, 1.0), (2, 1.0), (3, 1.0), (4, 0.7)] {
        let r = Request {
            prompt: prompt.clone(),
            sampling: Sampling { seed, temperature: temp, top_k: 20, top_p: 0.95, min_p: 0.0 },
            max_new: 96,
            stop: vec![],
            draft: true,
            images: vec![],
            cache: false,
        };
        let want = one(&mut e, Request { draft: false, ..r.clone() });
        assert_eq!(want.drafted, 0, "the serial reference drafts nothing");
        for pick in [DraftPick::Keyed, DraftPick::Argmax] {
            e.backend.draft_pick = pick;
            let got = one(&mut e, r.clone());
            assert_eq!(got.tokens, want.tokens, "seed {seed} T {temp}: drafted ({pick:?}) != serial");
            assert!(got.drafted > 0, "seed {seed} T {temp} {pick:?}: the drafted arm drafted nothing");
            eprintln!(
                "seed {seed} T {temp} {pick:?}: drafted == serial ({} tokens); rounds {} drafted {} accepted {}",
                got.tokens.len(),
                got.rounds,
                got.drafted,
                got.accepted
            );
        }
        e.backend.draft_pick = DraftPick::Keyed;
    }
}
