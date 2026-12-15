//! Wave-6b: the in-CTA shared-memory K-reduction kernels (`gate_up_kernel_smem`, `down_kernel_smem`) must be
//! bit-exact with the legacy global-partial kernels: the reduction order is the same ascending kc float32 chain,
//! so every output bit of the fused path must equal the legacy path's, at every row count.
//!
//! Two shapes cover the interesting template counts:
//!   * Qwen3.8-Flash-Next (fn_moe.rs): H 2560, I 640, KC 10 -> gate_up_smem<10>, down_smem<5>
//!   * MiniCPM-V-4.7 (minicpm_moe.rs): H 2048, I 512, KC 4 -> gate_up_smem<4>, down_smem<4>
//! Each file declares its own constants; this one runs both by including cases.rs twice with different names is not
//! possible (include! of a module is per-file), so the two shapes live in two targets below.
//! The Qwen4-35B-A3B shape (H 2048, I 512, 256 experts, top-8, KC 8: the row-staged gate/up at KC 8) lives in `mod qwen4`
//! at the end of this file.
mod common;
const H: usize = 2560;
const I: usize = 640;
const NE: usize = 512;
const TK: usize = 10;
const KC: usize = fmoe::DEFAULT_KC; // 10, valid at H = 2560
const SEED_STRIDE: usize = 1000;
fn bits_of(matrix: usize, expert: usize) -> usize {
    3 + (matrix * 5 + expert * 3) % 6
}
include!("fn_moe/cases.rs");

/// Every supported row count: the fused smem path and the legacy global-partial path produce the same bits.
#[test]
#[ignore]
fn smem_path_is_bit_exact_with_legacy() {
    let Some(st) = gpu() else { return };
    let o = Owned::new();
    let inp = inputs();
    // prime the smem path (cudaFuncSetAttribute) and check both directions of the toggle
    let prev = fmoe::set_legacy(false);
    for t in [1usize, 8, 64] {
        let fused = run_frost(&o, &inp, t, KC, &st).unwrap();
        assert_eq!(fmoe::set_legacy(true), false, "toggle was not false before");
        let legacy = run_frost(&o, &inp, t, KC, &st).unwrap();
        assert_eq!(fmoe::set_legacy(false), true, "toggle was not true after enabling legacy");
        // determinism probe: the fused path must be repeatable (a race would add run-to-run noise)
        let fused2 = run_frost(&o, &inp, t, KC, &st).unwrap();
        assert_eq!(fused, fused2, "t={t}: fused smem path is not deterministic (run-to-run)");
        if fused != legacy {
            let n = fused.iter().zip(&legacy).filter(|(a, b)| a != b).count();
            let first = fused.iter().zip(&legacy).position(|(a, b)| a != b).unwrap_or(usize::MAX);
            let total = t * H;
            eprintln!(
                "t={t}: fused vs legacy differ at {n}/{total} u16, first at index {first} (row {}, col {})",
                first / H,
                (first % H) * 2
            );
            let (fa, la) = (fused[first], legacy[first]);
            eprintln!("  fused={fa} legacy={la} (bf16 0x{fa:04x} vs 0x{la:04x})");
        }
        assert_eq!(fused, legacy, "t={t}: in-CTA smem path differs from the legacy global-partial path (bits)");
    }
    // the toggle returns to whatever it was
    let _ = fmoe::set_legacy(prev);
}

/// The fused path alone is still row-invariant and within the packed-weight CPU reference (the same checks the
/// legacy kernels are held to).
#[test]
fn smem_path_row_invariance_and_cpu_reference() {
    let Some(st) = gpu() else { return };
    let o = Owned::new();
    let inp = inputs();
    let full = run_frost(&o, &inp, 64, KC, &st).unwrap();
    for t in [1usize, 8, 37] {
        let g = run_frost(&o, &inp, t, KC, &st).unwrap();
        assert_eq!(g, full[..t * H], "smem path row invariance at t={t}");
    }
    let one = run_frost(&o, &inp, 1, KC, &st).unwrap();
    let cpu = cpu_row(&o, &inp, &one_sel(&o, &inp, &st), &one_rw(&o, &inp, &st));
    let err = rel(&one, &cpu);
    assert!(err < 0.03, "smem path vs the CPU reference: rel_l2 {err}");
}

/// Crude same-machine timing of the smem path vs the legacy global-partial path (T=8, one layer). Not a
/// substitute for nsys on the real decode: it isolates the kernel change on synthetic weights.
#[test]
#[ignore]
fn smem_vs_legacy_wallclock_probe() {
    let Some(st) = gpu() else { return };
    let o = Owned::new();
    let inp = inputs();
    let t = 8usize;
    // warm up (set attributes, caches)
    let _ = run_frost(&o, &inp, t, KC, &st).unwrap();
    assert_eq!(fmoe::set_legacy(true), false);
    let _ = run_frost(&o, &inp, t, KC, &st).unwrap();
    assert_eq!(fmoe::set_legacy(false), true);
    let mut smem = f64::MAX;
    let mut legacy = f64::MAX;
    for _ in 0..5 {
        let s0 = std::time::Instant::now();
        for _ in 0..20 {
            let _ = run_frost(&o, &inp, t, KC, &st).unwrap();
        }
        let d1 = s0.elapsed().as_secs_f64();
        assert_eq!(fmoe::set_legacy(true), false);
        let s1 = std::time::Instant::now();
        for _ in 0..20 {
            let _ = run_frost(&o, &inp, t, KC, &st).unwrap();
        }
        let d2 = s1.elapsed().as_secs_f64();
        assert_eq!(fmoe::set_legacy(false), true);
        smem = smem.min(d1 / 20.0);
        legacy = legacy.min(d2 / 20.0);
    }
    eprintln!("T=8 one layer: smem path {smem:.4} ms/call, legacy {legacy:.4} ms/call ({:.1}%)", smem / legacy * 100.0);
}

fn one_sel(o: &Owned, inp: &Inputs, st: &Stream) -> Vec<u32> {
    let x = DevBuf::from_slice(&inp.x[..H]).unwrap();
    let logits = DevBuf::from_slice(&inp.logits[..NE]).unwrap();
    let sg = DevBuf::from_slice(&inp.sg[..1]).unwrap();
    let mut sel = DevBuf::zeroed(1 * (TK + 1) * 4).unwrap();
    let mut rw = DevBuf::zeroed(1 * (TK + 1) * 4).unwrap();
    fn_moe::moe_topk_softmax(&logits, Some(&sg), &mut sel, &mut rw, NE, TK, 1, st).unwrap();
    dl(&sel, st)
}
fn one_rw(o: &Owned, inp: &Inputs, st: &Stream) -> Vec<f32> {
    let x = DevBuf::from_slice(&inp.x[..H]).unwrap();
    let logits = DevBuf::from_slice(&inp.logits[..NE]).unwrap();
    let sg = DevBuf::from_slice(&inp.sg[..1]).unwrap();
    let mut sel = DevBuf::zeroed(1 * (TK + 1) * 4).unwrap();
    let mut rw = DevBuf::zeroed(1 * (TK + 1) * 4).unwrap();
    fn_moe::moe_topk_softmax(&logits, Some(&sg), &mut sel, &mut rw, NE, TK, 1, st).unwrap();
    dl(&rw, st)
}

/// The row-staged entry with the Qwen4 flag `qwen4`. Production Flash-Next passes `false` (see [`run_frost_row_staged`]).
fn run_frost_row_staged_flag(o: &Owned, inp: &Inputs, t: usize, qwen4: bool, st: &Stream) -> Vec<u16> {
    let x = DevBuf::from_slice(&inp.x[..t * H]).unwrap();
    let logits = DevBuf::from_slice(&inp.logits[..t * NE]).unwrap();
    let sg = DevBuf::from_slice(&inp.sg[..t]).unwrap();
    let shape = fmoe::Shape { t, ne: NE, top_k: TK, h: H, i: I, kc: KC, max_tokens: 64 };
    let mut frost = DevBuf::zeroed(t * H * 2).unwrap();
    let mut ws = fmoe::workspace(64, TK, H, I, KC).unwrap();
    fmoe::forward_row_staged(
        &x,
        &logits,
        fmoe::LogitsDtype::Bf16,
        &sg,
        &o.tables(),
        &mut frost,
        shape,
        None,
        fmoe::SwigluLimit::default(),
        &mut ws,
        st,
        qwen4,
    )
    .unwrap();
    dl(&frost, st)
}

/// The Flash-Next row-staged call: the production `qwen4 = false` (the base router and launches).
fn run_frost_row_staged(o: &Owned, inp: &Inputs, t: usize, st: &Stream) -> Vec<u16> {
    run_frost_row_staged_flag(o, inp, t, false, st)
}

/// The row-staged entry (`fmoe::forward_row_staged`: min(T, 8) staged token rows and two CTAs an SM at one to four rows, the stock
/// launch above) writes the bits of `fmoe::forward` at every row count, across the one-to-four edge and the 8-token group split,
/// and repeats.
#[test]
fn row_staged_entry_is_bit_exact_with_forward() {
    let Some(st) = gpu() else { return };
    let o = Owned::new();
    let inp = inputs();
    for t in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 33, 64] {
        let stock = run_frost(&o, &inp, t, KC, &st).unwrap();
        let staged = run_frost_row_staged(&o, &inp, t, &st);
        let again = run_frost_row_staged(&o, &inp, t, &st);
        let n = stock.iter().zip(&staged).filter(|(a, b)| a != b).count();
        assert_eq!(n, 0, "t={t}: row-staged entry differs from fmoe::forward at {n}/{} bf16 outputs", t * H);
        assert_eq!(staged, again, "t={t}: row-staged entry is not repeatable");
    }
}

/// The Qwen4 flag at Flash-Next's own shape (H 2560, I 640, 512 experts, KC 10). `qwen4 = true` changes only the router
/// (`route_kernel_t`), so it must write the bits of the base router (`qwen4 = false`, the production Flash-Next value) at
/// every row count.
#[test]
fn router_qwen4_flag_is_bit_exact_at_flash_next_shape() {
    let Some(st) = gpu() else { return };
    let o = Owned::new();
    let inp = inputs();
    for t in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 16] {
        let base = run_frost_row_staged_flag(&o, &inp, t, false, &st);
        let q4 = run_frost_row_staged_flag(&o, &inp, t, true, &st);
        let n = base.iter().zip(&q4).filter(|(a, b)| a != b).count();
        assert_eq!(n, 0, "t={t}: the qwen4 router differs from the base router at {n}/{} bf16 outputs", t * H);
    }
}

/// Kernel A/B timing at one to eight rows, one MoE layer (route + gate/up + down), weights at the pack's widths (routed experts
/// 3-bit, the shared expert 5-bit): the stock `fmoe::forward`, the row-staged entry, and the legacy split-K gate/up
/// (`set_legacy(true)`). 16 windows of different rows rotate the expert picks; a cell is the median of 9 timings of 64 calls.
/// Also checks the three arms' bits are equal on every window. Run alone (`--test-threads=1`: it flips the global legacy toggle).
/// `FMOE_PROBE_T` (comma list, default 1..=8) picks the row counts and `FMOE_PROBE_REPS=0` skips the timing (an ncu run of the
/// bit loop: 16 windows x 3 arms of gate/up + down a row count).
#[test]
#[ignore]
fn row_staged_vs_stock_vs_legacy_probe() {
    let Some(st) = gpu() else { return };
    let o = Owned::with_bits(|_, e| if e == NE { 5 } else { 3 });
    let mut r = Rng(0x5eed_f00d);
    const WIN: usize = 16;
    let x: Vec<u16> = (0..WIN * 8 * H).map(|_| bf(r.uniform(-0.2, 0.2))).collect();
    let logits: Vec<u16> = (0..WIN * 8 * NE).map(|_| bf(r.uniform(-2., 2.))).collect();
    let sg: Vec<u16> = (0..WIN * 8).map(|_| bf(r.uniform(-1., 1.))).collect();
    let mut ws = fmoe::workspace(64, TK, H, I, KC).unwrap();
    let prev = fmoe::set_legacy(false);
    let ts: Vec<usize> =
        std::env::var("FMOE_PROBE_T").map_or((1..=8).collect(), |v| v.split(',').map(|x| x.trim().parse().unwrap()).collect());
    let reps: usize = std::env::var("FMOE_PROBE_REPS").map_or(9, |v| v.parse().unwrap());
    for t in ts {
        let bufs: Vec<(DevBuf, DevBuf, DevBuf)> = (0..WIN)
            .map(|w| {
                let o0 = w * 8;
                (
                    DevBuf::from_slice(&x[o0 * H..(o0 + t) * H]).unwrap(),
                    DevBuf::from_slice(&logits[o0 * NE..(o0 + t) * NE]).unwrap(),
                    DevBuf::from_slice(&sg[o0..o0 + t]).unwrap(),
                )
            })
            .collect();
        let shape = fmoe::Shape { t, ne: NE, top_k: TK, h: H, i: I, kc: KC, max_tokens: 64 };
        let mut out = DevBuf::zeroed(t * H * 2).unwrap();
        let tb = o.tables();
        let call = |arm: usize, w: usize, out: &mut DevBuf, ws: &mut DevBuf| {
            let (bx, bl, bs) = &bufs[w];
            if arm == 1 {
                fmoe::forward_row_staged(
                    bx,
                    bl,
                    fmoe::LogitsDtype::Bf16,
                    bs,
                    &tb,
                    out,
                    shape,
                    None,
                    fmoe::SwigluLimit::default(),
                    ws,
                    &st,
                    false,
                )
                .unwrap();
            } else {
                fmoe::set_legacy(arm == 2);
                fmoe::forward(bx, bl, fmoe::LogitsDtype::Bf16, bs, &tb, out, shape, None, fmoe::SwigluLimit::default(), ws, &st)
                    .unwrap();
            }
        };
        // bits: the three arms agree on every window
        for w in 0..WIN {
            let mut outs = Vec::new();
            for arm in 0..3 {
                call(arm, w, &mut out, &mut ws);
                outs.push(dl::<u16>(&out, &st));
            }
            assert_eq!(outs[0], outs[1], "t={t} window {w}: row-staged differs from stock");
            assert_eq!(outs[0], outs[2], "t={t} window {w}: legacy differs from stock");
        }
        if reps == 0 {
            continue;
        }
        let mut cell = [0f64; 3];
        for (arm, c) in cell.iter_mut().enumerate() {
            let mut v = Vec::new();
            for _ in 0..reps {
                st.sync().unwrap();
                let s0 = std::time::Instant::now();
                for k in 0..64 {
                    call(arm, k % WIN, &mut out, &mut ws);
                }
                st.sync().unwrap();
                v.push(s0.elapsed().as_secs_f64() * 1e6 / 64.0);
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            *c = v[reps / 2];
        }
        eprintln!(
            "probe t={t}: stock {:.1} us, row-staged {:.1} us ({:+.1}%), legacy split-K {:.1} us ({:+.1}%) a layer (route + gate/up + down)",
            cell[0],
            cell[1],
            (cell[1] / cell[0] - 1.0) * 100.0,
            cell[2],
            (cell[2] / cell[0] - 1.0) * 100.0
        );
    }
    fmoe::set_legacy(prev);
}

/// The Qwen4-35B-A3B MoE shape: H 2048, I 512, 256 routed experts, top-8 plus the shared expert, KC 8 (`kc_valid`: the 16
/// blocks of 128 split into 8 chunks of 2). `cases.rs` cannot be included a second time (its `golden_fn_moe_hashes` writes
/// REXL3_GOLDEN_OUT, so two copies would clobber one file), so this module carries its own copy of the synthetic packed
/// layer, built with the same `synth_group` calls, bits and seeds as cases.rs.
mod qwen4 {
    use super::common::{exl3_synth::synth_group, Rng};
    use gb_cuda::{fmoe, fn_moe, DevBuf, Stream};
    use gb_exl3::checkpoint::LoadedGroup;
    use gb_exl3::f16::f64_to_f16;
    use gb_exl3::Codebook;

    const H: usize = 2048;
    const I: usize = 512;
    const NE: usize = 256;
    const TK: usize = 8;
    const KC: usize = 8;
    const E: usize = NE + 1;
    const SEED_STRIDE: usize = 1000;

    fn gpu() -> Option<Stream> {
        if !gb_cuda::device_available() {
            eprintln!("not run: no CUDA device");
            return None;
        }
        gb_cuda::rt::init_context().ok()?;
        Stream::new().ok()
    }
    fn bf(v: f32) -> u16 {
        let b = v.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }
    fn dl<T: Copy + Default>(v: &DevBuf, st: &Stream) -> Vec<T> {
        st.sync().unwrap();
        v.to_vec().unwrap()
    }
    /// The EXL3 bits of gate (0), up (1) and down (2) of an expert: the 3-to-8 bit mix of the including targets.
    fn bits_of(matrix: usize, expert: usize) -> usize {
        3 + (matrix * 5 + expert * 3) % 6
    }

    struct Owned {
        /// Keeps the trellis / scale device buffers alive: the pointer tables below point into them.
        #[allow(dead_code)]
        keep: Vec<DevBuf>,
        tab: [DevBuf; 9],
        kt: DevBuf,
    }
    impl Owned {
        /// The layer with `bits(matrix, expert)` bits a matrix. Experts 0..NE are routed, entry NE is the shared expert.
        fn new(bits: impl Fn(usize, usize) -> usize) -> Self {
            let mut keep = Vec::new();
            let mut tables: Vec<DevBuf> = Vec::new();
            for p in 0..3 {
                let group: Vec<LoadedGroup> = (0..E)
                    .map(|e| {
                        synth_group(
                            if p == 2 { I } else { H },
                            if p == 2 { H } else { I },
                            bits(p, e),
                            Codebook::Mul1,
                            0x90240 + (p * SEED_STRIDE + e) as u64,
                        )
                    })
                    .collect();
                for kind in 0..3 {
                    let mut ptrs = Vec::new();
                    for g in &group {
                        let b = match kind {
                            0 => DevBuf::from_slice(&g.trellis).unwrap(),
                            1 => DevBuf::from_slice(&g.suh.iter().map(|x| f64_to_f16(*x)).collect::<Vec<_>>()).unwrap(),
                            _ => DevBuf::from_slice(&g.svh.iter().map(|x| f64_to_f16(*x)).collect::<Vec<_>>()).unwrap(),
                        };
                        ptrs.push(b.ptr() as u64);
                        keep.push(b);
                    }
                    tables.push(DevBuf::from_slice(&ptrs).unwrap());
                }
            }
            let tab: [DevBuf; 9] = tables.try_into().ok().unwrap();
            // ktab holds the EXL3 K2 (twice the bits) of gate, up, down per expert
            let kt: Vec<i32> = (0..E * 3).map(|i| (2 * bits(i % 3, i / 3)) as i32).collect();
            Owned { keep, tab, kt: DevBuf::from_slice(&kt).unwrap() }
        }
        fn tables(&self) -> fn_moe::ExpertTables<'_> {
            let a = &self.tab;
            fn_moe::ExpertTables {
                g_t: &a[0],
                g_su: &a[1],
                g_sv: &a[2],
                u_t: &a[3],
                u_su: &a[4],
                u_sv: &a[5],
                d_t: &a[6],
                d_su: &a[7],
                d_sv: &a[8],
                ktab: &self.kt,
            }
        }
    }

    struct Inputs {
        x: Vec<u16>,
        logits: Vec<u16>,
        sg: Vec<u16>,
    }
    fn inputs() -> Inputs {
        let mut r = Rng(0x0047_0425);
        Inputs {
            x: (0..64 * H).map(|_| bf(r.uniform(-0.2, 0.2))).collect(),
            logits: (0..64 * NE).map(|_| bf(r.uniform(-2., 2.))).collect(),
            sg: (0..64).map(|_| bf(r.uniform(-1., 1.))).collect(),
        }
    }

    /// One Qwen4-shape layer through one path. `Base` is `fmoe::forward` with the legacy mode 0 (the reference: at KC 8 its
    /// auto choice is the base fused smem gate/up, which every other family shares). `Qwen4(mode)` is the Qwen4 entry
    /// (`forward_row_staged` with `qwen4 = true`) at the legacy mode `mode`.
    #[derive(Clone, Copy)]
    enum Path {
        Base,
        Qwen4(i32),
    }

    fn run_path(path: Path, o: &Owned, inp: &Inputs, t: usize, ws: &mut DevBuf, st: &Stream) -> Vec<u16> {
        let x = DevBuf::from_slice(&inp.x[..t * H]).unwrap();
        let logits = DevBuf::from_slice(&inp.logits[..t * NE]).unwrap();
        let sg = DevBuf::from_slice(&inp.sg[..t]).unwrap();
        let shape = fmoe::Shape { t, ne: NE, top_k: TK, h: H, i: I, kc: KC, max_tokens: 64 };
        let mut out = DevBuf::zeroed(t * H * 2).unwrap();
        match path {
            Path::Base => {
                fmoe::set_legacy_mode(0);
                fmoe::forward(
                    &x,
                    &logits,
                    fmoe::LogitsDtype::Bf16,
                    &sg,
                    &o.tables(),
                    &mut out,
                    shape,
                    None,
                    fmoe::SwigluLimit::default(),
                    ws,
                    st,
                )
                .unwrap();
            }
            Path::Qwen4(mode) => {
                fmoe::set_legacy_mode(mode);
                fmoe::forward_row_staged(
                    &x,
                    &logits,
                    fmoe::LogitsDtype::Bf16,
                    &sg,
                    &o.tables(),
                    &mut out,
                    shape,
                    None,
                    fmoe::SwigluLimit::default(),
                    ws,
                    st,
                    true,
                )
                .unwrap();
            }
        }
        dl(&out, st)
    }

    /// Bit-identity on the Qwen4 shape (`KC = 8, H = 2048, I = 512`) across `T = 1..=9, 16`: every Qwen4 path (the default
    /// hybrid, forced fused smem, forced legacy split-K) writes the bits of the base `fmoe::forward`, and the default repeats
    /// on a reused workspace.
    #[test]
    fn qwen4_row_staged_is_bit_exact_with_forward() {
        let Some(st) = gpu() else { return };
        let o = Owned::new(bits_of);
        let inp = inputs();
        let mut ws = fmoe::workspace(64, TK, H, I, KC).unwrap();
        let prev = fmoe::set_legacy_mode(0);
        for t in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 16] {
            let base = run_path(Path::Base, &o, &inp, t, &mut ws, &st);
            let hybrid = run_path(Path::Qwen4(0), &o, &inp, t, &mut ws, &st);
            for (label, path) in [("smem", Path::Qwen4(-1)), ("legacy_split_k", Path::Qwen4(1))] {
                let got = run_path(path, &o, &inp, t, &mut ws, &st);
                let n = base.iter().zip(&got).filter(|(a, b)| a != b).count();
                assert_eq!(n, 0, "qwen4 t={t}: {label} differs from base forward at {n}/{} bf16 outputs", t * H);
            }
            let n = base.iter().zip(&hybrid).filter(|(a, b)| a != b).count();
            assert_eq!(n, 0, "qwen4 t={t}: default hybrid differs from base forward at {n}/{} bf16 outputs", t * H);
            let again = run_path(Path::Qwen4(0), &o, &inp, t, &mut ws, &st);
            assert_eq!(hybrid, again, "qwen4 t={t}: default hybrid is not repeatable on a reused workspace");
        }
        fmoe::set_legacy_mode(prev);
    }

    /// Kernel A/B timing at one to eight rows, one Qwen4-shape MoE layer (route + gate/up + down): the base `fmoe::forward`
    /// (arm 0, the reference), the Qwen4 entry at its default (arm 1), and the Qwen4 entry forced to the legacy split-K
    /// gate/up (arm 2). Routed experts at 3 bits, the shared expert at 5 (the bench convention of
    /// `row_staged_vs_stock_vs_legacy_probe`). 16 windows of different rows rotate the expert picks; a cell is the median of 9
    /// timings of 64 calls. Also checks the three arms agree on every window. Run alone (`--test-threads=1`: it flips the global
    /// legacy mode). `FMOE_PROBE_T` (comma list, default 1..=8) picks the row counts and `FMOE_PROBE_REPS=0` skips the timing.
    #[test]
    #[ignore]
    fn qwen4_row_staged_vs_stock_vs_legacy_probe() {
        let Some(st) = gpu() else { return };
        let o = Owned::new(|_, e| if e == NE { 5 } else { 3 });
        let mut r = Rng(0x5eed_4f00d);
        const WIN: usize = 16;
        let x: Vec<u16> = (0..WIN * 8 * H).map(|_| bf(r.uniform(-0.2, 0.2))).collect();
        let logits: Vec<u16> = (0..WIN * 8 * NE).map(|_| bf(r.uniform(-2., 2.))).collect();
        let sg: Vec<u16> = (0..WIN * 8).map(|_| bf(r.uniform(-1., 1.))).collect();
        let mut ws = fmoe::workspace(64, TK, H, I, KC).unwrap();
        let prev = fmoe::set_legacy_mode(0);
        let ts: Vec<usize> = std::env::var("FMOE_PROBE_T")
            .map_or((1..=8).collect(), |v| v.split(',').map(|x| x.trim().parse().unwrap()).collect());
        let reps: usize = std::env::var("FMOE_PROBE_REPS").map_or(9, |v| v.parse().unwrap());
        for t in ts {
            let bufs: Vec<(DevBuf, DevBuf, DevBuf)> = (0..WIN)
                .map(|w| {
                    let o0 = w * 8;
                    (
                        DevBuf::from_slice(&x[o0 * H..(o0 + t) * H]).unwrap(),
                        DevBuf::from_slice(&logits[o0 * NE..(o0 + t) * NE]).unwrap(),
                        DevBuf::from_slice(&sg[o0..o0 + t]).unwrap(),
                    )
                })
                .collect();
            let shape = fmoe::Shape { t, ne: NE, top_k: TK, h: H, i: I, kc: KC, max_tokens: 64 };
            let mut out = DevBuf::zeroed(t * H * 2).unwrap();
            let tb = o.tables();
            let call = |arm: usize, w: usize, out: &mut DevBuf, ws: &mut DevBuf| {
                let (bx, bl, bs) = &bufs[w];
                match arm {
                    0 => {
                        fmoe::set_legacy_mode(0);
                        fmoe::forward(
                            bx,
                            bl,
                            fmoe::LogitsDtype::Bf16,
                            bs,
                            &tb,
                            out,
                            shape,
                            None,
                            fmoe::SwigluLimit::default(),
                            ws,
                            &st,
                        )
                        .unwrap();
                    }
                    _ => {
                        fmoe::set_legacy_mode(if arm == 1 { 0 } else { 1 });
                        fmoe::forward_row_staged(
                            bx,
                            bl,
                            fmoe::LogitsDtype::Bf16,
                            bs,
                            &tb,
                            out,
                            shape,
                            None,
                            fmoe::SwigluLimit::default(),
                            ws,
                            &st,
                            true,
                        )
                        .unwrap();
                    }
                }
            };
            // bits: the three arms agree on every window
            for w in 0..WIN {
                let mut outs = Vec::new();
                for arm in 0..3 {
                    call(arm, w, &mut out, &mut ws);
                    outs.push(dl::<u16>(&out, &st));
                }
                assert_eq!(outs[0], outs[1], "qwen4 t={t} window {w}: qwen4 default differs from base forward");
                assert_eq!(outs[0], outs[2], "qwen4 t={t} window {w}: qwen4 legacy split-K differs from base forward");
            }
            if reps == 0 {
                continue;
            }
            let mut cell = [0f64; 3];
            for (arm, c) in cell.iter_mut().enumerate() {
                let mut v = Vec::new();
                for _ in 0..reps {
                    st.sync().unwrap();
                    let s0 = std::time::Instant::now();
                    for k in 0..64 {
                        call(arm, k % WIN, &mut out, &mut ws);
                    }
                    st.sync().unwrap();
                    v.push(s0.elapsed().as_secs_f64() * 1e6 / 64.0);
                }
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                *c = v[reps / 2];
            }
            eprintln!(
                "qwen4 probe t={t}: base forward {:.1} us, qwen4 default {:.1} us ({:+.1}%), qwen4 legacy split-K {:.1} us ({:+.1}%) a layer (route + gate/up + down)",
                cell[0],
                cell[1],
                (cell[1] / cell[0] - 1.0) * 100.0,
                cell[2],
                (cell[2] / cell[0] - 1.0) * 100.0
            );
        }
        fmoe::set_legacy_mode(prev);
    }
}
