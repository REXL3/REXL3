//! Single-operand (non-Dekker) HCG prefill pre-mix fidelity and interleaved ABAB timing against the Dekker hi+lo path.
//!
//! Shape: Qwen4-35B-A3B (`H = 2048, hc = 4, rank = 256`). A trunk pass runs 81 mixers (2 per layer over 40 layers plus
//! the head collapse), so timing is reported per mixer and per 81-mixer 1K-row chunk.
mod common;
use common::Rng;
use gb_cuda::{fn_mhc, hcx, DevBuf, Stream};
use gb_exl3::f16::f64_to_f16;

const H: usize = 2048;
const HC: usize = 4;
const R: usize = 256;
const EPS: f32 = 1e-6;
/// The trunk's mHC mixers: 2 a layer (attn + mlp) over 40 layers, plus the head collapse.
const MIXERS: f64 = 81.0;

fn gpu() -> Option<Stream> {
    if !gb_cuda::device_available() {
        eprintln!("not run: no CUDA device");
        return None;
    }
    gb_cuda::rt::init_context().ok()?;
    Stream::new().ok()
}

fn hf(x: f32) -> u16 {
    f64_to_f16(x as f64)
}

fn fill_half(rng: &mut Rng, n: usize) -> Vec<u16> {
    (0..n).map(|_| hf(rng.uniform(-1.5, 1.5))).collect()
}

fn f32_of_bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// cos / max |err| / relative L2 of `got` against `want` (both bf16 bit patterns, compared as f32).
fn metrics(got: &[u16], want: &[u16]) -> (f64, f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    let (mut max_err, mut num, mut den) = (0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let (a, b) = (f32_of_bf16(g) as f64, f32_of_bf16(w) as f64);
        dot += a * b;
        na += a * a;
        nb += b * b;
        let e = a - b;
        max_err = max_err.max(e.abs());
        num += e * e;
        den += b * b;
    }
    let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 0.0 };
    let rel_l2 = if den > 0.0 { (num / den).sqrt() } else { 0.0 };
    (cos, max_err, rel_l2)
}

struct WSet {
    dnw: DevBuf,
    ddown: DevBuf,
    dup: DevBuf,
    diw: DevBuf,
}

impl WSet {
    fn new(seed: u64) -> Self {
        let mut rng = Rng(seed);
        let nw = fill_half(&mut rng, HC * H);
        let down = fill_half(&mut rng, R * HC * H);
        let up = fill_half(&mut rng, HC * H * R);
        let iw = fill_half(&mut rng, HC * HC * H);
        let mut dnw = DevBuf::zeroed(HC * H * 2).unwrap();
        dnw.upload(&nw).unwrap();
        let mut ddown = DevBuf::zeroed(R * HC * H * 2).unwrap();
        ddown.upload(&down).unwrap();
        let mut dup = DevBuf::zeroed(HC * H * R * 2).unwrap();
        dup.upload(&up).unwrap();
        let mut diw = DevBuf::zeroed(HC * HC * H * 2).unwrap();
        diw.upload(&iw).unwrap();
        WSet { dnw, ddown, dup, diw }
    }

    fn mix(&self) -> fn_mhc::Mixer<'_> {
        fn_mhc::Mixer { norm: &self.dnw, down: &self.ddown, up: &self.dup, inject: Some(&self.diw) }
    }
}

struct Case {
    dx: DevBuf,
    y: DevBuf,
    ij: DevBuf,
    hcg_scratch: DevBuf,
}

impl Case {
    fn new(rows: usize, scale: f32, seed: u64) -> Self {
        let mut rng = Rng(seed);
        // Every stream gets distinct rows (stream index `s` enters both the offset and the ripple) so a stream-indexing
        // or slice-offset bug cannot hide behind identical copies.
        let mut x: Vec<f32> = Vec::with_capacity(rows * HC * H);
        for t in 0..rows {
            for s in 0..HC {
                let skew = (s as f32 - 1.5) * 0.25 * scale;
                for d in 0..H {
                    let ripple = ((t * 31 + s * 17 + d * 7) % 29) as f32 / 29.0 - 0.5;
                    x.push(rng.uniform(-scale, scale) + skew * ripple);
                }
            }
        }
        let mut dx = DevBuf::zeroed(rows * HC * H * 4).unwrap();
        dx.upload(&x).unwrap();
        Case {
            dx,
            y: DevBuf::zeroed(rows * H * 2).unwrap(),
            ij: DevBuf::zeroed(rows * HC * 4).unwrap(),
            hcg_scratch: DevBuf::zeroed(hcx::gemm_scratch_bytes(rows, H, HC, R)).unwrap(),
        }
    }
}

fn dl<T: Copy + Default>(b: &DevBuf, s: &Stream) -> Vec<T> {
    s.sync().unwrap();
    b.to_vec().unwrap()
}

fn hcg_fidelity(st: &Stream, rows: usize, scale: f32) -> ((f64, f64, f64), (f64, f64, f64)) {
    let w = WSet::new(0x0C_0000 + rows as u64);
    let c = Case::new(rows, scale, 0x0C_0000 + rows as u64);
    let mut yd = DevBuf::zeroed(rows * H * 2).unwrap();
    let mut yf = DevBuf::zeroed(rows * H * 2).unwrap();
    let mut idd = DevBuf::zeroed(rows * HC * 4).unwrap();
    let mut idf = DevBuf::zeroed(rows * HC * 4).unwrap();
    let mut sd = DevBuf::zeroed(hcx::gemm_scratch_bytes(rows, H, HC, R)).unwrap();
    let mut sf = DevBuf::zeroed(hcx::gemm_scratch_bytes(rows, H, HC, R)).unwrap();
    let mix = w.mix();
    hcx::pre_gemm(&c.dx, &mix, &mut yd, Some(&mut idd), &mut sd, H, HC, R, EPS, rows, st).unwrap();
    hcx::pre_gemm_fast(&c.dx, &mix, &mut yf, Some(&mut idf), &mut sf, H, HC, R, EPS, rows, st).unwrap();
    let a: Vec<u16> = dl(&yd, st);
    let b: Vec<u16> = dl(&yf, st);
    let ya = metrics(&b, &a);
    let ia: Vec<u32> = dl(&idd, st);
    let ib: Vec<u32> = dl(&idf, st);
    let ia16: Vec<u16> = ia.iter().map(|v| (v >> 16) as u16).collect();
    let ib16: Vec<u16> = ib.iter().map(|v| (v >> 16) as u16).collect();
    (ya, metrics(&ib16, &ia16))
}

// Serialize tests that toggle the process-global `gb_hcg_set_fast_mode` hook so parallel `cargo test` runs cannot
// interfere with each other.
static HOOK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct FastModeGuard {
    prev: i32,
    _lock: std::sync::MutexGuard<'static, ()>,
}
impl FastModeGuard {
    fn set(mode: i32) -> Self {
        let lock = HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = hcx::set_hcg_fast_mode(mode);
        Self { prev, _lock: lock }
    }
}
impl Drop for FastModeGuard {
    fn drop(&mut self) {
        hcx::set_hcg_fast_mode(self.prev);
    }
}

#[test]
fn hcg_fast_mode_hook_defaults_on() {
    let Some(_st) = gpu() else { return };
    let g0 = FastModeGuard::set(0);
    assert_eq!(g0.prev, 1, "single-operand HCG prefill is on by default");
    assert_eq!(hcx::hcg_fast_mode(), 0);
    drop(g0);
    assert_eq!(hcx::hcg_fast_mode(), 1, "guard restores the previous mode");
    let _g1 = FastModeGuard::set(1);
    assert_eq!(hcx::hcg_fast_mode(), 1);
}

#[test]
fn hcg_fast_numeric_fidelity_qwen4() {
    let Some(st) = gpu() else { return };
    // Odd tails around the 64-row GEMM tile and 512-row strip boundaries.
    for &rows in &[1usize, 3, 4, 7, 8, 511, 512, 513, 1024, 1025, 4096] {
        for &scale in &[1.0f32, 3.0e3] {
            let ((cos, max_err, rel_l2), (icos, imax, irel)) = hcg_fidelity(&st, rows, scale);
            println!(
                "[hcg_fast] rows={rows} stream_scale={scale:e} y: cos={cos:.9} max_err={max_err:.3e} rel_l2={rel_l2:.3e} | \
                 inj: cos={icos:.9} max_err={imax:.3e} rel_l2={irel:.3e}"
            );
            assert!(cos > 0.9999, "rows={rows} scale={scale}: y cosine {cos} below 0.9999");
            assert!(rel_l2 < 5e-3, "rows={rows} scale={scale}: y rel_l2 {rel_l2} above 5e-3");
            assert!(icos > 0.9999 && irel < 5e-3, "rows={rows} scale={scale}: inj fidelity {icos}/{irel}");
        }
    }
}

#[test]
fn hcg_fast_row_invariance_qwen4() {
    let Some(st) = gpu() else { return };
    let w = WSet::new(0x1A_0000);
    let rows = 1025usize;
    let c = Case::new(rows, 1.0, 0x1A_1111);
    let mix = w.mix();
    let mut y_full = DevBuf::zeroed(rows * H * 2).unwrap();
    let mut ij_full = DevBuf::zeroed(rows * HC * 4).unwrap();
    let mut s_full = DevBuf::zeroed(hcx::gemm_scratch_bytes(rows, H, HC, R)).unwrap();
    hcx::pre_gemm_fast(&c.dx, &mix, &mut y_full, Some(&mut ij_full), &mut s_full, H, HC, R, EPS, rows, &st).unwrap();
    let full_y: Vec<u16> = dl(&y_full, &st);
    let full_ij: Vec<u32> = dl(&ij_full, &st);
    let full_x: Vec<f32> = dl(&c.dx, &st);
    for &r in &[0usize, 1, 63, 64, 511, 512, 1024] {
        let mut dx1 = DevBuf::zeroed(HC * H * 4).unwrap();
        dx1.upload(&full_x[r * HC * H..(r + 1) * HC * H]).unwrap();
        let mut y1 = DevBuf::zeroed(H * 2).unwrap();
        let mut ij1 = DevBuf::zeroed(HC * 4).unwrap();
        let mut s1 = DevBuf::zeroed(hcx::gemm_scratch_bytes(1, H, HC, R)).unwrap();
        hcx::pre_gemm_fast(&dx1, &mix, &mut y1, Some(&mut ij1), &mut s1, H, HC, R, EPS, 1, &st).unwrap();
        let y1: Vec<u16> = dl(&y1, &st);
        let ij1: Vec<u32> = dl(&ij1, &st);
        assert_eq!(y1, full_y[r * H..(r + 1) * H], "row {r}: rows=1 y differs from rows={rows} slice");
        assert_eq!(ij1, full_ij[r * HC..(r + 1) * HC], "row {r}: rows=1 inj differs from rows={rows} slice");
    }
}

fn abab<F: FnMut(usize)>(rounds: usize, batch: usize, warm: usize, mut run: F) -> (f64, f64) {
    for _ in 0..warm {
        run(0);
        run(1);
    }
    let (mut ta, mut tb) = (Vec::new(), Vec::new());
    for _ in 0..rounds {
        for arm in [0usize, 1] {
            for _ in 0..batch {
                let t0 = std::time::Instant::now();
                run(arm);
                if arm == 0 {
                    ta.push(t0.elapsed().as_secs_f64() * 1e6);
                } else {
                    tb.push(t0.elapsed().as_secs_f64() * 1e6);
                }
            }
        }
    }
    ta.sort_by(|x, y| x.partial_cmp(y).unwrap());
    tb.sort_by(|x, y| x.partial_cmp(y).unwrap());
    (ta[ta.len() / 2], tb[tb.len() / 2])
}

#[test]
fn hcg_fast_abab_microbench_qwen4() {
    let Some(st) = gpu() else { return };
    const ROUNDS: usize = 8;
    const BATCH: usize = 3;
    const WARM: usize = 10;
    for &rows in &[1usize, 8, 512, 1024, 4096] {
        let w = WSet::new(0xBEEF_0000 + rows as u64);
        let mut c = Case::new(rows, 1.0, 0xBEEF_1111 + rows as u64);
        let mix = w.mix();
        let (usd, usf) = abab(ROUNDS, BATCH, WARM, |arm| {
            if arm == 0 {
                hcx::pre_gemm(&c.dx, &mix, &mut c.y, Some(&mut c.ij), &mut c.hcg_scratch, H, HC, R, EPS, rows, &st).unwrap();
            } else {
                hcx::pre_gemm_fast(&c.dx, &mix, &mut c.y, Some(&mut c.ij), &mut c.hcg_scratch, H, HC, R, EPS, rows, &st).unwrap();
            }
            st.sync().unwrap();
        });
        println!(
            "[hcg_fast_abab] rows={rows}: dekker {usd:.1} us ({:.3} ms/1K-rows, {:.1} ms/81-mixer 1K chunk) | single {usf:.1} \
             us ({:.3} ms/1K-rows) | saved {:.1} us ({:.3} ms/1K-rows, {:.1} ms/81-mixer 1K chunk), x{:.3}",
            usd * 1024.0 / rows as f64 / 1e3,
            usd * 1024.0 / rows as f64 * MIXERS / 1e3,
            usf * 1024.0 / rows as f64 / 1e3,
            usd - usf,
            (usd - usf) * 1024.0 / rows as f64 / 1e3,
            (usd - usf) * 1024.0 / rows as f64 * MIXERS / 1e3,
            usd / usf
        );
    }
}
