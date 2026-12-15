//! The DSpark drafter's split-context block attention (`dspark_block_attn_split`) against the one-warp scan (`dspark_block_attn`) on
//! random paged contexts: full attention and the 1,024 window over the SWA ring, contexts across split edges (0, 1, 511, 512, 513,
//! 3,000, 40,000), unpaged pages, a slot past the pool, 1 and 8 block rows. The two fold the same keys in another order, so the outputs
//! agree to bf16 rounding, in both split forms (key per lane, the default, and key by key) (checked: max abs difference <= 2e-2 and mean <= 2e-3 on unit-scale values), not bit for bit; the drafter's
//! output moves only proposals, never a committed token. Also times both at 40,000 keys.
//!
//!     cargo test -p gb-cuda --release --test inkling2_dspark_attn -- --nocapture
#![cfg(not(gb_no_cuda))]

use gb_cuda::inkling2_loop::{
    dspark_block_attn, dspark_block_attn_split, dspark_split_bytes, set_dspark_split_form, PAGE_TOKENS,
};
use gb_cuda::{device_available, DevBuf, Stream};

const HD: usize = 128;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|_| (((self.next() * scale).to_bits()) >> 16) as u16).collect()
    }
}
fn f(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[allow(clippy::too_many_arguments)]
fn case(ctx: usize, rows: usize, window: usize, ring: usize, slot: usize, hole: bool, seed: u64, time: bool) {
    let (heads, kvh, n_slots) = (24usize, 8usize, 2usize);
    let st = Stream::new().unwrap();
    let mut rng = Lcg(seed);
    let span = if ring > 0 { ring } else { ctx.max(1) };
    let max_pages = span.div_ceil(PAGE_TOKENS).max(1);
    let pool_pages = n_slots * max_pages;
    // slot s's page i is pool page s * max_pages + (max_pages - 1 - i) (reversed, so paging matters); one page unpaged when `hole`
    let mut bt = vec![-1i32; n_slots * max_pages];
    for s in 0..n_slots {
        for i in 0..max_pages {
            bt[s * max_pages + i] = (s * max_pages + (max_pages - 1 - i)) as i32;
        }
    }
    if hole && max_pages > 2 {
        bt[slot.min(n_slots - 1) * max_pages + 1] = -1;
    }
    let kc = rng.bf16s(pool_pages * PAGE_TOKENS * kvh * HD, 1.0);
    let vc = rng.bf16s(pool_pages * PAGE_TOKENS * kvh * HD, 1.0);
    let q = rng.bf16s(rows * heads * HD, 8.0); // peaked scores: the context keys dominate, not a near-uniform mean
    let kb = rng.bf16s(rows * kvh * HD, 1.0);
    let vb = rng.bf16s(rows * kvh * HD, 1.0);
    let d = |v: &[u16]| DevBuf::from_slice(v).unwrap();
    let (qd, kbd, vbd, kcd, vcd) = (d(&q), d(&kb), d(&vb), d(&kc), d(&vc));
    let btd = DevBuf::from_slice(&bt).unwrap();
    let mut oa = DevBuf::alloc(rows * heads * HD * 2).unwrap();
    let mut ob = DevBuf::alloc(rows * heads * HD * 2).unwrap();
    let mut part = DevBuf::alloc(dspark_split_bytes(heads, rows, ctx.max(1))).unwrap();
    let run_a = |o: &mut DevBuf| {
        dspark_block_attn(
            &qd, &kbd, &vbd, &kcd, &vcd, &btd, o, slot, ctx, rows, heads, kvh, window, ring, max_pages, n_slots, &st,
        )
        .unwrap()
    };
    let run_b = |o: &mut DevBuf, p: &mut DevBuf| {
        dspark_block_attn_split(
            &qd, &kbd, &vbd, &kcd, &vcd, &btd, o, p, slot, ctx, rows, heads, kvh, window, ring, max_pages, n_slots, &st,
        )
        .unwrap()
    };
    run_a(&mut oa);
    run_b(&mut ob, &mut part);
    st.sync().unwrap();
    let mut a = vec![0u16; rows * heads * HD];
    let mut b = a.clone();
    oa.download(&mut a).unwrap();
    ob.download(&mut b).unwrap();
    let diffs: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| (f(x) - f(y)).abs()).collect();
    let max = diffs.iter().cloned().fold(0.0f32, f32::max);
    let mean = diffs.iter().sum::<f32>() / diffs.len() as f32;
    assert!(a.iter().all(|&x| f(x).is_finite()) && b.iter().all(|&x| f(x).is_finite()), "non-finite output");
    let amax = a.iter().map(|&x| f(x).abs()).fold(0.0f32, f32::max);
    eprintln!("ctx={ctx} rows={rows} window={window} ring={ring} slot={slot} hole={hole}: max |diff| {max:.2e} mean {mean:.2e} (max |out| {amax:.2e})");
    assert!(
        max <= 2e-2 && mean <= 2e-3,
        "ctx={ctx} rows={rows} window={window}: split differs from the scan (max {max}, mean {mean})"
    );
    if time {
        let t = |which: bool, o: &mut DevBuf, p: &mut DevBuf| {
            for _ in 0..2 {
                if which {
                    run_b(o, p)
                } else {
                    run_a(o)
                }
            }
            st.sync().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..10 {
                if which {
                    run_b(o, p)
                } else {
                    run_a(o)
                }
            }
            st.sync().unwrap();
            t0.elapsed().as_secs_f64() * 1e3 / 10.0
        };
        let ta = t(false, &mut oa, &mut part);
        let tb = t(true, &mut ob, &mut part);
        eprintln!("time ctx={ctx} rows={rows}: scan {ta:.3} ms, split {tb:.3} ms");
    }
}

#[test]
fn the_split_drafter_attention_matches_the_scan_to_rounding() {
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    for form in [1u8, 2] {
        set_dspark_split_form(form).unwrap();
        eprintln!("== split form {form}");
        let mut seed = 11;
        for &ctx in &[0usize, 1, 511, 512, 513, 3000] {
            for &rows in &[1usize, 8] {
                seed += 1;
                case(ctx, rows, 0, 0, 0, false, seed, false);
                // the drafter's sliding layers: window 1024 over the ring of the SWA pool (positions mod the ring)
                case(ctx, rows, 1024, 1280, 1, false, seed + 100, false);
            }
        }
        case(3000, 8, 0, 0, 1, true, 7, false); // an unpaged page
        case(3000, 8, 0, 0, 5, false, 8, false); // a slot past the pool reads no context
        case(40_000, 8, 0, 0, 1, false, 9, true);
        case(40_000, 8, 1024, 1280, 1, false, 10, false);
    }
}
