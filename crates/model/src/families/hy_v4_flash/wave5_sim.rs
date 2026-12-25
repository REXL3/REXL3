//! Test-only CPU model of `hy4_mla_swa_flash_wmma_kernel` (wave 5, `crates/cuda/csrc/hy4_mla_fast.cu`).
//!
//! Same contract as the SWA flash kernel it sits beside (`mla_sim::flash_f32`): 16 heads per block, 16-key tiles, fp16 hi/lo
//! Q and P, fp16 K/V with saturation, fp32 softmax and O with the sink in the denominator, and the F1 ring read at
//! `keypos % ring_stride`. The layout changes, the math does not:
//! * 8 warps split the 36 k-steps of S (warps 0..3 take 5, warps 4..7 take 4). Each warp keeps its own partial, and the
//!   partials are summed in warp order (the legacy kernel used 4 warps of 9).
//! * The softmax is fused: the lane for (head, key) sums the partials, masks, and reduces max and sum over the 16 lanes of
//!   its head with an xor butterfly (offsets 8, 4, 2, 1), as `__shfl_xor_sync` does.
//! * O stays in registers and is rescaled every tile. The GPU skips the rescale when every scale is exactly 1, which
//!   changes no bits, so the model always rescales.
//!
//! The model proves the algorithm, the indexing, the masks and the rounding budget. It does not reproduce the GPU's bits and
//! does not run the CUDA code.

use super::mla_sim::{
    assert_within_one_fp16_ulp_at_scale, bf16_bits, bf16_to_f32, f16r, flash_f32, mma16, poison_unreferenced, reference_f64,
    rope_query_f32, rope_tables, sat_h, sinks_mixed, split, Case, Rng,
};

/// Static shared memory of `hy4_mla_swa_flash_wmma_kernel` in bytes: sK 18432 | sPart 8192 | sPh 512 | sPl 512 | sM, sL, sSc 192.
pub const SMEM_BYTES: usize = 16 * 576 * 2 + 8 * 256 * 4 + 2 * 16 * 16 * 2 + 3 * 16 * 4;

/// The k-steps of S owned by warp `w`, as `(first, count)` (`hy4_swa_kb`, `hy4_swa_kn`). Warps 0..3 take 5, warps 4..7 take 4.
pub fn kstep_range(w: usize) -> (usize, usize) {
    if w < 4 {
        (5 * w, 5)
    } else {
        (20 + 4 * (w - 4), 4)
    }
}

/// Reduce 16 lanes with the xor butterfly of `__shfl_xor_sync` (offsets 8, 4, 2, 1). Every lane ends with the same value.
fn butterfly16(v: &[f32; 16], op: impl Fn(f32, f32) -> f32) -> f32 {
    let mut x = *v;
    for off in [8usize, 4, 2, 1] {
        let mut y = [0f32; 16];
        for j in 0..16 {
            y[j] = op(x[j], x[j ^ off]);
        }
        x = y;
    }
    x[0]
}

/// `hy4_mla_swa_flash_wmma_kernel` on the CPU, for every row and 16-head group. Values before the fp16 store; pos < 0 rows are 0.
pub fn flash_wmma_f32(c: &Case) -> Vec<f32> {
    assert_eq!(c.heads % 16, 0, "the kernel runs whole 16-head groups");
    let mut out = vec![0f32; c.rows * c.heads * 512];
    for r in 0..c.rows {
        if c.pos[r] < 0 {
            continue;
        }
        for h0 in (0..c.heads).step_by(16) {
            wmma_block(c, r, h0, &mut out);
        }
    }
    out
}

#[allow(clippy::needless_range_loop)]
fn wmma_block(c: &Case, r: usize, h0: usize, out: &mut [f32]) {
    let p = c.pos[r] as usize;
    let s = c.slot_of[r];
    // Q: this block's [ql | rope] for 16 heads, split into fp16 hi and lo (the warps' register fragments).
    let mut qh = vec![[0f32; 576]; 16];
    let mut qlo = vec![[0f32; 576]; 16];
    for hh in 0..16 {
        let base = r * c.heads + h0 + hh;
        for d in 0..512 {
            let (hi, lo) = split(c.ql[base * 512 + d]);
            qh[hh][d] = hi;
            qlo[hh][d] = lo;
        }
        let qr = rope_query_f32(c, base, p);
        for d in 0..64 {
            let (hi, lo) = split(qr[d]);
            qh[hh][512 + d] = hi;
            qlo[hh][512 + d] = lo;
        }
    }
    // The window [lo..p]: causal, at most `window` keys, walked in 16-key tiles.
    let lo = (p + 1).saturating_sub(c.window);
    let nkeys = p - lo + 1;
    let ntiles = nkeys.div_ceil(16);
    let mut m = [-1e30f32; 16];
    let mut l = [0f32; 16];
    let mut o = vec![[0f32; 512]; 16];
    for t in 0..ntiles {
        // (a) stage: bf16 -> fp16 with saturation. Keys past p are zero. F1: the ring is read at keypos % ring.
        let mut sk = vec![[0f32; 576]; 16];
        for j in 0..16 {
            if t * 16 + j < nkeys {
                let keypos = lo + t * 16 + j;
                let at = (s * c.ring + keypos % c.ring) * 576;
                for d in 0..576 {
                    sk[j][d] = sat_h(bf16_to_f32(c.kv[at + d]));
                }
            }
        }
        // (b) S partials, one per warp, each over that warp's k-steps: hi MMA then lo MMA per k-step.
        let mut part = vec![[[0f32; 16]; 16]; 8];
        for w in 0..8 {
            let (kb, kn) = kstep_range(w);
            for i in 0..kn {
                let kk = (kb + i) * 16;
                for hh in 0..16 {
                    for j in 0..16 {
                        let acc = mma16(part[w][hh][j], &qh[hh][kk..kk + 16], &sk[j][kk..kk + 16]);
                        part[w][hh][j] = mma16(acc, &qlo[hh][kk..kk + 16], &sk[j][kk..kk + 16]);
                    }
                }
            }
        }
        // (c+d) fused: sum the partials in warp order, scale, mask, reduce max and sum over the head's 16 lanes, P = exp(S - max).
        let mut pv = [[0f32; 16]; 16];
        let mut scale = [0f32; 16];
        for hh in 0..16 {
            let mut sc = [0f32; 16];
            for j in 0..16 {
                let mut v = part[0][hh][j];
                for w in 1..8 {
                    v += part[w][hh][j];
                }
                sc[j] = if t * 16 + j < nkeys { v * 0.0625 } else { -1e30 };
            }
            let tmax = butterfly16(&sc, f32::max);
            let mold = m[hh];
            let mnew = mold.max(tmax);
            let mut pe = [0f32; 16];
            for j in 0..16 {
                pe[j] = if t * 16 + j < nkeys { (sc[j] - mnew).exp() } else { 0.0 };
            }
            let lsum = butterfly16(&pe, |a, b| a + b);
            scale[hh] = (mold - mnew).exp();
            m[hh] = mnew;
            l[hh] = l[hh] * scale[hh] + lsum;
            pv[hh] = pe;
        }
        // (e) O = O * scale + P V, with P split hi + lo, over the tile's 512 latent columns.
        let mut ph = [[0f32; 16]; 16];
        let mut pl = [[0f32; 16]; 16];
        for hh in 0..16 {
            for j in 0..16 {
                let (hi, lo) = split(pv[hh][j]);
                ph[hh][j] = hi;
                pl[hh][j] = lo;
            }
        }
        for hh in 0..16 {
            for cc in 0..512 {
                let mut vcol = [0f32; 16];
                for j in 0..16 {
                    vcol[j] = sk[j][cc];
                }
                let acc = mma16(o[hh][cc] * scale[hh], &ph[hh], &vcol);
                o[hh][cc] = mma16(acc, &pl[hh], &vcol);
            }
        }
    }
    // Finalise: the sink joins the denominator; ov = O * wsc / max(gnorm, 1e-30).
    for hh in 0..16 {
        let sink = c.sinks[h0 + hh];
        let gm = sink.max(m[hh]);
        let wsc = if l[hh] > 0.0 { (m[hh] - gm).exp() } else { 0.0 };
        let gnorm = (sink - gm).exp() + l[hh] * wsc;
        let factor = wsc / gnorm.max(1e-30);
        let base = r * c.heads + h0 + hh;
        for cc in 0..512 {
            out[base * 512 + cc] = o[hh][cc] * factor;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A random case. `rows` are (slot, position) pairs. The ring holds `ring` keys per slot, read at `keypos % ring`.
    fn make_case(
        seed: u64,
        heads: usize,
        window: usize,
        ring: usize,
        rows: &[(usize, i32)],
        sinks: Vec<f32>,
        slots: usize,
    ) -> Case {
        let mut g = Rng(seed | 1);
        let cap = rows.iter().map(|&(_, p)| p.max(0) as usize + 1).max().unwrap_or(1);
        let (cs, sn) = rope_tables(cap);
        let q = (0..rows.len() * heads * 256).map(|_| f16r(2.0 * g.uniform())).collect();
        let ql = (0..rows.len() * heads * 512).map(|_| 2.0 * g.uniform()).collect();
        let kv = (0..slots * ring * 576).map(|_| bf16_bits(4.0 * g.uniform())).collect();
        Case {
            rows: rows.len(),
            heads,
            window,
            ring,
            slots,
            q,
            ql,
            sinks,
            cs,
            sn,
            slot_of: rows.iter().map(|&(s, _)| s).collect(),
            pos: rows.iter().map(|&(_, p)| p).collect(),
            kv,
        }
    }

    /// Checks the model against the f64 reference: absolute error (max_abs_err) below 1e-3, the fp32 values within 1e-5 of each
    /// row's largest exact value, and every stored fp16 value within one fp16 ULP at that scale. Returns max_abs_err.
    fn check_wmma(c: &Case, what: &str) -> f64 {
        let got = flash_wmma_f32(c);
        let exact = reference_f64(c);
        let mut max_abs = 0f64;
        for r in 0..c.rows {
            for h in 0..c.heads {
                let base = (r * c.heads + h) * 512;
                let scale = exact[base..base + 512].iter().fold(1e-3f64, |m, x| m.max(x.abs()));
                for cc in 0..512 {
                    let e = exact[base + cc];
                    let g = got[base + cc] as f64;
                    max_abs = max_abs.max((g - e).abs());
                    assert!((g - e).abs() <= 1e-5 * scale, "{what}: row {r} head {h} col {cc}: {g} vs exact {e}");
                    assert_within_one_fp16_ulp_at_scale(f16r(got[base + cc]), e, scale, what);
                }
            }
        }
        assert!(max_abs < 1e-3, "{what}: max_abs_err {max_abs:e} is not below 1e-3");
        eprintln!("{what}: max_abs_err {max_abs:.3e}");
        max_abs
    }

    #[test]
    fn smem_fits_the_48_kib_static_limit_and_three_blocks_per_sm() {
        assert_eq!(SMEM_BYTES, 27_840, "keep the layout comment in hy4_mla_fast.cu in sync");
        assert!(SMEM_BYTES <= 48 * 1024);
        // sm_120/121: 100 KiB of shared memory per SM, 1 KiB reserved per block. Blocks that fit by smem alone:
        assert_eq!((100 * 1024) / (SMEM_BYTES + 1024), 3);
    }

    #[test]
    fn warp_kstep_partition_covers_the_36_ksteps_exactly_once() {
        let mut seen = [0u32; 36];
        for w in 0..8 {
            let (kb, kn) = kstep_range(w);
            for i in 0..kn {
                seen[kb + i] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "every k-step of the 576-deep S must be owned by one warp");
    }

    #[test]
    fn wmma_flash_matches_the_f64_reference_for_rows_16_17_and_128() {
        // Full 512-key windows with the production ring (1024 = swa_ring_stride(512)). 1010..1026 wrap at 1024.
        let r16: Vec<(usize, i32)> = (505..=520).map(|p| (0usize, p)).collect();
        check_wmma(&make_case(11, 16, 512, 1024, &r16, sinks_mixed(16), 1), "rows 16");
        let r17: Vec<(usize, i32)> = (1010..=1026).map(|p| (0usize, p)).collect();
        let c17 = make_case(12, 16, 512, 1024, &r17, sinks_mixed(16), 1);
        check_wmma(&c17, "rows 17");
        // Against the legacy 94 KB kernel model: the same math, so the two agree far below the reference tolerance.
        let (new, old) = (flash_wmma_f32(&c17), flash_f32(&c17));
        let worst = new.iter().zip(&old).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 1e-4, "wmma vs legacy flash model: {worst:e}");
        let r128: Vec<(usize, i32)> = (1000..=1127).map(|p| (0usize, p)).collect();
        check_wmma(&make_case(13, 16, 512, 1024, &r128, sinks_mixed(16), 1), "rows 128");
    }

    #[test]
    fn wmma_flash_f1_ring_wrap_at_positions_505_to_530_and_1018_to_1030() {
        // Each batch uses a ring of at least window + rows (the F1 rule), so no live key is overwritten within a batch.
        // Batch 505..=520 with ring 528: no key reaches the ring end.
        let a: Vec<(usize, i32)> = (505..=520).map(|p| (0usize, p)).collect();
        check_wmma(&make_case(21, 16, 512, 528, &a, sinks_mixed(16), 1), "pos 505..520, ring 528");
        // Batch 515..=530 with ring 528: keys 528..530 wrap onto slots 0..2, which no window in this batch still needs.
        let b: Vec<(usize, i32)> = (515..=530).map(|p| (0usize, p)).collect();
        check_wmma(&make_case(22, 16, 512, 528, &b, sinks_mixed(16), 1), "pos 515..530, ring 528 (wraps)");
        // Batch 1018..=1030: keys 1024..1030 wrap with the production ring 1024, and every key past 524 wraps with ring 525.
        let c: Vec<(usize, i32)> = (1018..=1030).map(|p| (0usize, p)).collect();
        check_wmma(&make_case(23, 16, 512, 1024, &c, sinks_mixed(16), 1), "pos 1018..1030, ring 1024");
        check_wmma(&make_case(24, 16, 512, 525, &c, sinks_mixed(16), 1), "pos 1018..1030, ring 525");
    }

    #[test]
    fn wmma_flash_pos_zero_and_negative_rows() {
        let rows = [(0usize, 0i32), (0, -1), (0, 1), (0, 0)];
        let c = make_case(31, 16, 512, 1024, &rows, sinks_mixed(16), 1);
        let got = flash_wmma_f32(&c);
        assert!(got[16 * 512..2 * 16 * 512].iter().all(|&x| x == 0.0), "pos < 0 stores zeros");
        check_wmma(&c, "pos 0 and pos < 0");
    }

    #[test]
    fn wmma_flash_sinks_dominating_negligible_and_mixed() {
        let rows = [(0usize, 300i32), (0, 700)];
        let mut c = make_case(41, 16, 512, 1024, &rows, vec![60.0; 16], 1);
        let absorbed = flash_wmma_f32(&c);
        assert!(absorbed.iter().all(|x| x.abs() < 1e-9), "a sink 50+ above every score takes the whole mass");
        c.sinks = vec![-1e9; 16];
        check_wmma(&c, "negligible sink equals no sink");
        c.sinks = sinks_mixed(16);
        check_wmma(&c, "mixed sinks");
    }

    #[test]
    fn wmma_flash_never_reads_masked_or_expired_ring_entries() {
        let rows = [(0usize, 5i32), (0, 6), (0, 1200), (0, 1023)];
        let clean = make_case(51, 16, 512, 1024, &rows, sinks_mixed(16), 1);
        let mut poisoned = clean.clone();
        poison_unreferenced(&mut poisoned);
        assert!(poisoned.kv.contains(&0x7FC0), "the test must actually poison something");
        let a = flash_wmma_f32(&clean);
        let b = flash_wmma_f32(&poisoned);
        assert!(b.iter().all(|x| x.is_finite()), "a masked or expired NaN reached the output");
        assert!(a == b, "masked or expired ring entries changed the output");
    }

    #[test]
    fn wmma_flash_arbitrary_window_2048_and_64() {
        // Window 2048 with the minimum ring for 4 rows (2052): keys past 2051 wrap onto slots 0.. .
        let w2048: Vec<(usize, i32)> = (2550..=2553).map(|p| (0usize, p)).collect();
        check_wmma(&make_case(61, 16, 2048, 2052, &w2048, sinks_mixed(16), 1), "window 2048, ring 2052");
        // Window 64 with ring 80 (64 + 16 rows).
        let w64: Vec<(usize, i32)> = (70..=85).map(|p| (0usize, p)).collect();
        check_wmma(&make_case(62, 16, 64, 80, &w64, sinks_mixed(16), 1), "window 64, ring 80");
    }
}
