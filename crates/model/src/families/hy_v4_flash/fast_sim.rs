//! Equivalence checks for the decode fast paths (test only; `#[cfg(test)]` in `mod.rs`).
//!
//! CPU ports, in each kernel's own order of operations, of the paths that replace legacy kernels:
//! - the two-stage top-k (`hy4_topk_stage1_kernel`, `hy4_topk_stage2_kernel`) against the legacy `hy4_topk_kernel`;
//! - the two-stage iHC (`hy4_ihc_part_kernel`, `hy4_ihc_apply_kernel`) against `hy4_ihc_kernel`, and the multi-block
//!   accumulate (`hy4_ihc_accum_fast_kernel`) against `hy4_ihc_accum_kernel`;
//! - the block-parallel warp-ballot top-511 emission (`hy4_idx_top511_radix_kernel`) against its serial loops.
//!
//! These prove the algorithms, not the device code: the CUDA sources run only on a GB10 with CUDA enabled.
//!
//! The ports keep the kernels' index loops (`for t in 0..256 { arr[t] ... }`) on purpose, so each step reads like its CUDA
//! line; the iterator form would obscure the thread and slice indexing being checked.
#![allow(clippy::needless_range_loop)]

use super::alloc::{
    fast_decode_scratch_bytes, topk_fast_fits, DECODE_MOE_ROWS, IHC_PART_BYTES, IHC_PART_STRIDE, IHC_SLICES, TOPK_PART_BYTES,
    TOPK_SLICES,
};

/// Deterministic xorshift64* generator, so every case is reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Uniform in [-1, 1).
    fn sym(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    /// Logit-like draw: a sum of three uniforms, so exact ties are rare but possible.
    fn logit(&mut self) -> f32 {
        (self.sym() + self.sym() + self.sym()) * 4.0
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Two-stage top-k
// ---------------------------------------------------------------------------------------------------------------------

const NEG_INF: f32 = f32::NEG_INFINITY;

/// `hy4_topk_beats`: value descending, then the lane rank ascending, then `id` ascending. An id below 0 is an empty slot.
/// The lane rank is the 8-bit reversal of `id mod 256`: the legacy tree is a tournament that keeps the left subtree's
/// winner on equal values, so exact ties go to the lane with the smallest reversed index (lanes 0, 128, 64, 192, ...).
/// Matching that order keeps the two-stage result identical to legacy, ties included.
fn beats(v: f32, i: i64, bv: f32, bi: i64) -> bool {
    if i < 0 {
        return false;
    }
    if bi < 0 {
        return true;
    }
    if v != bv {
        return v > bv;
    }
    let (ri, rb) = (bitrev8(i), bitrev8(bi));
    if ri != rb {
        return ri < rb;
    }
    i < bi
}

/// The lane rank of an id: its position in the legacy tree's left-to-right order (8-bit reversal of `id mod 256`).
fn bitrev8(i: i64) -> u8 {
    ((i & 255) as u8).reverse_bits()
}

/// The legacy single-block kernel `hy4_topk_kernel`: 256 lanes, `count` passes, a tree that keeps the left lane on equal
/// values, and a `used` set of earlier picks.
fn legacy_topk(row: &[f32], count: usize) -> (Vec<i64>, Vec<f32>) {
    let vocab = row.len();
    let mut used = vec![false; vocab];
    let (mut ids, mut vals) = (Vec::with_capacity(count), Vec::with_capacity(count));
    for _ in 0..count {
        let mut sval = [NEG_INF; 256];
        let mut sid = [-1i64; 256];
        for tid in 0..256 {
            let (mut bestv, mut besti) = (NEG_INF, -1i64);
            let mut j = tid;
            while j < vocab {
                let v = row[j];
                if !used[j] && (besti < 0 || v > bestv) {
                    besti = j as i64;
                    bestv = v;
                }
                j += 256;
            }
            sval[tid] = bestv;
            sid[tid] = besti;
        }
        let mut stride = 128;
        while stride > 0 {
            for tid in 0..stride {
                if sval[tid + stride] > sval[tid] {
                    sval[tid] = sval[tid + stride];
                    sid[tid] = sid[tid + stride];
                }
            }
            stride >>= 1;
        }
        ids.push(sid[0]);
        vals.push(sval[0]);
        if sid[0] >= 0 {
            used[sid[0] as usize] = true;
        }
    }
    (ids, vals)
}

/// The two-stage path: `hy4_topk_stage1_kernel` (per slice) and `hy4_topk_stage2_kernel` (merge of the slice candidates).
fn two_stage_topk(row: &[f32], count: usize) -> (Vec<i64>, Vec<f32>) {
    let vocab = row.len();
    let chunk = vocab.div_ceil(TOPK_SLICES);
    // part[slice][k]: the slice's k-th best (value, id), empty slots as (-inf, -1).
    let mut part_v = vec![[NEG_INF; 64]; TOPK_SLICES];
    let mut part_i = vec![[-1i64; 64]; TOPK_SLICES];
    for slice in 0..TOPK_SLICES {
        let lo = slice * chunk;
        let n = vocab.saturating_sub(lo).min(chunk);
        let mut taken = vec![false; n];
        for k in 0..count {
            let (mut bv, mut bi) = (NEG_INF, -1i64);
            for j in 0..n {
                if taken[j] {
                    continue;
                }
                let v = row[lo + j];
                if beats(v, (lo + j) as i64, bv, bi) {
                    bv = v;
                    bi = (lo + j) as i64;
                }
            }
            part_v[slice][k] = if bi >= 0 { bv } else { NEG_INF };
            part_i[slice][k] = bi;
            if bi >= 0 {
                taken[bi as usize - lo] = true;
            }
        }
    }
    // Stage 2: candidate t = slice * count + k.
    let ncand = TOPK_SLICES * count;
    let cval: Vec<f32> = (0..ncand).map(|t| part_v[t / count][t % count]).collect();
    let cid: Vec<i64> = (0..ncand).map(|t| part_i[t / count][t % count]).collect();
    let mut taken = vec![false; ncand];
    let (mut ids, mut vals) = (vec![-1i64; count], vec![NEG_INF; count]);
    for k in 0..count {
        let (mut bv, mut bi, mut bt) = (NEG_INF, -1i64, usize::MAX);
        for t in 0..ncand {
            if taken[t] {
                continue;
            }
            if beats(cval[t], cid[t], bv, bi) {
                bv = cval[t];
                bi = cid[t];
                bt = t;
            }
        }
        ids[k] = bi;
        vals[k] = if bi >= 0 { bv } else { NEG_INF };
        if bt != usize::MAX {
            taken[bt] = true;
        }
    }
    (ids, vals)
}

/// Exact equality of ids and of value bit patterns (so -inf and -0.0 compare as the kernel writes them).
fn same_topk(a: &(Vec<i64>, Vec<f32>), b: &(Vec<i64>, Vec<f32>)) -> bool {
    a.0 == b.0 && a.1.len() == b.1.len() && a.1.iter().zip(&b.1).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn logit_row(rng: &mut Rng, vocab: usize) -> Vec<f32> {
    (0..vocab).map(|_| rng.logit()).collect()
}

#[test]
fn two_stage_topk_equals_legacy_on_the_hy4_vocab() {
    let mut rng = Rng::new(0x5EED_0001);
    let vocab = 120_832; // HY4 vocab: 64 slices of 1888
    for count in [1usize, 2, 8, 64] {
        for _ in 0..3 {
            let row = logit_row(&mut rng, vocab);
            assert!(same_topk(&two_stage_topk(&row, count), &legacy_topk(&row, count)), "count {count}");
        }
    }
}

#[test]
fn two_stage_topk_equals_legacy_under_heavy_exact_ties() {
    let mut rng = Rng::new(0x5EED_0002);
    for vocab in [4_099usize, 1_000, 257] {
        let row: Vec<f32> = (0..vocab).map(|_| [0.0f32, -0.0, 0.5, 1.0][rng.below(4)]).collect();
        for count in [1usize, 5, 33, 64] {
            assert!(same_topk(&two_stage_topk(&row, count), &legacy_topk(&row, count)), "vocab {vocab} count {count}");
        }
    }
}

#[test]
fn legacy_topk_breaks_exact_ties_by_the_tree_order() {
    // Every logit ties. The legacy tree keeps the left subtree's winner, so the lanes are taken in bit-reversed order of
    // id mod 256: lane 0 (ids 0, 256), then lane 128 (128, 384), then lane 64 (64, 320), ...
    let row = vec![1.25f32; 512];
    let (ids, _) = legacy_topk(&row, 6);
    assert_eq!(ids, vec![0, 256, 128, 384, 64, 320]);
    assert!(same_topk(&two_stage_topk(&row, 6), &legacy_topk(&row, 6)));
    let flat = vec![0.5f32; 3000];
    assert!(same_topk(&two_stage_topk(&flat, 64), &legacy_topk(&flat, 64)));
}

#[test]
fn two_stage_topk_pads_missing_candidates_like_legacy() {
    let row = [0.3f32, 2.0, -1.0, 0.3, 9.5];
    let legacy = legacy_topk(&row, 8);
    assert_eq!(legacy.0, vec![4, 1, 0, 3, 2, -1, -1, -1]);
    assert!(same_topk(&two_stage_topk(&row, 8), &legacy));
}

#[test]
fn two_stage_topk_matches_legacy_on_short_slices_and_the_slice_budget() {
    let mut rng = Rng::new(0x5EED_0003);
    // 100 ids: slices 50..64 are empty. 131_072 ids: every slice holds exactly the 2048 shared-memory entries.
    for vocab in [100usize, 131_072] {
        let row = logit_row(&mut rng, vocab);
        let count = if vocab == 100 { 64 } else { 4 };
        assert!(same_topk(&two_stage_topk(&row, count), &legacy_topk(&row, count)), "vocab {vocab}");
    }
}

#[test]
fn topk_fast_gate_follows_the_kernel_bounds() {
    assert!(topk_fast_fits(1, 120_832, 64));
    assert!(topk_fast_fits(DECODE_MOE_ROWS, 131_072, 1));
    assert!(!topk_fast_fits(DECODE_MOE_ROWS + 1, 120_832, 8), "more rows than the part buffers hold");
    assert!(!topk_fast_fits(0, 120_832, 8));
    assert!(!topk_fast_fits(1, 131_073, 8), "a slice above 2048 ids does not fit shared memory");
    assert!(!topk_fast_fits(1, 0, 8));
    assert!(!topk_fast_fits(1, 120_832, 0));
    assert!(!topk_fast_fits(1, 120_832, 65), "candidate counts above 64 use the legacy kernel");
    assert!(!topk_fast_fits(1, 16_383, 8), "D1: below 64 x 256 a -inf tie pads differently from legacy");
    assert!(topk_fast_fits(1, 16_384, 64), "D1: the floor is inclusive");
}

#[test]
fn fast_decode_scratch_matches_the_kernel_buffer_sizes() {
    assert_eq!(TOPK_PART_BYTES, 16 * 64 * 64 * 4);
    assert_eq!(TOPK_PART_BYTES, 256 * 1024);
    assert_eq!(IHC_PART_BYTES, 16 * 32 * 16 * 4);
    assert_eq!(IHC_PART_BYTES, 32 * 1024);
    assert_eq!(fast_decode_scratch_bytes(), 2 * TOPK_PART_BYTES + IHC_PART_BYTES);
}

// ---------------------------------------------------------------------------------------------------------------------
// Multi-SM iHC
// ---------------------------------------------------------------------------------------------------------------------

const RMS_EPS: f32 = 1e-5;
const HC_EPS: f32 = 1e-6;

/// One warp's shuffle-down tree (offsets 16, 8, 4, 2, 1). Lane 0 is the sum in the kernel's association order.
fn warp_tree(lanes: &[f32; 32]) -> f32 {
    let mut v = *lanes;
    for d in [16usize, 8, 4, 2, 1] {
        let old = v;
        for l in 0..32 {
            let other = if l + d < 32 { old[l + d] } else { old[l] };
            v[l] = old[l] + other;
        }
    }
    v[0]
}

/// A 256-thread block sum, as the legacy kernel reduces it: a warp tree per warp, then the eight warp sums in a tree.
fn block_sum_256(partials: &[f32; 256]) -> f32 {
    let mut red = [0.0f32; 32];
    for (w, slot) in red.iter_mut().take(8).enumerate() {
        let mut lanes = [0.0f32; 32];
        lanes.copy_from_slice(&partials[32 * w..32 * w + 32]);
        *slot = warp_tree(&lanes);
    }
    warp_tree(&red)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

struct IhcCase {
    hidden: usize,
    rows: usize,
    x: Vec<f32>,
    fnw: Vec<f32>,
    base: [f32; 8],
    scale: [f32; 2],
    norm: Vec<f32>,
}

impl IhcCase {
    fn random(rng: &mut Rng, hidden: usize, rows: usize) -> Self {
        let hs = 4 * hidden;
        Self {
            hidden,
            rows,
            x: (0..rows * hs).map(|_| rng.sym() * 2.0).collect(),
            fnw: (0..8 * hs).map(|_| rng.sym() / (hs as f32).sqrt()).collect(),
            base: core::array::from_fn(|_| rng.sym() * 0.5),
            scale: [1.0, 0.8],
            norm: (0..hidden).map(|_| 0.5 + rng.unit()).collect(),
        }
    }
}

/// Partial sums of the legacy kernel for one row: ms and the eight dots, one 256-thread block over the whole stream vector.
fn legacy_sums(case: &IhcCase, row: usize) -> [f32; 9] {
    let hs = 4 * case.hidden;
    let xr = &case.x[row * hs..(row + 1) * hs];
    let mut pms = [0.0f32; 256];
    let mut pdd = [[0.0f32; 256]; 8];
    for t in 0..256 {
        let mut i = t;
        while i < hs {
            let xv = xr[i];
            pms[t] = xv.mul_add(xv, pms[t]);
            for c in 0..8 {
                pdd[c][t] = case.fnw[c * hs + i].mul_add(xv, pdd[c][t]);
            }
            i += 256;
        }
    }
    let mut tot = [0.0f32; 9];
    tot[0] = block_sum_256(&pms);
    for c in 0..8 {
        tot[1 + c] = block_sum_256(&pdd[c]);
    }
    tot
}

/// Partial sums of the two-stage path for one row: stage 1 per stream slice (warp trees, then the eight warps summed in
/// order), then stage 2 sums the 32 slices in order.
fn fast_sums(case: &IhcCase, row: usize) -> [f32; 9] {
    let hs = 4 * case.hidden;
    let xr = &case.x[row * hs..(row + 1) * hs];
    let mut tot = [0.0f32; 9];
    for slice in 0..IHC_SLICES {
        let lo = hs * slice / IHC_SLICES;
        let hi = hs * (slice + 1) / IHC_SLICES;
        let mut pacc = [[0.0f32; 256]; 9];
        for t in 0..256 {
            let mut i = lo + t;
            while i < hi {
                let xv = xr[i];
                pacc[0][t] = xv.mul_add(xv, pacc[0][t]);
                for c in 0..8 {
                    pacc[1 + c][t] = case.fnw[c * hs + i].mul_add(xv, pacc[1 + c][t]);
                }
                i += 256;
            }
        }
        let mut part = [0.0f32; 9];
        for (k, p) in part.iter_mut().enumerate() {
            let mut v = 0.0f32;
            for w in 0..8 {
                let mut lanes = [0.0f32; 32];
                lanes.copy_from_slice(&pacc[k][32 * w..32 * w + 32]);
                v += warp_tree(&lanes);
            }
            *p = v;
        }
        for (t, p) in tot.iter_mut().zip(part) {
            *t += p;
        }
    }
    tot
}

/// `hy4_ihc_kernel` after its reductions: the mixes, the post values and the normalised y of one row, from the sums.
fn ihc_apply(case: &IhcCase, row: usize, sums: &[f32; 9]) -> ([f32; 4], Vec<f32>) {
    let hidden = case.hidden;
    let hs = 4 * hidden;
    let xr = &case.x[row * hs..(row + 1) * hs];
    let rs = 1.0 / (sums[0] / hs as f32 + RMS_EPS).sqrt();
    let (s0, s1) = (case.scale[0], case.scale[1]);
    let mut pre = [0.0f32; 4];
    let mut post = [0.0f32; 4];
    for c in 0..4 {
        let a = sums[1 + c] * rs * s0 + case.base[c];
        let b = sums[5 + c] * rs * s1 + case.base[4 + c];
        pre[c] = sigmoid(a) + HC_EPS;
        post[c] = 2.0 * sigmoid(b) + HC_EPS;
    }
    let mix = |i: usize| {
        let mut a = 0.0f32;
        for c in 0..4 {
            a = pre[c].mul_add(xr[c * hidden + i], a);
        }
        a
    };
    let mut pms2 = [0.0f32; 256];
    for t in 0..256 {
        let mut i = t;
        while i < hidden {
            let a = mix(i);
            pms2[t] += a * a;
            i += 256;
        }
    }
    let rs2 = 1.0 / (block_sum_256(&pms2) / hidden as f32 + 1e-5).sqrt();
    let out = (0..hidden).map(|i| mix(i) * rs2 * case.norm[i]).collect();
    (post, out)
}

#[test]
fn ihc_two_stage_matches_legacy_within_1e6() {
    let mut rng = Rng::new(0x5EED_0004);
    // 3072 is the HY4 hidden size (24 x 128 threads in the accumulate); 1000 gives uneven stream slices.
    for hidden in [3_072usize, 1_000] {
        let case = IhcCase::random(&mut rng, hidden, 3);
        for row in 0..case.rows {
            let (post_l, out_l) = ihc_apply(&case, row, &legacy_sums(&case, row));
            let (post_f, out_f) = ihc_apply(&case, row, &fast_sums(&case, row));
            let mut worst_post = 0.0f32;
            for c in 0..4 {
                worst_post = worst_post.max((post_f[c] - post_l[c]).abs());
            }
            let mut worst_out = 0.0f32;
            for i in 0..hidden {
                let scale = out_l[i].abs().max(1.0);
                worst_out = worst_out.max((out_f[i] - out_l[i]).abs() / scale);
            }
            assert!(worst_post <= 1e-6, "hidden {hidden} row {row}: post differs by {worst_post}");
            assert!(worst_out <= 1e-6, "hidden {hidden} row {row}: normalised y differs by {worst_out} (relative)");
        }
    }
}

#[test]
fn ihc_stream_slices_cover_every_element_exactly_once() {
    for hidden in [3_072usize, 1_000, 7] {
        let hs = 4 * hidden;
        let mut seen = vec![0u32; hs];
        for slice in 0..IHC_SLICES {
            for i in hs * slice / IHC_SLICES..hs * (slice + 1) / IHC_SLICES {
                seen[i] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "hidden {hidden}: a stream element is missed or counted twice");
    }
    assert_eq!(IHC_PART_STRIDE, 16);
}

#[test]
fn ihc_accumulate_grid_is_bit_identical_to_legacy() {
    let mut rng = Rng::new(0x5EED_0005);
    for hidden in [3_072usize, 1_000] {
        let rows = 3;
        let mut x_legacy: Vec<f32> = (0..rows * 4 * hidden).map(|_| rng.sym()).collect();
        let y: Vec<f32> = (0..rows * hidden).map(|_| rng.sym() * 3.0).collect();
        let post: Vec<f32> = (0..rows * 4).map(|_| 0.1 + rng.unit()).collect();
        let mut x_fast = x_legacy.clone();

        // Legacy: one element per thread, grid-stride over the 4 * hidden outputs of a row.
        for idx in 0..rows * 4 * hidden {
            let r = idx / (4 * hidden);
            let c = (idx / hidden) % 4;
            let i = idx % hidden;
            let at = (r * 4 + c) * hidden + i;
            x_legacy[at] = post[r * 4 + c].mul_add(y[r * hidden + i], x_legacy[at]);
        }

        // Fast: grid (24, rows) x 128 threads; each thread walks its elements with a grid stride; per element, the same fmaf.
        let mut visits = vec![0u32; rows * 4 * hidden];
        for r in 0..rows {
            for b in 0..24 {
                for t in 0..128 {
                    let mut i = b * 128 + t;
                    while i < hidden {
                        for c in 0..4 {
                            let at = (r * 4 + c) * hidden + i;
                            x_fast[at] = post[r * 4 + c].mul_add(y[r * hidden + i], x_fast[at]);
                            visits[at] += 1;
                        }
                        i += 24 * 128;
                    }
                }
            }
        }
        assert!(visits.iter().all(|&n| n == 1), "hidden {hidden}: an element is missed or updated twice");
        assert!(
            x_legacy.iter().zip(&x_fast).all(|(a, b)| a.to_bits() == b.to_bits()),
            "hidden {hidden}: accumulate is not bit-identical"
        );
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Block-parallel warp-ballot top-511 emission
// ---------------------------------------------------------------------------------------------------------------------

const ROW_STRIDE: usize = 2_176;
const SENTINEL: i32 = -7;

/// `c3_key` of the kernel: a monotone unsigned key for every f32 (negative values flip all bits).
fn c3_key(v: f32) -> u32 {
    let u = v.to_bits();
    if u & 0x8000_0000 != 0 {
        !u
    } else {
        u | 0x8000_0000
    }
}

/// The radix select of `hy4_idx_top511_radix_kernel`: the key of ascending rank `groups - 511`, found 8 bits at a time.
fn radix_threshold(scores: &[f32], groups: usize) -> u32 {
    let mut rem = groups as i64 - 511;
    let mut prefix: u32 = 0;
    for pass in 0..4u32 {
        let shift = 24 - pass * 8;
        let mask: u32 = if shift == 24 { 0 } else { 0xFFFF_FFFFu32 << (shift + 8) };
        let mut hist = [0i64; 256];
        for &s in &scores[..groups] {
            let key = c3_key(s);
            if key & mask != prefix {
                continue;
            }
            hist[((key >> shift) & 0xFF) as usize] += 1;
        }
        let (mut cum, mut ch, mut cb) = (0i64, -1i64, 0i64);
        for (b, &h) in hist.iter().enumerate() {
            if cum + h > rem {
                ch = b as i64;
                cb = cum;
                break;
            }
            cum += h;
        }
        assert!(ch >= 0, "radix select found no bin");
        rem -= cb;
        prefix |= (ch as u32) << shift;
    }
    prefix
}

/// The serial emission the kernel replaced: the tail, then the gt groups in ascending g, then the eq groups in ascending g,
/// each group's four members, capped at 511 groups and 2048 entries. Returns the row and the count.
fn serial_emit(scores: &[f32], p: usize) -> (Vec<i32>, i32) {
    let member = p & 3;
    let groups = p / 4;
    let thresh = radix_threshold(scores, groups);
    let mut row = vec![SENTINEL; ROW_STRIDE];
    let mut sh_count = 0usize;
    for j in (0..=member).rev() {
        row[sh_count] = (p - j) as i32;
        sh_count += 1;
    }
    let mut groups_sel = 0usize;
    for g in 0..groups {
        if groups_sel >= 511 {
            break;
        }
        if c3_key(scores[g]) <= thresh {
            continue;
        }
        groups_sel += 1;
        for j in 0..4 {
            if sh_count < 2048 {
                row[sh_count] = (g * 4 + j) as i32;
                sh_count += 1;
            }
        }
    }
    // The eq pass continues the same `groups_sel` (one counter for both passes, as in the kernel).
    for g in 0..groups {
        if groups_sel >= 511 {
            break;
        }
        if c3_key(scores[g]) != thresh {
            continue;
        }
        groups_sel += 1;
        for j in 0..4 {
            if sh_count < 2048 {
                row[sh_count] = (g * 4 + j) as i32;
                sh_count += 1;
            }
        }
    }
    (row, sh_count as i32)
}

fn emit_group(row: &mut [i32], at: usize, g: usize) {
    for j in 0..4 {
        if at + j < 2048 {
            row[at + j] = (g * 4 + j) as i32;
        }
    }
}

/// The block-parallel emission of the new kernel, one 256-thread block: per 256-group chunk, the warp ballots of the gt and
/// eq flags, the popc of the lanes below, the eight warp totals prefix-summed, and a write at the global slot. Four-chunk
/// score prefetch in the kernel does not change any value, so the port omits it.
fn ballot_emit(scores: &[f32], p: usize) -> (Vec<i32>, i32) {
    let member = p & 3;
    let groups = p / 4;
    let thresh = radix_threshold(scores, groups);
    let mut row = vec![SENTINEL; ROW_STRIDE];
    for tid in 0..256 {
        if tid <= member {
            row[tid] = (p - member + tid) as i32;
        }
    }
    let (mut total_gt, mut total_eq) = (0usize, 0usize);
    for &s in &scores[..groups] {
        let key = c3_key(s);
        total_gt += (key > thresh) as usize;
        total_eq += (key == thresh) as usize;
    }
    let n_gt = total_gt.min(511);
    let n_eq = 511 - n_gt;
    let base = member + 1;
    let (mut run_gt, mut run_eq) = (0usize, 0usize);
    for chunk in 0..groups.div_ceil(256) {
        let mut f_gt = [false; 256];
        let mut f_eq = [false; 256];
        for tid in 0..256 {
            let g = chunk * 256 + tid;
            if g < groups {
                let key = c3_key(scores[g]);
                f_gt[tid] = key > thresh;
                f_eq[tid] = key == thresh;
            }
        }
        let mut m_gt = [0u32; 8];
        let mut m_eq = [0u32; 8];
        for tid in 0..256 {
            if f_gt[tid] {
                m_gt[tid / 32] |= 1u32 << (tid % 32);
            }
            if f_eq[tid] {
                m_eq[tid / 32] |= 1u32 << (tid % 32);
            }
        }
        let wc_gt: [usize; 8] = core::array::from_fn(|w| m_gt[w].count_ones() as usize);
        let wc_eq: [usize; 8] = core::array::from_fn(|w| m_eq[w].count_ones() as usize);
        let (t_gt, t_eq): (usize, usize) = (wc_gt.iter().sum(), wc_eq.iter().sum());
        for tid in 0..256 {
            let (w, lane) = (tid / 32, tid % 32);
            let g = chunk * 256 + tid;
            let below = (1u32 << lane) - 1;
            if f_gt[tid] {
                let slot = run_gt + wc_gt[..w].iter().sum::<usize>() + (m_gt[w] & below).count_ones() as usize;
                if slot < n_gt {
                    emit_group(&mut row, base + 4 * slot, g);
                }
            }
            if f_eq[tid] {
                let slot = run_eq + wc_eq[..w].iter().sum::<usize>() + (m_eq[w] & below).count_ones() as usize;
                if slot < n_eq {
                    emit_group(&mut row, base + 4 * (n_gt + slot), g);
                }
            }
        }
        run_gt += t_gt;
        run_eq += t_eq;
    }
    let sel = n_gt + total_eq.min(n_eq);
    (row, (base + 4 * sel).min(2048) as i32)
}

fn assert_emission_matches(scores: &[f32], p: usize, what: &str) {
    let (serial_row, serial_count) = serial_emit(scores, p);
    let (ballot_row, ballot_count) = ballot_emit(scores, p);
    assert_eq!(ballot_count, serial_count, "{what}: p {p} count");
    assert_eq!(ballot_row, serial_row, "{what}: p {p} indices");
}

#[test]
fn radix_threshold_is_the_boundary_rank_key() {
    let mut rng = Rng::new(0x5EED_0006);
    for groups in [512usize, 513, 1_000, 4_097] {
        let scores: Vec<f32> = (0..groups).map(|_| rng.logit()).collect();
        let mut keys: Vec<u32> = scores.iter().map(|&s| c3_key(s)).collect();
        keys.sort_unstable();
        assert_eq!(radix_threshold(&scores, groups), keys[groups - 511], "groups {groups}");
    }
}

#[test]
fn ballot_emission_matches_serial_emission_on_random_scores() {
    let mut rng = Rng::new(0x5EED_0007);
    for p in [2_048usize, 2_049, 2_050, 2_051, 2_052, 2_053, 2_100, 3_000, 4_099, 65_535, 100_003] {
        let groups = p / 4;
        let scores: Vec<f32> = (0..groups).map(|_| rng.logit()).collect();
        assert_emission_matches(&scores, p, "random");
    }
}

#[test]
fn ballot_emission_all_ties_takes_the_lowest_groups() {
    for p in [2_048usize, 2_051, 4_096 + 3, 262_144, 262_147] {
        let groups = p / 4;
        assert_emission_matches(&vec![0.25f32; groups], p, "all ties");
        assert_emission_matches(&vec![-1.5f32; groups], p, "all ties, negative");
    }
    // Every score tied, member 3, so the tail is 4 entries and the 511 groups are exactly the first 511 in ascending g:
    // 4 + 511 * 4 = 2048 entries.
    let (row, count) = ballot_emit(&vec![0.25f32; 1_000], 4_003);
    assert_eq!(count, 2_048);
    assert_eq!(&row[0..4], &[4_000, 4_001, 4_002, 4_003]);
    assert_eq!(row[4], 0);
    assert_eq!(row[7], 3);
    assert_eq!(row[2_047], 2_043, "group 510 is the last one taken");
}

#[test]
fn ballot_emission_handles_quantized_scores_with_many_ties() {
    let mut rng = Rng::new(0x5EED_0008);
    for p in [2_048usize, 4_099, 20_003, 262_144, 262_147] {
        let groups = p / 4;
        // Four levels, including -0.0 and +0.0, so the boundary key falls inside a large tie.
        let levels = [-0.0f32, 0.0, 1.0, -2.5];
        let scores: Vec<f32> = (0..groups).map(|_| levels[rng.below(4)]).collect();
        assert_emission_matches(&scores, p, "quantized");
    }
}

#[test]
fn ballot_emission_at_65536_groups_matches_serial() {
    let mut rng = Rng::new(0x5EED_0009);
    let p = 262_147; // 65_536 groups (262_147 / 4), member 3: tail of 4, then 511 * 4 group entries = 2048
    let groups = p / 4;
    let random: Vec<f32> = (0..groups).map(|_| rng.logit()).collect();
    assert_emission_matches(&random, p, "65536 groups");
    let (row, count) = ballot_emit(&random, p);
    assert_eq!(count, 2_048);
    assert_eq!(row.len(), ROW_STRIDE);
    // Within each class the groups ascend, and each group's four members ascend, so the selection is two ascending runs
    // (gt, then eq): at most one descent between them.
    let entries = &row[4..2_048];
    let descents = entries.windows(2).filter(|w| w[1] < w[0]).count();
    assert!(descents <= 1, "{descents} descents: the selection is not two ascending runs");
}

#[test]
fn ballot_emission_small_and_boundary_groups_match_serial() {
    let mut rng = Rng::new(0x5EED_000A);
    // Exactly 510, 511 and 512 groups above the boundary: the gt count hits the cap, the eq class is empty or partial.
    for groups in [512usize, 513, 514, 1_024] {
        let p = groups * 4;
        let scores: Vec<f32> = (0..groups).map(|g| if g % 2 == 0 { 1.0 } else { rng.logit() * 0.01 }).collect();
        assert_emission_matches(&scores, p, "boundary");
    }
}
