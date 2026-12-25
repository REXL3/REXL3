//! Test-only CPU model of the wave-4 HY4 kernels (`#[cfg(test)]` in `mod.rs`).
//!
//! Each model follows its kernel's tiling, staging, rounding and reduction order, so the algorithm, its indexing and its
//! rounding budget can be checked without a GPU:
//! * `hy4_idx_score_tc_kernel` (`hy4_indexer_fast.cu`): 8 rows per block, 32-group pool tiles staged once, q split into bf16
//!   hi + lo, 16x16x16 products with fp32 accumulation. Checked against an f64 reference of the legacy score, including the
//!   top-511 boundary.
//! * `hy4_mla_sparse_flash_kernel` + `hy4_mla_sparse_merge_kernel` (`hy4_mla_fast.cu`): 16-head groups, 16-key tiles, fp16 keys
//!   dequantised from the q4 nibbles, fp16 hi/lo Q and P, online softmax with the sink, optional key splits merged afterwards.
//!   Checked against an f64 reference of `hy4_mla_attn_kernel`, and each split count against the single split.
//! * `hy4_idx_proj_split_kernel` + `hy4_idx_proj_finish_kernel` (`hy4_indexer_fast.cu`): checked bit for bit against the
//!   single-block `hy4_idx_proj_norm_kernel`.
//!
//! The model does not reproduce tensor-core internal summation order, so it proves the algorithm, the indexing and the
//! rounding budget, not the GPU's bits. It does not run the CUDA code.

use gb_exl3::f16::{f16_to_f64, f64_to_f16};

const HEADS: usize = 16;
const DIM: usize = 128;
const LATENT: usize = 512;
const ROPE: usize = 64;
const KEY_BYTES: usize = 400;
const TILE: usize = 16;
/// The legacy weight scale, `0.0220970869f` in `hy4_idx_score_kernel`.
const SCORE_SCALE: f32 = 0.0220970869;

/// `__float2half_rn` followed by `__half2float`.
fn fp16(x: f32) -> f32 {
    f16_to_f64(f64_to_f16(x as f64)) as f32
}

/// `hy4_flash_sat_h`: clamp to the fp16 range, then round.
fn sat_fp16(x: f32) -> f32 {
    fp16(x.clamp(-65504.0, 65504.0))
}

/// `hy4_flash_split`: hi = fp16(clamp(v)), lo = fp16(clamp(v) - hi).
fn split_fp16(v: f32) -> (f32, f32) {
    let c = v.clamp(-65504.0, 65504.0);
    let hi = fp16(c);
    (hi, fp16(c - hi))
}

/// `__float2bfloat16_rn` followed by `__bfloat162float` (round to nearest, ties to even).
fn bf16(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(b.wrapping_add(0x7FFF + ((b >> 16) & 1)) & 0xFFFF_0000)
}

/// `hy_wsum`: `x += __shfl_down_sync(x, d)` for d = 16, 8, 4, 2, 1. A source past lane 31 returns the caller's own value.
/// Lane 0 holds the total.
fn warp_sum(lanes: &[f32; 32]) -> f32 {
    let mut v = *lanes;
    for d in [16usize, 8, 4, 2, 1] {
        let mut nv = [0f32; 32];
        for l in 0..32 {
            let other = if l + d < 32 { v[l + d] } else { v[l] };
            nv[l] = v[l] + other;
        }
        v = nv;
    }
    v[0]
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
    /// Standard normal (Box-Muller).
    fn normal(&mut self) -> f32 {
        let u1 = self.unit().max(1e-7);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

// ============================================================== (a) tensor-core indexer score

/// Head weights as `hy4_idx_score_tc_kernel` forms them: per head, a lane-strided fmaf over `hidden`, then the warp tree.
fn tc_weights(x: &[f32], hw: &[f32], hidden: usize) -> [f32; HEADS] {
    let mut w = [0f32; HEADS];
    for (h, out) in w.iter_mut().enumerate() {
        let mut lanes = [0f32; 32];
        for (lane, slot) in lanes.iter_mut().enumerate() {
            let mut acc = 0f32;
            let mut j = lane;
            while j < hidden {
                acc = x[j].mul_add(hw[h * hidden + j], acc);
                j += 32;
            }
            *slot = acc;
        }
        *out = warp_sum(&lanes) * SCORE_SCALE;
    }
    w
}

/// Scores of one row as the TC kernel computes them. `q` is idx_q ([16][128], ReLU already applied), `pool` is the slot's
/// bf16-exact pool ([max_groups][128]). Each 32-group tile is staged as the block does (groups past the allocation read zero).
/// Per k-step the warp runs {q_hi, q_lo} x {groups 0..15, 16..31} as 16x16x16 products into fp32 accumulators, and lane = group
/// sums the heads in order with the row's weights.
fn tc_row_scores(q: &[f32], pool: &[f32], max_groups: usize, groups: usize, w: &[f32; HEADS]) -> Vec<f32> {
    let mut out = vec![0f32; groups];
    for t in 0..groups.div_ceil(32) {
        let g0 = t * 32;
        let mut s_pool = vec![0f32; 32 * DIM];
        for n in 0..32 {
            let g = g0 + n;
            if g < max_groups {
                s_pool[n * DIM..(n + 1) * DIM].copy_from_slice(&pool[g * DIM..(g + 1) * DIM]);
            }
        }
        let mut acc = [[0f32; 32]; HEADS];
        for ks in 0..DIM / 16 {
            let mut hi = [[0f32; 16]; HEADS];
            let mut lo = [[0f32; 16]; HEADS];
            for h in 0..HEADS {
                for k in 0..16 {
                    let v = q[h * DIM + ks * 16 + k];
                    hi[h][k] = bf16(v);
                    lo[h][k] = bf16(v - hi[h][k]);
                }
            }
            for part in [&hi, &lo] {
                for h in 0..HEADS {
                    for n in 0..32 {
                        let mut dot = 0f32;
                        for k in 0..16 {
                            dot += part[h][k] * s_pool[n * DIM + ks * 16 + k];
                        }
                        acc[h][n] += dot;
                    }
                }
            }
        }
        for n in 0..32 {
            let g = g0 + n;
            if g < groups {
                let mut total = 0f32;
                for h in 0..HEADS {
                    total += w[h] * acc[h][n];
                }
                out[g] = total;
            }
        }
    }
    out
}

/// f64 reference of the legacy score (`hy4_idx_score_kernel`, ReLU already applied to q).
fn ref_row_scores(q: &[f32], pool: &[f32], groups: usize, x: &[f32], hw: &[f32], hidden: usize) -> Vec<f64> {
    let mut w = [0f64; HEADS];
    for (h, out) in w.iter_mut().enumerate() {
        let mut a = 0f64;
        for j in 0..hidden {
            a += x[j] as f64 * hw[h * hidden + j] as f64;
        }
        *out = a * SCORE_SCALE as f64;
    }
    (0..groups)
        .map(|g| {
            let mut total = 0f64;
            for h in 0..HEADS {
                let mut dot = 0f64;
                for c in 0..DIM {
                    dot += q[h * DIM + c] as f64 * pool[g * DIM + c] as f64;
                }
                total += w[h] * dot;
            }
            total
        })
        .collect()
}

/// Indices of the `k` largest values, descending.
fn top_set(scores: &[f64], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
    idx.truncate(k);
    idx
}

#[test]
fn tc_score_matches_the_legacy_score_and_its_top_511_up_to_rounding() {
    let hidden = 3072;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // Row counts 16, 17, 64, 512 and group counts 512, 1024, 4097 all appear. Positions give rows with differing group
    // counts and rows below the p >= 2048 cut.
    for &(rows, groups) in &[(16usize, 512usize), (16, 1024), (17, 4097), (64, 512), (512, 1024), (512, 4097)] {
        let max_groups = groups + 1;
        let cap = 4 * max_groups;
        let pool: Vec<f32> = (0..max_groups * DIM).map(|_| bf16(rng.normal() * 0.5)).collect();
        let hw: Vec<f32> = (0..HEADS * hidden).map(|_| fp16(rng.normal() * 0.05)).collect();
        let x: Vec<f32> = (0..rows * hidden).map(|_| fp16(rng.normal())).collect();
        let q: Vec<f32> = (0..rows * HEADS * DIM).map(|_| (rng.normal()).max(0.0)).collect();
        let pos: Vec<usize> = (0..rows).map(|r| 4 * (groups - r % 2) + r % 4).collect();
        let active: Vec<usize> = (0..rows).filter(|&r| pos[r] >= 2048 && pos[r] < cap).collect();
        assert!(!active.is_empty(), "rows={rows} groups={groups}: no active row sampled");
        // Sample the first, middle and last active rows: the block-shared pool tile is exercised on each.
        let mut sample = vec![active[0], active[active.len() / 2], active[active.len() - 1]];
        sample.dedup();
        for &r in &sample {
            let groups_r = pos[r] / 4;
            let qr = &q[r * HEADS * DIM..(r + 1) * HEADS * DIM];
            let xr = &x[r * hidden..(r + 1) * hidden];
            let w = tc_weights(xr, &hw, hidden);
            let emul = tc_row_scores(qr, &pool, max_groups, groups_r, &w);
            let reference = ref_row_scores(qr, &pool, groups_r, xr, &hw, hidden);
            let scale = reference.iter().fold(0f64, |m, v| m.max(v.abs()));
            let worst = (0..groups_r).map(|g| (emul[g] as f64 - reference[g]).abs()).fold(0f64, f64::max);
            let rel = worst / scale;
            eprintln!("tc score rows={rows} groups={groups} row={r} groups_r={groups_r}: max abs err {worst:.3e}, rel {rel:.3e}");
            assert!(rel < 1e-4, "rows={rows} groups={groups} row={r}: relative error {rel:e} above 1e-4");

            // Top-511 selection. Any group the two rankings disagree on must sit within the emulation error of the boundary.
            if groups_r > 511 {
                let emul64: Vec<f64> = emul.iter().map(|&v| v as f64).collect();
                let top_ref = top_set(&reference, 511);
                let top_emul = top_set(&emul64, 511);
                let boundary = reference[*top_ref.last().unwrap()];
                let ref_set: std::collections::BTreeSet<usize> = top_ref.iter().copied().collect();
                let emul_set: std::collections::BTreeSet<usize> = top_emul.iter().copied().collect();
                for &g in ref_set.symmetric_difference(&emul_set) {
                    assert!(
                        (reference[g] - boundary).abs() <= 2.0 * worst + 1e-12,
                        "row {r}: group {g} flips selection at score {} (boundary {boundary})",
                        reference[g]
                    );
                }
                eprintln!("  top-511 mismatches: {}", ref_set.symmetric_difference(&emul_set).count());
            }
        }
    }
}

// ============================================================== (b) shared-q4 sparse flash MLA

/// Random q4 cache for one slot: 400-byte keys, 256 bytes of nibble pairs, 8 fp16 scales (positive), 64 fp16 rope values.
fn random_q4(rng: &mut Rng, cap: usize) -> Vec<u8> {
    let mut b = vec![0u8; cap * KEY_BYTES];
    for k in 0..cap {
        let base = k * KEY_BYTES;
        for i in 0..256 {
            b[base + i] = rng.next_u64() as u8;
        }
        for s in 0..8 {
            let bits = f64_to_f16(rng.uniform(0.02, 0.2) as f64).to_le_bytes();
            b[base + 256 + 2 * s..base + 258 + 2 * s].copy_from_slice(&bits);
        }
        for m in 0..ROPE {
            let bits = f64_to_f16(rng.normal() as f64).to_le_bytes();
            b[base + 272 + 2 * m..base + 274 + 2 * m].copy_from_slice(&bits);
        }
    }
    b
}

fn half_at(b: &[u8], at: usize) -> f32 {
    f16_to_f64(u16::from_le_bytes([b[at], b[at + 1]])) as f32
}

/// The 576 values the kernel stages for a key: latent nib * scale (saturated to fp16) and the rope values as they are.
fn stage_key(row: &[u8]) -> [f32; LATENT + ROPE] {
    let mut k = [0f32; LATENT + ROPE];
    for ch in 0..64 {
        let nw = u32::from_le_bytes([row[ch * 4], row[ch * 4 + 1], row[ch * 4 + 2], row[ch * 4 + 3]]);
        let sc = half_at(row, 256 + (ch >> 3) * 2);
        for e in 0..8 {
            let mut nib = ((nw >> (4 * e)) & 15) as i32;
            if nib >= 8 {
                nib -= 16;
            }
            k[ch * 8 + e] = sat_fp16(nib as f32 * sc);
        }
    }
    for m in 0..ROPE {
        k[LATENT + m] = half_at(row, 272 + 2 * m);
    }
    k
}

/// The exact dequantised key (f64), for the reference.
fn exact_key(row: &[u8]) -> (Vec<f64>, Vec<f64>) {
    let mut latent = vec![0f64; LATENT];
    for ch in 0..64 {
        let nw = u32::from_le_bytes([row[ch * 4], row[ch * 4 + 1], row[ch * 4 + 2], row[ch * 4 + 3]]);
        let sc = half_at(row, 256 + (ch >> 3) * 2) as f64;
        for e in 0..8 {
            let mut nib = ((nw >> (4 * e)) & 15) as i32;
            if nib >= 8 {
                nib -= 16;
            }
            latent[ch * 8 + e] = nib as f64 * sc;
        }
    }
    let rope = (0..ROPE).map(|m| half_at(row, 272 + 2 * m) as f64).collect();
    (latent, rope)
}

/// Unnormalised state of one key split: O [16][512], running max m and sum l per head.
struct Partial {
    o: Vec<[f32; LATENT]>,
    m: [f32; HEADS],
    l: [f32; HEADS],
}

/// One split of `hy4_mla_sparse_flash_kernel` over tiles `[t_begin, t_end)` of the `nkeys` keys (`key_at` gives the staged key
/// of a position). `ql` is [16][512] fp32, `qr` is [16][64] fp32 after RoPE. Scores come from four warp partials over nine
/// k-steps each, summed as ((p0 + p1) + p2) + p3, and each k-step runs as a hi and a lo product.
fn flash_split(ql: &[f32], qr: &[f32], keys: &[[f32; LATENT + ROPE]], nkeys: usize, t_begin: usize, t_end: usize) -> Partial {
    let mut qh = vec![[0f32; LATENT + ROPE]; HEADS];
    let mut qlo = vec![[0f32; LATENT + ROPE]; HEADS];
    for h in 0..HEADS {
        for c in 0..LATENT {
            let (hi, lo) = split_fp16(ql[h * LATENT + c]);
            qh[h][c] = hi;
            qlo[h][c] = lo;
        }
        for m in 0..ROPE {
            let (hi, lo) = split_fp16(qr[h * ROPE + m]);
            qh[h][LATENT + m] = hi;
            qlo[h][LATENT + m] = lo;
        }
    }
    let key_at = |pos: usize| -> [f32; LATENT + ROPE] {
        if pos < nkeys {
            keys[pos]
        } else {
            [0f32; LATENT + ROPE]
        }
    };
    let mut o = vec![[0f32; LATENT]; HEADS];
    let mut m = [-1e30f32; HEADS];
    let mut l = [0f32; HEADS];
    for t in t_begin..t_end {
        let tile: Vec<[f32; LATENT + ROPE]> = (0..TILE).map(|j| key_at(t * TILE + j)).collect();
        let mut part = [[[0f32; TILE]; HEADS]; 4];
        for (w, pw) in part.iter_mut().enumerate() {
            for kt in 9 * w..9 * w + 9 {
                for h in 0..HEADS {
                    for j in 0..TILE {
                        for a in [&qh[h], &qlo[h]] {
                            let mut dot = 0f32;
                            for k in 0..16 {
                                let c = kt * 16 + k;
                                dot += a[c] * tile[j][c];
                            }
                            pw[h][j] += dot;
                        }
                    }
                }
            }
        }
        let mut s = [[0f32; TILE]; HEADS];
        for h in 0..HEADS {
            for j in 0..TILE {
                let v = ((part[0][h][j] + part[1][h][j]) + part[2][h][j]) + part[3][h][j];
                s[h][j] = if t * TILE + j < nkeys { v * 0.0625 } else { -1e30 };
            }
        }
        let mut scale_h = [0f32; HEADS];
        let mut p_val = [[0f32; TILE]; HEADS];
        for h in 0..HEADS {
            let tmax = s[h].iter().fold(-1e30f32, |a, &b| a.max(b));
            let mnew = m[h].max(tmax);
            let scale = (m[h] - mnew).exp();
            let mut lsum = 0f32;
            for j in 0..TILE {
                let pv = if t * TILE + j < nkeys { (s[h][j] - mnew).exp() } else { 0.0 };
                p_val[h][j] = pv;
                lsum += pv;
            }
            m[h] = mnew;
            l[h] = l[h] * scale + lsum;
            scale_h[h] = scale;
        }
        for h in 0..HEADS {
            let mut ph = [0f32; TILE];
            let mut pl = [0f32; TILE];
            for j in 0..TILE {
                let (hi, lo) = split_fp16(p_val[h][j]);
                ph[j] = hi;
                pl[j] = lo;
            }
            for c in 0..LATENT {
                let mut acc = o[h][c] * scale_h[h];
                let mut d_hi = 0f32;
                let mut d_lo = 0f32;
                for j in 0..TILE {
                    d_hi += ph[j] * tile[j][c];
                    d_lo += pl[j] * tile[j][c];
                }
                acc += d_hi;
                acc += d_lo;
                o[h][c] = acc;
            }
        }
    }
    Partial { o, m, l }
}

/// Single-split finalisation (`nsplit == 1`): the sink joins the denominator, ov = O * ws / max(gnorm, 1e-30), per head.
/// Returns f32 before the fp16 output rounding, like `merge`.
fn finish_single(p: &Partial, sinks: &[f32]) -> Vec<f32> {
    let mut ov = vec![0f32; HEADS * LATENT];
    for h in 0..HEADS {
        let gm = sinks[h].max(p.m[h]);
        let wsc = if p.l[h] > 0.0 { (p.m[h] - gm).exp() } else { 0.0 };
        let gnorm = (sinks[h] - gm).exp() + p.l[h] * wsc;
        let scale = wsc / gnorm.max(1e-30);
        for c in 0..LATENT {
            ov[h * LATENT + c] = p.o[h][c] * scale;
        }
    }
    ov
}

/// `hy4_mla_sparse_merge_kernel`: combine the splits of one head, with the sink in the denominator (pre-rounding f32).
fn merge(parts: &[Partial], sinks: &[f32]) -> Vec<f32> {
    let mut ov = vec![0f32; HEADS * LATENT];
    for h in 0..HEADS {
        let mut mx = sinks[h];
        for p in parts {
            mx = mx.max(p.m[h]);
        }
        let mut gnorm = (sinks[h] - mx).exp();
        let ws: Vec<f32> = parts.iter().map(|p| if p.l[h] > 0.0 { (p.m[h] - mx).exp() } else { 0.0 }).collect();
        for (p, &w) in parts.iter().zip(&ws) {
            gnorm += p.l[h] * w;
        }
        let denom = gnorm.max(1e-30);
        for c in 0..LATENT {
            let mut acc = 0f32;
            for (p, &w) in parts.iter().zip(&ws) {
                acc = w.mul_add(p.o[h][c], acc);
            }
            ov[h * LATENT + c] = acc / denom;
        }
    }
    ov
}

/// f64 reference of `hy4_mla_attn_kernel`: exact dequantised keys, ql and the rope query as given, softmax with the sink.
fn ref_attention(ql: &[f32], qr: &[f32], sinks: &[f32], exact: &[(Vec<f64>, Vec<f64>)]) -> Vec<f64> {
    let mut ov = vec![0f64; HEADS * LATENT];
    for h in 0..HEADS {
        let scores: Vec<f64> = exact
            .iter()
            .map(|(lat, rope)| {
                let mut part = 0f64;
                for c in 0..LATENT {
                    part += ql[h * LATENT + c] as f64 * lat[c];
                }
                for m in 0..ROPE {
                    part += qr[h * ROPE + m] as f64 * rope[m];
                }
                part * 0.0625
            })
            .collect();
        let sink = sinks[h] as f64;
        let mx = scores.iter().fold(sink, |a, &b| a.max(b));
        let mut den = (sink - mx).exp();
        let mut num = vec![0f64; LATENT];
        for (k, (lat, _)) in exact.iter().enumerate() {
            let w = (scores[k] - mx).exp();
            den += w;
            for c in 0..LATENT {
                num[c] += w * lat[c];
            }
        }
        for c in 0..LATENT {
            ov[h * LATENT + c] = num[c] / den;
        }
    }
    ov
}

/// One sparse-flash case: `nkeys` keys (dense prefix when `sel` is None, else the selected positions), a row at position `p`.
struct FlashCase {
    cap: usize,
    p: usize,
    nkeys: usize,
    sel: Option<Vec<usize>>,
}

fn run_flash_case(rng: &mut Rng, case: &FlashCase) {
    let q4 = random_q4(rng, case.cap);
    let keypos: Vec<usize> = match &case.sel {
        Some(v) => v.clone(),
        None => (0..case.nkeys).collect(),
    };
    assert_eq!(keypos.len(), case.nkeys);
    let exact: Vec<(Vec<f64>, Vec<f64>)> =
        keypos.iter().map(|&kp| exact_key(&q4[kp * KEY_BYTES..(kp + 1) * KEY_BYTES])).collect();
    let keys: Vec<[f32; LATENT + ROPE]> = keypos.iter().map(|&kp| stage_key(&q4[kp * KEY_BYTES..(kp + 1) * KEY_BYTES])).collect();

    let ql: Vec<f32> = (0..HEADS * LATENT).map(|_| rng.normal() * 0.3).collect();
    // Query rope pairs (a, b) at 2j, 2j+1 are rotated by the row's cos/sin, as in the kernel.
    let raw: Vec<f32> = (0..HEADS * ROPE).map(|_| fp16(rng.normal())).collect();
    let mut qr = vec![0f32; HEADS * ROPE];
    for h in 0..HEADS {
        for j in 0..ROPE / 2 {
            let theta = rng.uniform(0.0, 6.283);
            let (c, s) = (theta.cos(), theta.sin());
            let (a, b) = (raw[h * ROPE + 2 * j], raw[h * ROPE + 2 * j + 1]);
            qr[h * ROPE + 2 * j] = a * c - b * s;
            qr[h * ROPE + 2 * j + 1] = a * s + b * c;
        }
    }
    let mut sinks: Vec<f32> = (0..HEADS).map(|_| rng.normal()).collect();
    sinks[0] = 15.0; // the sink dominates this head
    sinks[1] = -15.0; // the sink is negligible for this head

    let reference = ref_attention(&ql, &qr, &sinks, &exact);
    let ref_max = reference.iter().fold(0f64, |m, v| m.max(v.abs()));

    let ntiles = case.nkeys.div_ceil(TILE);
    let full = flash_split(&ql, &qr, &keys, case.nkeys, 0, ntiles);
    let ov1 = finish_single(&full, &sinks);

    // nsplit = 8: split the tiles as the kernel does (tiles_per = ceil(ntiles / 8)), merge per head.
    let nsplit = 8;
    let tiles_per = ntiles.div_ceil(nsplit);
    let parts: Vec<Partial> = (0..nsplit)
        .map(|s| {
            let t0 = (s * tiles_per).min(ntiles);
            let t1 = (t0 + tiles_per).min(ntiles);
            flash_split(&ql, &qr, &keys, case.nkeys, t0, t1)
        })
        .collect();
    let ov8 = merge(&parts, &sinks);

    let scale_ref = ref_max.max(1e-30);
    let rel =
        |f: &dyn Fn(usize) -> f64| (0..HEADS * LATENT).map(|i| (f(i) - reference[i]).abs()).fold(0f64, f64::max) / scale_ref;
    // Pre-rounding error isolates the kernel's staging and hi/lo budget; the output error adds the fp16 store of ov.
    let err1_pre = rel(&|i| ov1[i] as f64);
    let err1_out = rel(&|i| fp16(ov1[i]) as f64);
    let err8_pre = rel(&|i| ov8[i] as f64);
    let err8_out = rel(&|i| fp16(ov8[i]) as f64);
    let split_gap = (0..HEADS * LATENT).map(|i| (ov1[i] as f64 - ov8[i] as f64).abs()).fold(0f64, f64::max) / scale_ref;
    eprintln!(
        "sparse flash nkeys={} sel={} p={}: nsplit=1 err pre {err1_pre:.3e} out {err1_out:.3e}; nsplit=8 err pre {err8_pre:.3e} out {err8_out:.3e}; split gap {split_gap:.3e}",
        case.nkeys,
        case.sel.is_some(),
        case.p
    );
    assert!(err1_pre < 1e-3, "nkeys={}: single split pre-rounding error {err1_pre:e} above 1e-3", case.nkeys);
    assert!(err1_out < 1e-3, "nkeys={}: single split fp16 output error {err1_out:e} above 1e-3", case.nkeys);
    assert!(err8_pre < 1e-3, "nkeys={}: 8-split pre-rounding error {err8_pre:e} above 1e-3", case.nkeys);
    assert!(err8_out < 1e-3, "nkeys={}: 8-split fp16 output error {err8_out:e} above 1e-3", case.nkeys);
    assert!(split_gap < 1e-5, "nkeys={}: 8 splits differ from one by {split_gap:e}", case.nkeys);
}

#[test]
fn sparse_flash_matches_the_f64_reference_within_1e3_for_17_512_and_2048_keys() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    // 17 keys: a dense row at p = 16 (short tail tile). 512 and 2048 keys: selected lists over a 4096-slot cache.
    let cases = [
        FlashCase { cap: 64, p: 16, nkeys: 17, sel: None },
        FlashCase { cap: 4096, p: 3000, nkeys: 512, sel: Some(random_positions(&mut rng, 4096, 512)) },
        FlashCase { cap: 4096, p: 4095, nkeys: 2048, sel: Some(random_positions(&mut rng, 4096, 2048)) },
    ];
    for case in &cases {
        run_flash_case(&mut rng, case);
    }
}

/// `count` distinct positions below `bound`, in a shuffled (selection-like) order.
fn random_positions(rng: &mut Rng, bound: usize, count: usize) -> Vec<usize> {
    let mut all: Vec<usize> = (0..bound).collect();
    for i in (1..all.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        all.swap(i, j);
    }
    all.truncate(count);
    all
}

#[test]
fn sparse_flash_empty_split_and_negative_position_are_neutral() {
    // A split with no tiles writes m = -1e30, l = 0, O = 0, so its merge weight is exactly zero.
    let ql = vec![0.1f32; HEADS * LATENT];
    let qr = vec![0.2f32; HEADS * ROPE];
    let sinks = vec![0.5f32; HEADS];
    let keys: Vec<[f32; LATENT + ROPE]> = vec![[0.25f32; LATENT + ROPE]; 16];
    let empty = flash_split(&ql, &qr, &keys, 16, 1, 1);
    assert!(empty.m.iter().all(|&m| m == -1e30) && empty.l.iter().all(|&l| l == 0.0));
    assert!(empty.o.iter().all(|row| row.iter().all(|&v| v == 0.0)));
    let full = flash_split(&ql, &qr, &keys, 16, 0, 1);
    let with_empty = merge(&[full, empty], &sinks);
    let alone = merge(&[flash_split(&ql, &qr, &keys, 16, 0, 1)], &sinks);
    assert!(with_empty.iter().zip(&alone).all(|(a, b)| a.to_bits() == b.to_bits()), "empty split changed the merge");
    // p < 0 writes zeros: the merge of zero partials (m = -1e30, l = 0, O = 0) with the sink is exactly 0.
    let zero = Partial { o: vec![[0f32; LATENT]; HEADS], m: [-1e30; HEADS], l: [0.0; HEADS] };
    assert!(merge(&[zero], &sinks).iter().all(|&v| v == 0.0));
}

// ============================================================== (c) multi-SM indexer projection

/// One raw projection column as both kernels compute it: lane-strided `a += x * w`, then the warp tree.
fn proj_column(x: &[f32], tw: &[f32], c: usize, hidden: usize) -> f32 {
    let mut lanes = [0f32; 32];
    for (lane, slot) in lanes.iter_mut().enumerate() {
        let mut a = 0f32;
        let mut j = lane;
        while j < hidden {
            a += x[j] * tw[c * hidden + j];
            j += 32;
        }
        *slot = a;
    }
    warp_sum(&lanes)
}

/// `hy4_idx_proj_norm_kernel` (single block): warp w owns columns w + 8k, sums their squares in k order, then the eight
/// warp partials in order. Returns (raw projections, normalised f32 before the fp16 store, normalised fp16 bits).
fn legacy_proj_row(x: &[f32], tw: &[f32], tn: &[f32], hidden: usize) -> (Vec<f32>, Vec<f32>, Vec<u16>) {
    let mut sh_a = vec![0f32; DIM];
    let mut red = [0f32; 8];
    for (warp, slot) in red.iter_mut().enumerate() {
        let mut localsq = 0f32;
        for c_base in (0..DIM).step_by(8) {
            let c = c_base + warp;
            let a = proj_column(x, tw, c, hidden);
            sh_a[c] = a;
            localsq += a * a;
        }
        *slot = localsq;
    }
    let mut v = 0f32;
    for r in red {
        v += r;
    }
    let rs = 1.0f32 / (v / 128.0 + 1e-5).sqrt();
    let norm: Vec<f32> = (0..DIM).map(|c| sh_a[c] * rs * tn[c]).collect();
    let out = norm.iter().map(|&n| f64_to_f16(n as f64)).collect();
    (sh_a, norm, out)
}

/// `hy4_idx_proj_split_kernel` + `hy4_idx_proj_finish_kernel`: 16 blocks of 8 columns, then the 128-thread RMSNorm.
fn split_proj_row(x: &[f32], tw: &[f32], tn: &[f32], hidden: usize) -> (Vec<f32>, Vec<f32>, Vec<u16>) {
    let mut proj = vec![0f32; DIM];
    for cb in 0..16 {
        for warp in 0..8 {
            let c = cb * 8 + warp;
            proj[c] = proj_column(x, tw, c, hidden);
        }
    }
    let mut red = [0f32; 8];
    for (tid, slot) in red.iter_mut().enumerate() {
        let mut localsq = 0f32;
        for k in 0..16 {
            let a = proj[tid + 8 * k];
            localsq += a * a;
        }
        *slot = localsq;
    }
    let mut v = 0f32;
    for r in red {
        v += r;
    }
    let rs = 1.0f32 / (v / 128.0 + 1e-5).sqrt();
    let norm: Vec<f32> = (0..DIM).map(|c| proj[c] * rs * tn[c]).collect();
    let out = norm.iter().map(|&n| f64_to_f16(n as f64)).collect();
    (proj, norm, out)
}

#[test]
fn proj_split_finish_is_bit_identical_to_the_single_block_kernel() {
    let mut rng = Rng(0x0BAD_5EED_0000_0001);
    for &hidden in &[3072usize, 100] {
        let tw: Vec<f32> = (0..DIM * hidden).map(|_| fp16(rng.normal() * 0.05)).collect();
        let tn: Vec<f32> = (0..DIM).map(|_| fp16(1.0 + 0.1 * rng.normal())).collect();
        for rows in 1..=8usize {
            for r in 0..rows {
                let x: Vec<f32> = (0..hidden).map(|_| fp16(rng.normal())).collect();
                let (lp, ln, lo) = legacy_proj_row(&x, &tw, &tn, hidden);
                let (sp, sn, so) = split_proj_row(&x, &tw, &tn, hidden);
                for c in 0..DIM {
                    let at = format!("hidden={hidden} rows={rows} row={r} col={c}");
                    assert_eq!(lp[c].to_bits(), sp[c].to_bits(), "{at}: raw projection");
                    // The f32 normalised value is compared before the fp16 store: an fp16 output would hide a 1-ulp
                    // difference in the RMS scale.
                    assert_eq!(ln[c].to_bits(), sn[c].to_bits(), "{at}: normalised f32");
                    assert_eq!(lo[c], so[c], "{at}: normalised fp16");
                }
            }
        }
    }
}
