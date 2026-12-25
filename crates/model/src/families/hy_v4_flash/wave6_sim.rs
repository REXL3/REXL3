//! Test-only CPU model of `hy4_mla_sparse_flash_v2_kernel` (wave 6, `crates/cuda/csrc/hy4_mla_fast.cu`).
//!
//! The contract and the rounding are those of the wave-4 sparse flash (`wave4_sim`): latent nibbles dequantised to fp16 with
//! saturation, rope copied as stored, fp16 hi/lo Q and P, fp32 softmax and O with the sink in the denominator, and key splits
//! merged afterwards. The layout and the schedule change, the math does not:
//! * A key's latent is unpacked 32 nibbles at a time: one uint4 (four 32-bit words) and one fp16 scale per thread, as
//!   `hy4_sparse_unpack32` does. [`unpack32`] is that bit path; the tests pin it to the scalar staging of wave 4.
//! * 8 warps split the 36 k-steps of S (5 for warps 0..3, 4 for warps 4..7). The partials are summed in warp order.
//! * The softmax is fused: the lane for (head, key) sums the partials, masks, and reduces max and sum over the 16 lanes of
//!   its head with an xor butterfly.
//! * O stays in registers and is rescaled every tile. The GPU skips the rescale when every scale is exactly 1, which changes no
//!   bits, so the model always rescales.
//! * The selection of a split is staged in shared memory up to `SEL_CAP` entries. The model reads the positions directly, and
//!   checks that the staged window holds every key of every split.
//!
//! The model checks the algorithm, the indexing, the masks, the split partition and the rounding budget against an f64
//! reference. It does not reproduce tensor-core summation order and does not run the CUDA code.

use super::alloc::SELECTION_STRIDE;
use super::mla_sim::{f16r, mma16, sat_h, split};
use gb_exl3::f16::{f16_to_f64, f64_to_f16};

const HEADS: usize = 16;
const LATENT: usize = 512;
const ROPE: usize = 64;
const WIDTH: usize = LATENT + ROPE;
const KEY_BYTES: usize = 400;
const TILE: usize = 16;

/// Selection entries staged in shared memory per block (`hy4_mla_fast.cu`).
pub const SEL_CAP: usize = 2176;
/// Static shared memory of `hy4_mla_sparse_flash_v2_kernel` in bytes: sK 18432 | sPart 8192 | sPh 512 | sPl 512 |
/// sM, sL, sSc 192 | sIdx 8704.
pub const SMEM_BYTES: usize = 16 * 576 * 2 + 8 * 256 * 4 + 2 * 16 * 16 * 2 + 3 * 16 * 4 + SEL_CAP * 4;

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

/// The bit path of `hy4_sparse_unpack32`: 32 nibbles times one fp16 scale. `words[i]` holds dims 8i..8i+7 of the 32, and nibble
/// `e` of a word is dim `8i + e`. A nibble is two's complement, `(nib ^ 8) - 8`. Each product is an f32, saturated and rounded
/// to fp16.
pub fn unpack32(words: [u32; 4], sc: f32) -> [f32; 32] {
    let mut out = [0f32; 32];
    for (i, &w) in words.iter().enumerate() {
        for e in 0..4 {
            let va = ((w >> (8 * e)) & 15) as i32;
            let vb = ((w >> (8 * e + 4)) & 15) as i32;
            out[8 * i + 2 * e] = sat_h(((va ^ 8) - 8) as f32 * sc);
            out[8 * i + 2 * e + 1] = sat_h(((vb ^ 8) - 8) as f32 * sc);
        }
    }
    out
}

fn half_at(row: &[u8], at: usize) -> f32 {
    f16_to_f64(u16::from_le_bytes([row[at], row[at + 1]])) as f32
}

fn word_at(row: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]])
}

/// The 576 values the kernel stages for a key: the latent in 16 uint4 chunks through [`unpack32`], then the rope as stored.
pub fn stage_key(row: &[u8]) -> [f32; WIDTH] {
    let mut k = [0f32; WIDTH];
    for u in 0..16 {
        let words: [u32; 4] = std::array::from_fn(|i| word_at(row, 16 * u + 4 * i));
        let sc = half_at(row, 256 + 2 * (u >> 1));
        k[32 * u..32 * u + 32].copy_from_slice(&unpack32(words, sc));
    }
    for m in 0..ROPE {
        k[LATENT + m] = half_at(row, 272 + 2 * m);
    }
    k
}

/// The scalar staging of wave 4 (`hy4_mla_sparse_flash_kernel`), one 8-nibble word at a time.
pub fn stage_key_scalar(row: &[u8]) -> [f32; WIDTH] {
    let mut k = [0f32; WIDTH];
    for ch in 0..64 {
        let nw = word_at(row, ch * 4);
        let sc = half_at(row, 256 + (ch >> 3) * 2);
        for e in 0..8 {
            let mut nib = ((nw >> (4 * e)) & 15) as i32;
            if nib >= 8 {
                nib -= 16;
            }
            k[ch * 8 + e] = sat_h(nib as f32 * sc);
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
        let nw = word_at(row, ch * 4);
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
pub struct Partial {
    pub o: Vec<[f32; LATENT]>,
    pub m: [f32; HEADS],
    pub l: [f32; HEADS],
}

/// One split of `hy4_mla_sparse_flash_v2_kernel` over tiles `[t_begin, t_end)` of `nkeys` keys. `ql` is [16][512] f32, `qr` is
/// [16][64] f32 after RoPE, and `keys` are the staged 576-wide keys ([`stage_key`]). Keys past `nkeys` contribute nothing.
pub fn split_partial(ql: &[f32], qr: &[f32], keys: &[[f32; WIDTH]], nkeys: usize, t_begin: usize, t_end: usize) -> Partial {
    // Q: the warps' register fragments, [ql | rope] for the 16 heads, split into fp16 hi and lo.
    let mut qh = vec![[0f32; WIDTH]; HEADS];
    let mut qlo = vec![[0f32; WIDTH]; HEADS];
    for hh in 0..HEADS {
        for d in 0..LATENT {
            let (hi, lo) = split(ql[hh * LATENT + d]);
            qh[hh][d] = hi;
            qlo[hh][d] = lo;
        }
        for d in 0..ROPE {
            let (hi, lo) = split(qr[hh * ROPE + d]);
            qh[hh][LATENT + d] = hi;
            qlo[hh][LATENT + d] = lo;
        }
    }
    let mut o = vec![[0f32; LATENT]; HEADS];
    let mut m = [-1e30f32; HEADS];
    let mut l = [0f32; HEADS];
    for t in t_begin..t_end {
        // (a) The tile: 16 staged keys, zero past nkeys.
        let tile: Vec<[f32; WIDTH]> = (0..TILE)
            .map(|j| {
                let kp = t * TILE + j;
                if kp < nkeys {
                    keys[kp]
                } else {
                    [0f32; WIDTH]
                }
            })
            .collect();
        // (b) S partials: warp w sums its k-steps, a hi and a lo product per k-step.
        let mut part = vec![[[0f32; TILE]; HEADS]; 8];
        for (w, pw) in part.iter_mut().enumerate() {
            let (kb, kn) = kstep_range(w);
            for i in 0..kn {
                let kk = (kb + i) * 16;
                for hh in 0..HEADS {
                    for j in 0..TILE {
                        let acc = mma16(pw[hh][j], &qh[hh][kk..kk + 16], &tile[j][kk..kk + 16]);
                        pw[hh][j] = mma16(acc, &qlo[hh][kk..kk + 16], &tile[j][kk..kk + 16]);
                    }
                }
            }
        }
        // (c+d) Fused: sum the partials in warp order, scale, mask, then the online softmax per head.
        let mut pv = [[0f32; TILE]; HEADS];
        let mut scale = [0f32; HEADS];
        for hh in 0..HEADS {
            let mut sc = [0f32; TILE];
            for j in 0..TILE {
                let mut v = part[0][hh][j];
                for pw in part.iter().skip(1) {
                    v += pw[hh][j];
                }
                sc[j] = if t * TILE + j < nkeys { v * 0.0625 } else { -1e30 };
            }
            let tmax = butterfly16(&sc, f32::max);
            let mold = m[hh];
            let mnew = mold.max(tmax);
            let mut pe = [0f32; TILE];
            for j in 0..TILE {
                pe[j] = if t * TILE + j < nkeys { (sc[j] - mnew).exp() } else { 0.0 };
            }
            let lsum = butterfly16(&pe, |a, b| a + b);
            scale[hh] = (mold - mnew).exp();
            m[hh] = mnew;
            l[hh] = l[hh] * scale[hh] + lsum;
            pv[hh] = pe;
        }
        // (e) O = O * scale + P V, with P split hi + lo, over the tile's 512 latent columns.
        let mut ph = [[0f32; TILE]; HEADS];
        let mut pl = [[0f32; TILE]; HEADS];
        for hh in 0..HEADS {
            for j in 0..TILE {
                let (hi, lo) = split(pv[hh][j]);
                ph[hh][j] = hi;
                pl[hh][j] = lo;
            }
        }
        for c in 0..LATENT {
            let mut vcol = [0f32; TILE];
            for j in 0..TILE {
                vcol[j] = tile[j][c];
            }
            for hh in 0..HEADS {
                let acc = mma16(o[hh][c] * scale[hh], &ph[hh], &vcol);
                o[hh][c] = mma16(acc, &pl[hh], &vcol);
            }
        }
    }
    Partial { o, m, l }
}

/// Single-split finalisation (`nsplit == 1`): the sink joins the denominator, ov = O * wsc / max(gnorm, 1e-30), per head.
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

/// xorshift64. `uniform` is in [-1, 1).
struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.uniform() + 1.0) * 0.5 * (hi - lo)
    }
}

/// Random q4 cache for one slot: 256 bytes of nibble pairs, 8 positive fp16 scales, 64 fp16 rope values. With `saturate`, every
/// fifth key gets scales large enough that its products clip at 65504; the attention checks use normal scales (0.02 .. 0.2), where
/// a product is at most 1.6 and nothing clips.
fn random_q4(rng: &mut Lcg, cap: usize, saturate: bool) -> Vec<u8> {
    let mut b = vec![0u8; cap * KEY_BYTES];
    for k in 0..cap {
        let base = k * KEY_BYTES;
        for i in 0..256 {
            b[base + i] = rng.next_u64() as u8;
        }
        let scale_hi = if saturate && k % 5 == 4 { 60000.0 } else { 0.2 };
        for s in 0..8 {
            let bits = f64_to_f16(rng.range(0.02, scale_hi) as f64).to_le_bytes();
            b[base + 256 + 2 * s..base + 258 + 2 * s].copy_from_slice(&bits);
        }
        for m in 0..ROPE {
            let bits = f64_to_f16(2.0 * rng.uniform() as f64).to_le_bytes();
            b[base + 272 + 2 * m..base + 274 + 2 * m].copy_from_slice(&bits);
        }
    }
    b
}

/// Query for one row: ql [16][512] and the rotated rope query [16][64], both f32.
fn random_query(rng: &mut Lcg) -> (Vec<f32>, Vec<f32>) {
    let ql: Vec<f32> = (0..HEADS * LATENT).map(|_| 0.6 * rng.uniform()).collect();
    let mut qr = vec![0f32; HEADS * ROPE];
    for h in 0..HEADS {
        for j in 0..ROPE / 2 {
            let theta = rng.range(0.0, std::f32::consts::TAU);
            let (c, s) = (theta.cos(), theta.sin());
            let a = f16r(2.0 * rng.uniform());
            let b = f16r(2.0 * rng.uniform());
            qr[h * ROPE + 2 * j] = a * c - b * s;
            qr[h * ROPE + 2 * j + 1] = a * s + b * c;
        }
    }
    (ql, qr)
}

/// Sinks as the kernel test sets them: head 0 dominated by its sink, head 1 with a negligible one, the rest ordinary.
fn sinks_mixed(rng: &mut Lcg) -> Vec<f32> {
    let mut s: Vec<f32> = (0..HEADS).map(|_| 2.0 * rng.uniform()).collect();
    s[0] = 15.0;
    s[1] = -15.0;
    s
}

/// `count` distinct positions below `bound`, in a shuffled (selection-like) order.
fn random_positions(rng: &mut Lcg, bound: usize, count: usize) -> Vec<usize> {
    let mut all: Vec<usize> = (0..bound).collect();
    for i in (1..all.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        all.swap(i, j);
    }
    all.truncate(count);
    all
}

/// One row of the sparse flash: `nkeys` keys (the dense prefix when `sel` is None, else the selected positions of a `cap`-slot
/// cache). Checks the nsplit = 1 and nsplit = 8 results against the f64 reference, and against each other. Returns the worst
/// absolute error of the fp16 output.
fn check_row(rng: &mut Lcg, cap: usize, sel: Option<Vec<usize>>, nkeys: usize, sinks: &[f32], what: &str) -> f64 {
    let q4 = random_q4(rng, cap, false);
    let keypos: Vec<usize> = sel.clone().unwrap_or_else(|| (0..nkeys).collect());
    assert_eq!(keypos.len(), nkeys, "{what}: one position per key");
    let exact: Vec<(Vec<f64>, Vec<f64>)> =
        keypos.iter().map(|&kp| exact_key(&q4[kp * KEY_BYTES..(kp + 1) * KEY_BYTES])).collect();
    let keys: Vec<[f32; WIDTH]> = keypos.iter().map(|&kp| stage_key(&q4[kp * KEY_BYTES..(kp + 1) * KEY_BYTES])).collect();
    let (ql, qr) = random_query(rng);
    let reference = ref_attention(&ql, &qr, sinks, &exact);
    let ref_max = reference.iter().fold(0f64, |m, v| m.max(v.abs()));

    let ntiles = nkeys.div_ceil(TILE);
    let ov1 = finish_single(&split_partial(&ql, &qr, &keys, nkeys, 0, ntiles), sinks);
    // nsplit = 8, partitioned as the kernel does: tiles_per = ceil(ntiles / 8) tiles per split.
    let nsplit = 8;
    let tiles_per = ntiles.div_ceil(nsplit);
    let parts: Vec<Partial> = (0..nsplit)
        .map(|s| {
            let t0 = (s * tiles_per).min(ntiles);
            let t1 = (t0 + tiles_per).min(ntiles);
            split_partial(&ql, &qr, &keys, nkeys, t0, t1)
        })
        .collect();
    let ov8 = merge(&parts, sinks);

    let abs_err = |got: &dyn Fn(usize) -> f64| (0..HEADS * LATENT).map(|i| (got(i) - reference[i]).abs()).fold(0f64, f64::max);
    let err1_pre = abs_err(&|i| ov1[i] as f64);
    let err1_out = abs_err(&|i| f16r(ov1[i]) as f64);
    let err8_pre = abs_err(&|i| ov8[i] as f64);
    let err8_out = abs_err(&|i| f16r(ov8[i]) as f64);
    let split_gap = (0..HEADS * LATENT).map(|i| (ov1[i] as f64 - ov8[i] as f64).abs()).fold(0f64, f64::max);
    eprintln!(
        "{what}: nkeys={nkeys} use_sel={} max_abs_err nsplit=1 pre {err1_pre:.3e} out {err1_out:.3e}; nsplit=8 pre {err8_pre:.3e} out {err8_out:.3e}; split gap {split_gap:.3e}; ref max {ref_max:.3e}",
        sel.is_some()
    );
    assert!(err1_pre < 1e-3, "{what}: nsplit=1 max abs error {err1_pre:e} is not below 1e-3");
    assert!(err1_out < 1e-3, "{what}: nsplit=1 fp16 output max abs error {err1_out:e} is not below 1e-3");
    assert!(err8_pre < 1e-3, "{what}: nsplit=8 max abs error {err8_pre:e} is not below 1e-3");
    assert!(err8_out < 1e-3, "{what}: nsplit=8 fp16 output max abs error {err8_out:e} is not below 1e-3");
    assert!(split_gap < 1e-5, "{what}: the 8 splits differ from one split by {split_gap:e}");
    err1_out.max(err8_out)
}

#[test]
fn sparse_v2_smem_is_static_and_holds_two_blocks_per_sm() {
    assert_eq!(SMEM_BYTES, 36_544, "keep the layout comment in hy4_mla_fast.cu in sync");
    assert!(SMEM_BYTES <= 48 * 1024, "static shared memory must fit the 48 KiB limit");
    // sm_121: 100 KiB of shared memory per SM, 1 KiB reserved per block. Blocks that fit by shared memory alone:
    assert_eq!((100 * 1024) / (SMEM_BYTES + 1024), 2);
    assert_eq!(SEL_CAP, SELECTION_STRIDE, "the staged window must hold a whole selection row");
}

#[test]
fn sparse_v2_vectorized_unpack_is_bit_identical_to_the_scalar_staging() {
    let mut rng = Lcg(0x6A09_E667_F3BC_C908);
    let cap = 64;
    let q4 = random_q4(&mut rng, cap, true);
    for kp in 0..cap {
        let row = &q4[kp * KEY_BYTES..(kp + 1) * KEY_BYTES];
        let (v, s) = (stage_key(row), stage_key_scalar(row));
        for (i, (a, b)) in v.iter().zip(&s).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "key {kp} value {i}");
        }
    }
    // Every nibble value on every lane, with a scale that saturates: 7 * 60000 > 65504.
    let words = [0x7654_3210u32, 0xFEDC_BA98, 0x0F0F_F0F0, 0x8888_7777];
    let saturated = unpack32(words, 60000.0);
    assert!(saturated.iter().all(|v| v.abs() <= 65504.0), "saturation bounds the staged value");
    assert_eq!(saturated[7], 65504.0, "dim 7 is nibble 7 = +7 times 60000, saturated");
}

#[test]
fn sparse_v2_flash_matches_the_f64_reference_within_1e3_for_17_512_and_2048_keys() {
    let mut rng = Lcg(0x2545_F491_4F6C_DD1D);
    let sinks = sinks_mixed(&mut rng);
    // 17 keys: a dense row at p = 16 (no selection, short tail tile).
    check_row(&mut rng, 64, None, 17, &sinks, "dense p=16");
    // 512 and 2048 keys: selected lists over a 4096-slot cache.
    let s512 = random_positions(&mut rng, 4096, 512);
    check_row(&mut rng, 4096, Some(s512), 512, &sinks, "selected 512");
    let s2048 = random_positions(&mut rng, 4096, 2048);
    check_row(&mut rng, 4096, Some(s2048), 2048, &sinks, "selected 2048");
    // A full selection row at the production stride: 2176 keys, the most a block stages.
    let s2176 = random_positions(&mut rng, 4096, SELECTION_STRIDE);
    check_row(&mut rng, 4096, Some(s2176), SELECTION_STRIDE, &sinks, "selected SELECTION_STRIDE");
}

#[test]
fn sparse_v2_sinks_dominating_negligible_and_absent() {
    // A sink 60 above every score takes the whole mass: the output is zero.
    let mut rng = Lcg(0x0DDB_1A5E_5BAD_5EED);
    let q4 = random_q4(&mut rng, 64, false);
    let keys: Vec<[f32; WIDTH]> = (0..40).map(|kp| stage_key(&q4[kp * KEY_BYTES..(kp + 1) * KEY_BYTES])).collect();
    let (ql, qr) = random_query(&mut rng);
    let absorbed = finish_single(&split_partial(&ql, &qr, &keys, 40, 0, 3), &[60.0f32; HEADS]);
    assert!(absorbed.iter().all(|x| x.abs() < 1e-9), "a sink 50+ above every score takes the whole mass");
    // A negligible sink (-1e9) equals the sinkless softmax: check the full path against the reference with mixed sinks.
    let neg = vec![-1e9f32; HEADS];
    check_row(&mut rng, 64, None, 40, &neg, "negligible sinks");
    let mixed = sinks_mixed(&mut rng);
    check_row(&mut rng, 64, None, 40, &mixed, "mixed sinks");
}

#[test]
fn sparse_v2_neutral_rows_and_empty_splits_are_exact() {
    let sinks = vec![0.5f32; HEADS];
    // p < 0 rows write zeros: the merge of zero partials (m = -1e30, l = 0, O = 0) with the sink is exactly 0.
    let zero = Partial { o: vec![[0f32; LATENT]; HEADS], m: [-1e30; HEADS], l: [0.0; HEADS] };
    assert!(merge(&[zero], &sinks).iter().all(|&v| v == 0.0), "a neutral row is exactly zero");
    // A split with no tiles writes m = -1e30, l = 0, O = 0. Merging it changes no bit.
    let mut rng = Lcg(0x1234_5678_9ABC_DEF1);
    let keys: Vec<[f32; WIDTH]> = (0..16).map(|_| [0.25f32; WIDTH]).collect();
    let ql: Vec<f32> = (0..HEADS * LATENT).map(|_| 0.1 * rng.uniform()).collect();
    let qr = vec![0.2f32; HEADS * ROPE];
    let empty = split_partial(&ql, &qr, &keys, 16, 1, 1);
    assert!(empty.m.iter().all(|&m| m == -1e30) && empty.l.iter().all(|&l| l == 0.0));
    assert!(empty.o.iter().all(|row| row.iter().all(|&v| v == 0.0)));
    let full = split_partial(&ql, &qr, &keys, 16, 0, 1);
    let alone = merge(&[split_partial(&ql, &qr, &keys, 16, 0, 1)], &sinks);
    let with_empty = merge(&[full, empty], &sinks);
    assert!(with_empty.iter().zip(&alone).all(|(a, b)| a.to_bits() == b.to_bits()), "an empty split changed the merge");
}

#[test]
fn sparse_v2_staged_window_holds_every_key_of_every_split() {
    // The block stages its split's selection entries [key_base, key_end) in sIdx (SEL_CAP entries). A split must never need
    // more than that, or it reads the rest from global memory. The production row is SELECTION_STRIDE long.
    for nsplit in [1usize, 8, 16] {
        let nkeys = SELECTION_STRIDE;
        let ntiles = nkeys.div_ceil(TILE);
        let tiles_per = ntiles.div_ceil(nsplit);
        let mut covered = 0usize;
        for split in 0..nsplit {
            let t_begin = split * tiles_per;
            let t_end = (t_begin + tiles_per).min(ntiles);
            let key_base = t_begin * TILE;
            let key_end = (t_end * TILE).min(nkeys);
            let keys_here = key_end.saturating_sub(key_base);
            assert!(keys_here <= SEL_CAP, "split {split} of {nsplit} needs {keys_here} staged entries");
            covered += keys_here;
        }
        assert_eq!(covered, nkeys, "the splits partition every key exactly once (nsplit {nsplit})");
    }
}
