//! Test-only CPU model of the HY4 MLA kernels in `crates/cuda/csrc/hy4_mla_fast.cu`.
//!
//! The model follows the GPU kernels' tiling, fp16 staging, masks, and online-softmax order, so the algorithm and its
//! indexing can be checked without a GPU. It does not reproduce tensor-core summation order, so it proves the math, not
//! the GPU's bits. Covered:
//! * G3.2 `hy4_mla_swa_flash_kernel`: shared-latent SWA flash attention, one block per (row, 16-head group).
//! * G3.3 `hy4_mla_uk_kernel_tc` and `hy4_mla_uvt_gate_tc`: kv_b tiles of 64 rows instead of 16.

use gb_exl3::f16::{f16_to_f64, f64_to_f16};

/// SWA window of the pack (`sliding_window`).
const WINDOW: usize = 512;
/// `swa_ring_stride(512, 512)`: window + chunk slots, so one batch never overwrites a key it still reads.
const RING: usize = WINDOW + 512;

/// Round to fp16 (ties to even) and back: the value `__float2half_rn` stores.
pub fn f16r(x: f32) -> f32 {
    f16_to_f64(f64_to_f16(x as f64)) as f32
}

pub(super) fn bf16_bits(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7FC0;
    }
    let b = x.to_bits();
    ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
}

pub(super) fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// `fmaxf` then `fminf`, the kernels' clamp before each fp16 store. A NaN maps to the lower bound, as `fmaxf` drops NaN on
/// the GPU; `f32::clamp` would keep NaN instead.
#[allow(clippy::manual_clamp)]
fn clamp_h(x: f32) -> f32 {
    x.max(-65504.0).min(65504.0)
}

/// The kernels' saturating conversion (`hy4_flash_sat_h`): clamp, then fp16 rounding.
pub(super) fn sat_h(x: f32) -> f32 {
    f16r(clamp_h(x))
}

/// `hy4_flash_split`: hi = fp16(clamp(x)), lo = fp16(clamp(x) - hi).
pub(super) fn split(x: f32) -> (f32, f32) {
    let c = clamp_h(x);
    let hi = f16r(c);
    (hi, f16r(c - hi))
}

/// One fp16 ULP at magnitude `x` (2^-24 at zero and in the subnormal range).
fn ulp16(x: f64) -> f64 {
    let a = x.abs();
    if a < 2f64.powi(-14) {
        return 2f64.powi(-24);
    }
    2f64.powi(a.log2().floor() as i32 - 10)
}

/// `hy_rope` from the kernel: rotate the pair (a, b) by (c, s).
fn hy_rope(a: &mut f32, b: &mut f32, c: f32, s: f32) {
    let x = *a;
    *a = x * c - *b * s;
    *b = x * s + *b * c;
}

/// The rotated rope query of one (row, head) in fp32, as `hy4_mla_attn_kernel` and the flash kernel compute it.
pub(super) fn rope_query_f32(c: &Case, base: usize, p: usize) -> [f32; 64] {
    let mut qr = [0f32; 64];
    for j in 0..32 {
        let mut a = c.q[base * 256 + 192 + 2 * j];
        let mut b = c.q[base * 256 + 192 + 2 * j + 1];
        hy_rope(&mut a, &mut b, c.cs[p * 32 + j], c.sn[p * 32 + j]);
        qr[2 * j] = a;
        qr[2 * j + 1] = b;
    }
    qr
}

fn rope_query_f64(c: &Case, base: usize, p: usize) -> [f64; 64] {
    let mut qr = [0f64; 64];
    for j in 0..32 {
        let a = c.q[base * 256 + 192 + 2 * j] as f64;
        let b = c.q[base * 256 + 192 + 2 * j + 1] as f64;
        let (cc, ss) = (c.cs[p * 32 + j] as f64, c.sn[p * 32 + j] as f64);
        qr[2 * j] = a * cc - b * ss;
        qr[2 * j + 1] = a * ss + b * cc;
    }
    qr
}

/// One 16-deep tensor-core product added into `acc`: the 16 products are summed, then added once (one `mma_sync`).
pub(super) fn mma16(acc: f32, a: &[f32], b: &[f32]) -> f32 {
    let mut t = 0f32;
    for k in 0..16 {
        t += a[k] * b[k];
    }
    acc + t
}

pub(super) struct Rng(pub(super) u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Uniform in [-1, 1).
    pub(super) fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

pub(super) fn rope_tables(cap: usize) -> (Vec<f32>, Vec<f32>) {
    let mut cs = vec![0f32; cap * 32];
    let mut sn = vec![0f32; cap * 32];
    for p in 0..cap {
        for i in 0..32 {
            let angle = p as f64 * 10_000f64.powf(-2.0 * i as f64 / 64.0);
            cs[p * 32 + i] = angle.cos() as f32;
            sn[p * 32 + i] = angle.sin() as f32;
        }
    }
    (cs, sn)
}

/// One SWA attention call over `rows` query rows. `kv` is the ring `[slots][ring][576]` of bf16 bits (512 latent, 64 rope).
#[derive(Clone)]
pub struct Case {
    pub rows: usize,
    pub heads: usize,
    pub window: usize,
    pub ring: usize,
    pub slots: usize,
    /// `[rows][heads][256]`, fp16-valued (the q_b output).
    pub q: Vec<f32>,
    /// `[rows][heads][512]`, fp32 (the uk kernel's output).
    pub ql: Vec<f32>,
    pub sinks: Vec<f32>,
    pub cs: Vec<f32>,
    pub sn: Vec<f32>,
    pub slot_of: Vec<usize>,
    pub pos: Vec<i32>,
    pub kv: Vec<u16>,
}

impl Case {
    fn key_row(&self, slot: usize, keypos: usize) -> &[u16] {
        let at = (slot * self.ring + keypos % self.ring) * 576;
        &self.kv[at..at + 576]
    }
}

/// A random case: `rows` = `(slot, position)` pairs, random fp16 queries and bf16 ring entries.
pub fn case(seed: u64, heads: usize, rows: &[(usize, i32)], sinks: Vec<f32>, slots: usize) -> Case {
    let mut g = Rng(seed | 1);
    let cap = rows.iter().map(|&(_, p)| p.max(0) as usize + 1).max().unwrap_or(1);
    let (cs, sn) = rope_tables(cap);
    let q = (0..rows.len() * heads * 256).map(|_| f16r(2.0 * g.uniform())).collect();
    let ql = (0..rows.len() * heads * 512).map(|_| 2.0 * g.uniform()).collect();
    let kv = (0..slots * RING * 576).map(|_| bf16_bits(4.0 * g.uniform())).collect();
    Case {
        rows: rows.len(),
        heads,
        window: WINDOW,
        ring: RING,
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

/// Overwrite every ring entry that no row's window names with a quiet NaN: a masked or expired read would show up as NaN.
pub(super) fn poison_unreferenced(c: &mut Case) {
    let mut named = vec![false; c.slots * c.ring];
    for r in 0..c.rows {
        let p = c.pos[r];
        if p < 0 {
            continue;
        }
        let p = p as usize;
        for kp in (p + 1).saturating_sub(c.window)..=p {
            named[c.slot_of[r] * c.ring + kp % c.ring] = true;
        }
    }
    for (i, &used) in named.iter().enumerate() {
        if !used {
            for x in &mut c.kv[i * 576..(i + 1) * 576] {
                *x = 0x7FC0;
            }
        }
    }
}

/// `hy4_mla_attn_kernel` with q4 == NULL in fp32: per-key online softmax, the sink in the denominator. Values before the
/// fp16 store.
pub fn scalar_f32(c: &Case) -> Vec<f32> {
    let mut out = vec![0f32; c.rows * c.heads * 512];
    for r in 0..c.rows {
        let p = c.pos[r];
        if p < 0 {
            continue;
        }
        let p = p as usize;
        let s = c.slot_of[r];
        let lo = (p + 1).saturating_sub(c.window);
        for h in 0..c.heads {
            let base = r * c.heads + h;
            let ql = &c.ql[base * 512..base * 512 + 512];
            let qr = rope_query_f32(c, base, p);
            let mut m = -1e30f32;
            let mut norm = 0f32;
            let mut acc = [0f32; 512];
            for kp in lo..=p {
                let row = c.key_row(s, kp);
                let mut part = 0f32;
                for cc in 0..512 {
                    part = ql[cc].mul_add(bf16_to_f32(row[cc]), part);
                }
                for j in 0..64 {
                    part = qr[j].mul_add(bf16_to_f32(row[512 + j]), part);
                }
                let score = part * 0.0625;
                let nm = m.max(score);
                let rescale = (m - nm).exp();
                let ev = (score - nm).exp();
                norm = norm * rescale + ev;
                m = nm;
                for cc in 0..512 {
                    acc[cc] = ev.mul_add(bf16_to_f32(row[cc]), acc[cc] * rescale);
                }
            }
            let sink = c.sinks[h];
            let gm = sink.max(m);
            let ws = if norm > 0.0 { (m - gm).exp() } else { 0.0 };
            let gnorm = (sink - gm).exp() + norm * ws;
            for cc in 0..512 {
                out[base * 512 + cc] = acc[cc] * ws / gnorm.max(1e-30);
            }
        }
    }
    out
}

/// The exact attention in f64: softmax over the window with the sink in the denominator. No intermediate rounding.
pub fn reference_f64(c: &Case) -> Vec<f64> {
    let mut out = vec![0f64; c.rows * c.heads * 512];
    for r in 0..c.rows {
        let p = c.pos[r];
        if p < 0 {
            continue;
        }
        let p = p as usize;
        let s = c.slot_of[r];
        let lo = (p + 1).saturating_sub(c.window);
        for h in 0..c.heads {
            let base = r * c.heads + h;
            let ql: Vec<f64> = c.ql[base * 512..base * 512 + 512].iter().map(|&x| x as f64).collect();
            let qr = rope_query_f64(c, base, p);
            let mut scores = Vec::with_capacity(p - lo + 1);
            for kp in lo..=p {
                let row = c.key_row(s, kp);
                let mut dot = 0f64;
                for cc in 0..512 {
                    dot += ql[cc] * bf16_to_f32(row[cc]) as f64;
                }
                for j in 0..64 {
                    dot += qr[j] * bf16_to_f32(row[512 + j]) as f64;
                }
                scores.push(dot * 0.0625);
            }
            let sink = c.sinks[h] as f64;
            let gm = scores.iter().fold(sink, |m, &x| m.max(x));
            let mut denom = (sink - gm).exp();
            let mut acc = vec![0f64; 512];
            for (i, &sc) in scores.iter().enumerate() {
                let w = (sc - gm).exp();
                denom += w;
                let row = c.key_row(s, lo + i);
                for cc in 0..512 {
                    acc[cc] += w * bf16_to_f32(row[cc]) as f64;
                }
            }
            for cc in 0..512 {
                out[base * 512 + cc] = acc[cc] / denom;
            }
        }
    }
    out
}

/// `hy4_mla_swa_flash_kernel` on the CPU: one block per (row, 16-head group), 16-key tiles, WMMA-ordered fp32 products over
/// the hi and lo fp16 parts, the sink-aware finalise. Values before the fp16 store.
pub fn flash_f32(c: &Case) -> Vec<f32> {
    assert_eq!(c.heads % 16, 0, "the kernel runs whole 16-head groups");
    let mut out = vec![0f32; c.rows * c.heads * 512];
    for r in 0..c.rows {
        if c.pos[r] < 0 {
            continue;
        }
        for h0 in (0..c.heads).step_by(16) {
            flash_block(c, r, h0, &mut out);
        }
    }
    out
}

/// Index loops below mirror the kernel's per-lane and per-tile indexing one-to-one, for side-by-side review with the .cu.
#[allow(clippy::needless_range_loop)]
fn flash_block(c: &Case, r: usize, h0: usize, out: &mut [f32]) {
    let p = c.pos[r] as usize;
    let s = c.slot_of[r];
    // sQh / sQl: the 16 queries' latent and rotated rope parts, each split into fp16 hi and lo.
    let mut qh = [[0f32; 576]; 16];
    let mut ql_lo = [[0f32; 576]; 16];
    for hh in 0..16 {
        let base = r * c.heads + h0 + hh;
        for cc in 0..512 {
            let (hi, lo) = split(c.ql[base * 512 + cc]);
            qh[hh][cc] = hi;
            ql_lo[hh][cc] = lo;
        }
        let qr = rope_query_f32(c, base, p);
        for j in 0..64 {
            let (hi, lo) = split(qr[j]);
            qh[hh][512 + j] = hi;
            ql_lo[hh][512 + j] = lo;
        }
    }
    // The window [lo..p]: causal, at most `window` keys, walked in 16-key tiles.
    let lo = (p + 1).saturating_sub(c.window);
    let nkeys = p - lo + 1;
    let ntiles = nkeys.div_ceil(16);
    let mut sm = [-1e30f32; 16];
    let mut sl = [0f32; 16];
    let mut so = vec![[0f32; 512]; 16];
    for t in 0..ntiles {
        // (a) stage the tile: bf16 -> fp16 with saturation. Keys past p are zero.
        let mut sk = [[0f32; 576]; 16];
        for j in 0..16 {
            if t * 16 + j < nkeys {
                let row = c.key_row(s, lo + t * 16 + j);
                for cc in 0..576 {
                    sk[j][cc] = sat_h(bf16_to_f32(row[cc]));
                }
            }
        }
        // (b) S partials: warp w takes k-steps [9w, 9w+9); each step is a hi MMA then a lo MMA.
        let mut part = [[[0f32; 16]; 16]; 4];
        for w in 0..4 {
            for kt in w * 9..w * 9 + 9 {
                let kk = kt * 16;
                for hh in 0..16 {
                    for j in 0..16 {
                        let acc = mma16(part[w][hh][j], &qh[hh][kk..kk + 16], &sk[j][kk..kk + 16]);
                        part[w][hh][j] = mma16(acc, &ql_lo[hh][kk..kk + 16], &sk[j][kk..kk + 16]);
                    }
                }
            }
        }
        // (c) scores: sum the four partials, scale by 1/16, mask keys past p.
        let mut sc = [[0f32; 16]; 16];
        for hh in 0..16 {
            for j in 0..16 {
                let v = ((part[0][hh][j] + part[1][hh][j]) + part[2][hh][j]) + part[3][hh][j];
                sc[hh][j] = if t * 16 + j < nkeys { v * 0.0625 } else { -1e30 };
            }
        }
        // (d) online softmax, one head at a time: new max, P = exp(S - max) in place, running sum, rescale factor.
        let mut scale = [0f32; 16];
        for hh in 0..16 {
            let mut tmax = -1e30f32;
            for j in 0..16 {
                tmax = tmax.max(sc[hh][j]);
            }
            let mold = sm[hh];
            let mnew = mold.max(tmax);
            scale[hh] = (mold - mnew).exp();
            let mut lsum = 0f32;
            for j in 0..16 {
                let pv = if t * 16 + j < nkeys { (sc[hh][j] - mnew).exp() } else { 0.0 };
                sc[hh][j] = pv;
                lsum += pv;
            }
            sm[hh] = mnew;
            sl[hh] = sl[hh] * scale[hh] + lsum;
        }
        // (e) O = O * scale + P V, with P split hi + lo and V the tile's 512 latent columns.
        let mut ph = [[0f32; 16]; 16];
        let mut pl = [[0f32; 16]; 16];
        for hh in 0..16 {
            for j in 0..16 {
                let (hi, lo) = split(sc[hh][j]);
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
                let acc = mma16(so[hh][cc] * scale[hh], &ph[hh], &vcol);
                so[hh][cc] = mma16(acc, &pl[hh], &vcol);
            }
        }
    }
    // Finalise as the kernel does: the sink joins the denominator, ov = O * ws / max(gnorm, 1e-30).
    for hh in 0..16 {
        let sink = c.sinks[h0 + hh];
        let gm = sink.max(sm[hh]);
        let wsc = if sl[hh] > 0.0 { (sm[hh] - gm).exp() } else { 0.0 };
        let gnorm = (sink - gm).exp() + sl[hh] * wsc;
        let factor = wsc / gnorm.max(1e-30);
        let base = r * c.heads + h0 + hh;
        for cc in 0..512 {
            out[base * 512 + cc] = so[hh][cc] * factor;
        }
    }
}

/// `hy4_mla_uk_kernel_tc` at `rows_per_block` rows per block (16 before G3.3, 64 after). The element (row, head, col) is the
/// same 192-deep sum in the same k order at either tiling. Returns `(ql, kv_b tile loads, outputs written)`.
pub fn uk_tiled(q: &[f32], uk: &[f32], rows: usize, heads: usize, rows_per_block: usize) -> (Vec<f32>, usize, usize) {
    let mut ql = vec![f32::NAN; rows * heads * 512];
    let (mut loads, mut written) = (0usize, 0usize);
    for h in 0..heads {
        for by in 0..rows.div_ceil(rows_per_block) {
            for bx in 0..8 {
                loads += 192 / 16; // one 16 x 64 kv_b slice per k-step
                let (r0, r1) = (by * rows_per_block, ((by + 1) * rows_per_block).min(rows));
                for row in r0..r1 {
                    for n in 0..64 {
                        let col = bx * 64 + n;
                        let mut acc = 0f32;
                        for kt in (0..192).step_by(16) {
                            let mut t = 0f32;
                            for k in 0..16 {
                                t += q[(row * heads + h) * 256 + kt + k] * uk[(h * 192 + kt + k) * 512 + col];
                            }
                            acc += t;
                        }
                        ql[(row * heads + h) * 512 + col] = acc;
                        written += 1;
                    }
                }
            }
        }
    }
    (ql, loads, written)
}

/// `hy4_mla_uvt_gate_tc` at `rows_per_block` rows per block: `(ov @ uvt) * sigmoid(gate)`, zero for `pos < 0`, fp16 out.
/// Returns `(out, kv_b tile loads, outputs written)`.
pub fn uvt_gate_tiled(
    ov: &[f32],
    uvt: &[f32],
    gate: &[f32],
    pos: &[i32],
    rows: usize,
    heads: usize,
    rows_per_block: usize,
) -> (Vec<f32>, usize, usize) {
    let mut out = vec![f32::NAN; rows * heads * 256];
    let (mut loads, mut written) = (0usize, 0usize);
    for h in 0..heads {
        for by in 0..rows.div_ceil(rows_per_block) {
            for bx in 0..4 {
                loads += 512 / 16;
                let (r0, r1) = (by * rows_per_block, ((by + 1) * rows_per_block).min(rows));
                for row in r0..r1 {
                    for n in 0..64 {
                        let col = bx * 64 + n;
                        let mut acc = 0f32;
                        for kt in (0..512).step_by(16) {
                            let mut t = 0f32;
                            for k in 0..16 {
                                t += ov[(row * heads + h) * 512 + kt + k] * uvt[(h * 512 + kt + k) * 256 + col];
                            }
                            acc += t;
                        }
                        let g = gate[(row * heads + h) * 256 + col];
                        let val = if pos[row] < 0 { 0.0 } else { acc * (1.0 / (1.0 + (-g).exp())) };
                        out[(row * heads + h) * 256 + col] = f16r(val);
                        written += 1;
                    }
                }
            }
        }
    }
    (out, loads, written)
}

/// Exact f64 `(ov @ uvt) * sigmoid(gate)` (zero for `pos < 0`), the reference for [`uvt_gate_tiled`].
fn uvt_gate_f64(ov: &[f32], uvt: &[f32], gate: &[f32], pos: &[i32], rows: usize, heads: usize) -> Vec<f64> {
    let mut out = vec![0f64; rows * heads * 256];
    for row in 0..rows {
        for h in 0..heads {
            for col in 0..256 {
                if pos[row] < 0 {
                    continue;
                }
                let mut acc = 0f64;
                for k in 0..512 {
                    acc += ov[(row * heads + h) * 512 + k] as f64 * uvt[(h * 512 + k) * 256 + col] as f64;
                }
                let g = gate[(row * heads + h) * 256 + col] as f64;
                out[(row * heads + h) * 256 + col] = acc / (1.0 + (-g).exp());
            }
        }
    }
    out
}

/// The stored fp16 value must be within one fp16 ULP, at the vector's largest magnitude `scale`, of the exact value. Entries
/// much smaller than `scale` cannot be held to their own ULP: the fp32 accumulation error is absolute, relative to `scale`.
pub(super) fn assert_within_one_fp16_ulp_at_scale(stored: f32, exact: f64, scale: f64, what: &str) {
    let exact16 = f16_to_f64(f64_to_f16(exact));
    let tol = ulp16(scale);
    assert!(
        (stored as f64 - exact16).abs() <= tol,
        "{what}: stored {stored}, exact {exact} (fp16 {exact16}), tolerance {tol:e} at row scale {scale:e}"
    );
}

/// Runs the flash kernel and the scalar kernel on `c`, checks both against the f64 reference at fp32 accuracy (absolute
/// error at most 1e-5 of each row's largest exact value), and checks every stored fp16 value is within one fp16 ULP at
/// that scale of the exact result. Returns the fp32 flash values.
fn check_flash(c: &Case, what: &str) -> Vec<f32> {
    let got = flash_f32(c);
    let scalar = scalar_f32(c);
    let exact = reference_f64(c);
    let (mut worst_flash, mut worst_scalar) = (0f64, 0f64);
    for r in 0..c.rows {
        for h in 0..c.heads {
            let base = (r * c.heads + h) * 512;
            let scale = exact[base..base + 512].iter().fold(1e-3f64, |m, x| m.max(x.abs()));
            for cc in 0..512 {
                let e = exact[base + cc];
                let f = got[base + cc] as f64;
                let sv = scalar[base + cc] as f64;
                worst_flash = worst_flash.max((f - e).abs() / scale);
                worst_scalar = worst_scalar.max((sv - e).abs() / scale);
                assert!((f - e).abs() <= 1e-5 * scale, "{what}: flash row {r} head {h} col {cc}: {f} vs exact {e}");
                assert!((sv - e).abs() <= 1e-5 * scale, "{what}: scalar row {r} head {h} col {cc}: {sv} vs exact {e}");
                assert_within_one_fp16_ulp_at_scale(f16r(got[base + cc]), e, scale, what);
            }
        }
    }
    eprintln!("{what}: max |error| / row scale: flash {worst_flash:.2e}, scalar {worst_scalar:.2e}");
    got
}

pub(super) fn sinks_mixed(heads: usize) -> Vec<f32> {
    (0..heads).map(|h| if h % 3 == 0 { -1e9 } else { -4.0 + (h as f32) * 0.37 }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_rounding_split_and_saturation_follow_the_kernel_rules() {
        // round-to-nearest-even, overflow at 65520, subnormal steps of 2^-24
        assert_eq!(f16r(1.0), 1.0);
        assert_eq!(f16r(65519.0), 65504.0);
        assert!(f16r(65520.0).is_infinite());
        assert_eq!(f16r(2f32.powi(-24)), 2f32.powi(-24));
        // hi + lo recovers an fp32 value to about 2^-22 relative, for magnitudes where fp16 keeps its normal range
        let mut g = Rng(0x9E37_79B9_7F4A_7C15);
        let mut checked = 0;
        for _ in 0..20_000 {
            let x = g.uniform() * 300.0;
            if x.abs() < 2f32.powi(-10) {
                continue;
            }
            let (hi, lo) = split(x);
            assert!((x - (hi + lo)).abs() <= x.abs() * 2f32.powi(-21), "x = {x}");
            assert!((lo.abs() as f64) <= ulp16(hi as f64), "lo must stay within one ULP of hi");
            checked += 1;
        }
        assert!(checked > 19_000);
        // the kernels clamp to +-65504 rather than storing inf
        assert_eq!(sat_h(1e9), 65504.0);
        assert_eq!(sat_h(-1e9), -65504.0);
    }

    #[test]
    fn every_bf16_key_value_converts_exactly_to_fp16_inside_the_fp16_range() {
        for b in 0..=u16::MAX {
            let x = bf16_to_f32(b);
            if !x.is_finite() {
                continue;
            }
            let a = x.abs();
            if (2f32.powi(-14)..=65504.0).contains(&a) {
                assert_eq!(sat_h(x), x, "bf16 bits {b:#06x}");
            } else if a > 65504.0 {
                assert_eq!(sat_h(x), x.signum() * 65504.0, "bf16 bits {b:#06x}");
            }
        }
    }

    #[test]
    fn uk_64row_tiles_cover_every_output_once_and_compute_the_16row_bits() {
        let (rows, heads) = (70usize, 2usize);
        let mut g = Rng(7);
        let q: Vec<f32> = (0..rows * heads * 256).map(|_| f16r(g.uniform())).collect();
        let uk: Vec<f32> = (0..heads * 192 * 512).map(|_| f16r(g.uniform())).collect();
        let (ql16, _, written16) = uk_tiled(&q, &uk, rows, heads, 16);
        let (ql64, _, written64) = uk_tiled(&q, &uk, rows, heads, 64);
        let want = rows * heads * 512;
        assert_eq!((written16, written64), (want, want), "every output is written exactly once");
        assert!(ql64.iter().all(|x| !x.is_nan()));
        assert!(ql64 == ql16, "the 64-row tiling must compute the same bits as the 16-row tiling");
        for row in [0usize, 63, 64, 69] {
            for h in 0..heads {
                for col in [0usize, 63, 64, 511] {
                    let mut exact = 0f64;
                    for d in 0..192 {
                        exact += q[(row * heads + h) * 256 + d] as f64 * uk[(h * 192 + d) * 512 + col] as f64;
                    }
                    let got = ql64[(row * heads + h) * 512 + col] as f64;
                    assert!((got - exact).abs() <= 1e-4 * exact.abs().max(1.0), "row {row} head {h} col {col}");
                }
            }
        }
    }

    #[test]
    fn uk_64row_tiling_reads_a_quarter_of_the_kv_b_tiles_per_128_rows() {
        let q = vec![0f32; 128 * 2 * 256];
        let uk = vec![0f32; 2 * 192 * 512];
        let (_, loads16, _) = uk_tiled(&q, &uk, 128, 2, 16);
        let (_, loads64, _) = uk_tiled(&q, &uk, 128, 2, 64);
        assert_eq!(loads16, 4 * loads64, "8 row tiles of 16 versus 2 of 64: the kv_b slices are read 4x less");
    }

    #[test]
    fn uvt_gate_64row_tiles_match_16row_bits_and_the_f64_reference_within_one_fp16_ulp() {
        let (rows, heads) = (70usize, 2usize);
        let mut g = Rng(13);
        let ov: Vec<f32> = (0..rows * heads * 512).map(|_| f16r(g.uniform())).collect();
        let uvt: Vec<f32> = (0..heads * 512 * 256).map(|_| f16r(g.uniform())).collect();
        let gate: Vec<f32> = (0..rows * heads * 256).map(|_| f16r(2.0 * g.uniform())).collect();
        let mut pos: Vec<i32> = (0..rows as i32).collect();
        pos[5] = -1; // a padding row must store zeros
        let (o16, _, w16) = uvt_gate_tiled(&ov, &uvt, &gate, &pos, rows, heads, 16);
        let (o64, loads64, w64) = uvt_gate_tiled(&ov, &uvt, &gate, &pos, rows, heads, 64);
        let want = rows * heads * 256;
        assert_eq!((w16, w64), (want, want));
        assert_eq!(loads64, heads * 2 * 4 * (512 / 16), "2 row tiles x 4 column blocks x 32 k-steps per head");
        assert!(o64 == o16, "the 64-row tiling must store the same fp16 bits");
        let exact = uvt_gate_f64(&ov, &uvt, &gate, &pos, rows, heads);
        for (got, want) in o64.chunks(256).zip(exact.chunks(256)) {
            let scale = want.iter().fold(1e-3f64, |m, x| m.max(x.abs()));
            for (&g, &e) in got.iter().zip(want) {
                assert_within_one_fp16_ulp_at_scale(g, e, scale, "uvt gate");
            }
        }
    }

    #[test]
    fn swa_flash_matches_the_f64_reference_across_ring_wrap_tile_tails_and_causal_limits() {
        // Positions: across the ring boundary (1100 wraps 1024), a 2-tile window (17), a full 512-key window (511), and a
        // window that starts exactly at a ring boundary (1023 -> lo 512).
        let rows = [(0usize, 1100i32), (0, 17), (0, 511), (0, 1023)];
        let c = case(101, 16, &rows, sinks_mixed(16), 1);
        check_flash(&c, "ring wrap / tiles / full window");
    }

    #[test]
    fn swa_flash_handles_several_slots_padding_rows_and_real_head_counts() {
        // Two slots interleaved, one padding row (pos < 0, zeros), and a 64-head layer as in the pack's SWA layers.
        let rows = [(0usize, 40i32), (1, 600), (0, 41), (1, -1)];
        let c = case(202, 32, &rows, sinks_mixed(32), 2);
        let got = check_flash(&c, "two slots + padding");
        assert!(got[3 * 32 * 512..].iter().all(|&x| x == 0.0), "a padding row stores zeros");
        let c64 = case(303, 64, &[(0usize, 520i32)], sinks_mixed(64), 1);
        check_flash(&c64, "64 heads");
    }

    #[test]
    fn swa_flash_never_reads_keys_past_the_causal_limit_or_before_the_window() {
        // Rows 5 and 6 of one slot and a row at 1200: every ring entry no window names is NaN, and the output must not move.
        let rows = [(0usize, 5i32), (0, 6), (0, 1200)];
        let clean = case(41, 16, &rows, sinks_mixed(16), 1);
        let mut poisoned = clean.clone();
        poison_unreferenced(&mut poisoned);
        assert!(poisoned.kv.contains(&0x7FC0), "the test must actually poison something");
        let a = flash_f32(&clean);
        let b = flash_f32(&poisoned);
        assert!(b.iter().all(|x| x.is_finite()), "a masked or expired NaN reached the output");
        assert!(a == b, "masked or expired ring entries changed the output");
        assert!(scalar_f32(&clean) == scalar_f32(&poisoned));
    }

    #[test]
    fn swa_flash_sink_absorbs_the_window_when_it_dominates_and_vanishes_when_negligible() {
        let rows = [(0usize, 300i32)];
        let mut c = case(51, 16, &rows, vec![60.0; 16], 1);
        let absorbed = flash_f32(&c);
        assert!(absorbed.iter().all(|x| x.abs() < 1e-9), "a sink 50+ above every score takes the whole mass");
        c.sinks = vec![-1e9; 16];
        check_flash(&c, "negligible sink equals no sink");
        c.sinks = vec![0.0; 16];
        let with_zero = flash_f32(&c);
        assert!(with_zero.iter().zip(&absorbed).any(|(a, b)| (a - b).abs() > 1e-3), "a zero sink must change the output");
    }
}
