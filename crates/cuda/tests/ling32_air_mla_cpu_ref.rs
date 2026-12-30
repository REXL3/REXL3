//! The Gated-MLA kernels at the Ling-3.2-Air shape against the same f64 reference transcription of
//! `BailingMoeV3MultiLatentAttention` that `tests/ling_mla_attn.rs` uses: 32 heads (not Ling-3.1's 64), hidden 2560 (not 4096),
//! latent 512, `qk_nope_head_dim` 128, `qk_rope_head_dim` 64, `v_head_dim` 128, `mrope_section` [8, 12, 12].
//!
//! Every other numeric MLA test passes 64 heads and hidden 4096; the only 32-head call in the suite is a launcher refusal with no
//! output comparison, so the Air shape's absorb, attend, expand and head-wise gate were evidenced only by live output. This test
//! runs both tensor-core routes over that shape:
//!
//!   * `mla_gated_rows_tc` (the 1-D position table: what a text prompt reads), and
//!   * `mla_gated_rows_tc_prerot_rope` with per-row tables and a real three-axis M-RoPE triple per row (what the VL model stages
//!     before each call, `model::stage_rope_rows`),
//!
//! and compares each with the f64 oracle (cosine >= 0.9999 and a bounded per-element deviation, the bar `ling_mla_attn.rs` sets).
//!
//! Run on a GPU box:
//!   cargo test --release -p gb-cuda --test ling32_air_mla_cpu_ref -- --ignored --nocapture --test-threads=1
#![cfg(not(gb_no_cuda))]

mod common;

use common::Rng;
use gb_cuda::attention::{BlockTable, RowIndex};
use gb_cuda::exl3_linear::Dtype;
use gb_cuda::ling_mla_attn as tc;
use gb_cuda::ling_mla_attn::SPLIT_WS_BYTES;
use gb_cuda::mla_gated::{self as mg, MlaGatedCache, MlaGatedWeights, RowRope};
use gb_cuda::rt::{DevBuf, Stream};

/// Heads of the Air checkpoint (Ling-3.1 uses 64).
const NH: usize = 32;
/// The text hidden size: the gate's `x . g_proj[h]` width.
const HIDDEN: usize = 2560;
/// `kv_lora_rank`: the latent width.
const DC: usize = 512;
/// `v_head_dim` / `qk_nope_head_dim`.
const DN: usize = 128;
/// `qk_rope_head_dim`.
const ROPE: usize = 64;
/// The rope's inverse-frequency pairs a row rotates.
const PAIRS: usize = ROPE / 2;
/// `mrope_section` of `testdata/ling32_air/config.json`.
const SECTION: [usize; 3] = [8, 12, 12];
const ROPE_THETA: f64 = 6_000_000.0;
/// `1 / sqrt(qk_head_dim)` = `1 / sqrt(192)`, the reference's softmax scale.
const SM_SCALE: f64 = 0.07216878364870322;

fn bf(v: f32) -> u16 {
    gb_cuda::num::f32_to_bf16(v)
}
fn bf16s(rng: &mut Rng, n: usize, scale: f32) -> Vec<u16> {
    (0..n).map(|_| bf(rng.uniform(-1.0, 1.0) * scale)).collect()
}
fn f16s(rng: &mut Rng, n: usize, scale: f32) -> Vec<u16> {
    (0..n).map(|_| gb_exl3::f16::f64_to_f16((rng.uniform(-1.0, 1.0) * scale) as f64)).collect()
}
fn to_f64_bf16(v: &[u16]) -> Vec<f64> {
    v.iter().map(|&x| gb_cuda::num::bf16_to_f32(x) as f64).collect()
}
fn to_f64_f16(v: &[u16]) -> Vec<f64> {
    v.iter().map(|&x| gb_exl3::f16::f16_to_f64(x)).collect()
}

/// The axis a frequency pair reads, as `rope::pair_axes`: the first `H + W` pairs alternate H (even) / W (odd), the last `T` are T.
fn pair_axes(section: [usize; 3]) -> Vec<usize> {
    let [t, h, w] = section;
    let mut out = Vec::with_capacity(t + h + w);
    for j in 0..h + w {
        out.push(if j % 2 == 0 { 1 } else { 2 });
    }
    out.extend(std::iter::repeat_n(0, t));
    out
}

/// The rope angles of one row's (T, H, W) triple: `rope::rows` with the section, the default (no YaRN) inverse frequencies.
fn row_angles(triple: [i64; 3], inv: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let axes = pair_axes(SECTION);
    let mut cos = Vec::with_capacity(PAIRS);
    let mut sin = Vec::with_capacity(PAIRS);
    for i in 0..PAIRS {
        let a = triple[axes[i]] as f64 * inv[i];
        cos.push(a.cos());
        sin.push(a.sin());
    }
    (cos, sin)
}

/// f64 reference of `BailingMoeV3MultiLatentAttention.forward` at the Air shape on rows with per-row rope angles; a
/// transcription of `tests/ling_mla_attn.rs::ref_mla` with the head count and the gate width as parameters.
#[allow(clippy::too_many_arguments)]
fn ref_mla(
    x: &[f64],
    q: &[f64],
    kv: &[f64],
    norm_w: &[f64],
    uk: &[f64],
    uvt: &[f64],
    g: &[f64],
    cos: &[Vec<f64>],
    sin: &[Vec<f64>],
) -> Vec<f64> {
    let rows = cos.len();
    let q_row = NH * (DN + ROPE);
    let mut out = vec![0.0f64; rows * NH * DN];
    for r in 0..rows {
        let (cs, sn) = (&cos[r], &sin[r]);
        let np = r + 1;
        let rot = |src: &[f64]| -> Vec<f64> {
            let mut y = vec![0.0f64; ROPE];
            for i in 0..PAIRS {
                y[i] = src[2 * i] * cs[i] - src[2 * i + 1] * sn[i];
                y[i + PAIRS] = src[2 * i] * sn[i] + src[2 * i + 1] * cs[i];
            }
            y
        };
        let mut cnorm = vec![vec![0.0f64; DC]; np];
        let mut krot = vec![vec![0.0f64; ROPE]; np];
        for j in 0..np {
            let mean_sq = (0..DC).map(|c| kv[j * (DC + ROPE) + c].powi(2)).sum::<f64>() / DC as f64;
            let inv = 1.0 / (mean_sq + 1e-6f64).sqrt();
            for c in 0..DC {
                cnorm[j][c] = kv[j * (DC + ROPE) + c] * inv * norm_w[c];
            }
            // each key row rotates by its own position's angles (the tables are per row, as the device reads them)
            let (kcs, ksn) = (&cos[j], &sin[j]);
            let mut y = vec![0.0f64; ROPE];
            let ksrc = &kv[j * (DC + ROPE) + DC..j * (DC + ROPE) + DC + ROPE];
            for i in 0..PAIRS {
                y[i] = ksrc[2 * i] * kcs[i] - ksrc[2 * i + 1] * ksn[i];
                y[i + PAIRS] = ksrc[2 * i] * ksn[i] + ksrc[2 * i + 1] * kcs[i];
            }
            krot[j] = y;
        }
        for h in 0..NH {
            let qh = &q[r * q_row + h * (DN + ROPE)..r * q_row + h * (DN + ROPE) + DN + ROPE];
            let qpass = &qh[0..DN];
            let qrot_h = rot(&qh[DN..DN + ROPE]);
            let mut qlat = vec![0.0f64; DC];
            for d in 0..DN {
                for c in 0..DC {
                    qlat[c] += qpass[d] * uk[(h * DN + d) * DC + c];
                }
            }
            let mut scores = vec![0.0f64; np];
            let mut mx = -1e300f64;
            for j in 0..np {
                let mut s = 0.0f64;
                for c in 0..DC {
                    s += qlat[c] * cnorm[j][c];
                }
                for i in 0..ROPE {
                    s += qrot_h[i] * krot[j][i];
                }
                s *= SM_SCALE;
                scores[j] = s;
                mx = mx.max(s);
            }
            let mut sum = 0.0f64;
            for j in 0..np {
                scores[j] = (scores[j] - mx).exp();
                sum += scores[j];
            }
            let mut olat = vec![0.0f64; DC];
            for j in 0..np {
                let pj = scores[j] / sum;
                for c in 0..DC {
                    olat[c] += pj * cnorm[j][c];
                }
            }
            for n in 0..DN {
                let mut v = 0.0f64;
                for c in 0..DC {
                    v += olat[c] * uvt[(h * DC + c) * DN + n];
                }
                out[r * NH * DN + h * DN + n] = v;
            }
        }
        // the head-wise sigmoid output gate: x[r] . g_proj[h]
        for h in 0..NH {
            let mut dot = 0.0f64;
            for c in 0..HIDDEN {
                dot += x[r * HIDDEN + c] * g[h * HIDDEN + c];
            }
            let gate = 1.0 / (1.0 + (-dot).exp());
            for n in 0..DN {
                out[r * NH * DN + h * DN + n] *= gate;
            }
        }
    }
    out
}

struct Harness {
    x: Vec<u16>,
    q: Vec<u16>,
    kv: Vec<u16>,
    norm_w: Vec<u16>,
    uk: Vec<u16>,
    uvt: Vec<u16>,
    g: Vec<u16>,
    /// The (T, H, W) triple of every row: distinct on the three axes, so a row table that ignored H and W (or the section) fails.
    triples: Vec<[i64; 3]>,
}

impl Harness {
    fn new(rows: usize, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let q_row = NH * (DN + ROPE);
        Self {
            x: bf16s(&mut rng, rows * HIDDEN, 0.5),
            q: bf16s(&mut rng, rows * q_row, 0.25),
            kv: bf16s(&mut rng, rows * (DC + ROPE), 0.25),
            norm_w: bf16s(&mut rng, DC, 1.0),
            uk: f16s(&mut rng, NH * DN * DC, 0.05),
            uvt: f16s(&mut rng, NH * DC * DN, 0.05),
            g: bf16s(&mut rng, NH * HIDDEN, 0.05),
            triples: (0..rows).map(|r| [r as i64, r as i64 + 7, r as i64 + 13]).collect(),
        }
    }

    fn inv_freq(&self) -> Vec<f64> {
        (0..PAIRS).map(|i| 1.0 / ROPE_THETA.powf(2.0 * i as f64 / ROPE as f64)).collect()
    }

    /// The per-row `(cos, sin)` tables the device reads, in its `[rows][PAIRS]` layout.
    fn row_tables(&self) -> (Vec<f32>, Vec<f32>) {
        let inv = self.inv_freq();
        let mut cos = Vec::with_capacity(self.triples.len() * PAIRS);
        let mut sin = Vec::with_capacity(self.triples.len() * PAIRS);
        for t in &self.triples {
            let (c, s) = row_angles(*t, &inv);
            cos.extend(c.iter().map(|v| *v as f32));
            sin.extend(s.iter().map(|v| *v as f32));
        }
        (cos, sin)
    }

    fn ref_out(&self) -> Vec<f64> {
        let inv = self.inv_freq();
        let cos: Vec<Vec<f64>> = self.triples.iter().map(|t| row_angles(*t, &inv).0).collect();
        let sin: Vec<Vec<f64>> = self.triples.iter().map(|t| row_angles(*t, &inv).1).collect();
        ref_mla(
            &to_f64_bf16(&self.x),
            &to_f64_bf16(&self.q),
            &to_f64_bf16(&self.kv),
            &to_f64_bf16(&self.norm_w),
            &to_f64_f16(&self.uk),
            &to_f64_f16(&self.uvt),
            &to_f64_bf16(&self.g),
            &cos,
            &sin,
        )
    }

    fn kv_b_full(&self) -> Vec<u16> {
        let mut kv_b = vec![0u16; NH * 2 * DN * DC];
        for h in 0..NH {
            for d in 0..DN {
                for c in 0..DC {
                    kv_b[(h * 2 * DN + d) * DC + c] = self.uk[(h * DN + d) * DC + c];
                }
            }
            for n in 0..DN {
                for c in 0..DC {
                    kv_b[(h * 2 * DN + DN + n) * DC + c] = self.uvt[(h * DC + c) * DN + n];
                }
            }
        }
        kv_b
    }

    fn weights(&self) -> MlaGatedWeights {
        let kv_b = self.kv_b_full();
        MlaGatedWeights::from_checkpoint(&kv_b, Dtype::F16, &self.g, NH, HIDDEN, Dtype::BF16).unwrap()
    }
}

/// Which route a run takes: the 1-D position table (`mla_gated_rows_tc`) or the per-row tables with M-RoPE triples
/// (`mla_gated_rows_tc_prerot_rope` with a `RowRope`).
#[derive(Clone, Copy, PartialEq)]
enum Route {
    Flat,
    Rows,
}

/// One device pipeline over a shared cache.
struct Runner {
    h: Harness,
    st: Stream,
    w: MlaGatedWeights,
    cache: MlaGatedCache,
    table: BlockTable,
    cos_b: DevBuf,
    sin_b: DevBuf,
    row_cos_host: Vec<f32>,
    row_sin_host: Vec<f32>,
    qlat: DevBuf,
    qrot: DevBuf,
    olat: DevBuf,
    gated: DevBuf,
    /// The pre-rotation partials buffer (`attend_split`'s workspace), sized for the 64-head plan: 32 heads fit.
    ws: DevBuf,
}

impl Runner {
    fn new(h: Harness, st: Stream) -> Self {
        let w = h.weights();
        let rows = h.triples.len();
        let cache = MlaGatedCache::new(8, Dtype::BF16).unwrap();
        let blocks = (0..(rows.div_ceil(8) + 1) as u32).collect::<Vec<_>>();
        let table = BlockTable::from_host(&[blocks], 16).unwrap();
        let (cos, sin) = mg::rope_tables(1024, mg::ROPE_THETA);
        let (rc, rs) = h.row_tables();
        Self {
            cos_b: DevBuf::from_slice(&cos).unwrap(),
            sin_b: DevBuf::from_slice(&sin).unwrap(),
            row_cos_host: rc,
            row_sin_host: rs,
            qlat: DevBuf::alloc(rows * NH * DC * 2).unwrap(),
            qrot: DevBuf::alloc(rows * NH * ROPE * 2).unwrap(),
            olat: DevBuf::alloc(rows * NH * DC * 2).unwrap(),
            gated: DevBuf::alloc(rows * NH * DN * 2).unwrap(),
            ws: DevBuf::alloc(SPLIT_WS_BYTES).unwrap(),
            h,
            st,
            w,
            cache,
            table,
        }
    }

    fn run(&mut self, first: usize, count: usize, route: Route) -> Vec<u16> {
        let n = count;
        let slots = vec![0i32; n];
        // the 1-D route reads the position table at each row's T position; the row route reads the tables written above
        let pos: Vec<i32> = self.h.triples[first..first + n].iter().map(|t| t[0] as i32).collect();
        let ri = RowIndex::from_host(&slots, &pos).unwrap();
        let q_row = NH * (DN + ROPE);
        let x_b = DevBuf::from_slice(&self.h.x[first * HIDDEN..first * HIDDEN + n * HIDDEN]).unwrap();
        let q_b = DevBuf::from_slice(&self.h.q[first * q_row..first * q_row + n * q_row]).unwrap();
        // The kernel contract packs each KV row at the padded 640-element KV_A_STRIDE (576 live + 64 pad).
        let mut kv_padded = vec![0u16; n * 640];
        for r in 0..n {
            let src = (first + r) * (DC + ROPE);
            kv_padded[r * 640..r * 640 + (DC + ROPE)].copy_from_slice(&self.h.kv[src..src + (DC + ROPE)]);
        }
        let kv_b = DevBuf::from_slice(&kv_padded).unwrap();
        let norm_b = DevBuf::from_slice(&self.h.norm_w).unwrap();
        // Slice the M-RoPE row table to `[first, first + n)` so chunked runs rotate each row with its own coordinates.
        let chunk_cos = DevBuf::from_slice(&self.row_cos_host[first * PAIRS..(first + n) * PAIRS]).unwrap();
        let chunk_sin = DevBuf::from_slice(&self.row_sin_host[first * PAIRS..(first + n) * PAIRS]).unwrap();
        let rope = RowRope { cos: &chunk_cos, sin: &chunk_sin, stride: PAIRS };
        match route {
            Route::Flat => tc::mla_gated_rows_tc(
                &x_b,
                &q_b,
                &kv_b,
                &norm_b,
                &self.cos_b,
                &self.sin_b,
                &self.w,
                &mut self.cache,
                &self.table,
                &ri,
                n,
                &mut self.qlat,
                &mut self.qrot,
                &mut self.olat,
                &mut self.gated,
                false,
                &self.st,
            )
            .unwrap(),
            Route::Rows => tc::mla_gated_rows_tc_split_rope(
                &x_b,
                &q_b,
                &kv_b,
                &norm_b,
                &self.cos_b,
                &self.sin_b,
                Some(rope),
                &self.w,
                &mut self.cache,
                &self.table,
                &ri,
                n,
                &mut self.qlat,
                &mut self.qrot,
                &mut self.olat,
                &mut self.gated,
                &mut self.ws,
                None,
                None,
                None,
                &self.st,
            )
            .unwrap(),
        }
        self.st.sync().unwrap();
        let mut got = vec![0u16; n * NH * DN];
        self.gated.download(&mut got).unwrap();
        got
    }
}

fn cos_sim(a: &[f64], b: &[f64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa * bb).sqrt()
}

#[test]
#[ignore = "needs a CUDA device"]
fn air_shape_mla_matches_the_cpu_reference() {
    if !gb_cuda::device_available() {
        panic!("this test needs a CUDA device: run it on the GPU box (--ignored)");
    }
    gb_cuda::rt::init_context().unwrap();
    for (rows, seed) in [(1usize, 11u64), (5, 22), (33, 33)] {
        let want = Harness::new(rows, seed).ref_out();
        for route in [Route::Flat, Route::Rows] {
            let st = Stream::new().unwrap();
            let mut r = Runner::new(Harness::new(rows, seed), st);
            let got = r.run(0, rows, route);
            let got_f = to_f64_bf16(&got);
            let cos = cos_sim(&got_f, &want);
            let mut max_d = 0.0f64;
            for (&g, &w) in got_f.iter().zip(&want) {
                max_d = max_d.max((g - w).abs());
            }
            eprintln!("{} rows={rows} seed={seed}: cosine {cos:.7}, max |diff| {max_d:.4e}", route.name());
            assert!(cos >= 0.9999, "{} rows={rows}: cosine {cos} < 0.9999 (max |diff| {max_d})", route.name());
            assert!(max_d < 0.5, "{} rows={rows}: max |diff| {max_d} is not bf16 rounding", route.name());
        }
    }
}

impl Route {
    fn name(self) -> &'static str {
        match self {
            Route::Flat => "1-D table (mla_gated_rows_tc)",
            Route::Rows => "row tables (mla_gated_rows_tc_split_rope + M-RoPE)",
        }
    }
}

/// The 32-head shape is a different launch geometry from 64 heads: a row's gated output must still be bit-identical however its
/// neighbours were chunked (P2 (a)), on both routes.
#[test]
#[ignore = "needs a CUDA device"]
fn air_shape_mla_is_row_invariant_across_chunkings() {
    if !gb_cuda::device_available() {
        panic!("this test needs a CUDA device: run it on the GPU box (--ignored)");
    }
    gb_cuda::rt::init_context().unwrap();
    for route in [Route::Flat, Route::Rows] {
        let all = {
            let st = Stream::new().unwrap();
            let mut r = Runner::new(Harness::new(40, 77), st);
            r.run(0, 40, route)
        };
        for chunks in [vec![1usize; 40], vec![7, 6, 5, 4, 3, 2, 1, 12], vec![13, 27]] {
            let st = Stream::new().unwrap();
            let mut r = Runner::new(Harness::new(40, 77), st);
            let mut first = 0usize;
            let mut cumulative = Vec::new();
            for c in chunks {
                cumulative.extend(r.run(first, c, route));
                first += c;
            }
            assert_eq!(cumulative, all, "{}: chunking differs bit-for-bit", route.name());
        }
    }
}
