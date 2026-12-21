//! The Gated MLA's rotary positions, on the host.
//!
//! - Inverse frequencies over `qk_rope_head_dim` (64 = 32 adjacent pairs `(2i, 2i+1)`, `rope_interleave`): `1 / theta^(2i/64)` from
//!   the config's `rope_theta`, or YaRN (`rope_scaling.rope_type == "yarn"`) with the HF `_compute_yarn_parameters` arithmetic and
//!   its attention factor `0.1 ln(factor) + 1` (or the `mscale / mscale_all_dim` ratio when both are set). The RoPE is applied to
//!   the 64-wide rope part only; `partial_rotary_factor` is not applied a second time.
//! - The MLA softmax scale: `192^-1/2`, times `m^2` with `m = 0.1 ln(factor) * mscale_all_dim + 1` under YaRN with
//!   `mscale_all_dim` (`modeling_bailing_moe_v3_vl.py` L1152-1158).
//! - Three-axis M-RoPE (`mrope_section = [T, H, W]` in pairs): pair `i` takes its position from one axis. Pairs `0..H+W`
//!   alternate H (even) and W (odd); pairs `H+W..H+W+T` take T. The reference's `apply_video_rope` gives exactly this layout.
//! - `get_rope_index`: the (T, H, W) position of every prompt token and the rope delta for the generated tokens. The
//!   transcription follows `modeling_bailing_moe_v3_vl.py` L2092-2244 (2-step temporal, body-diagonal centred spatial
//!   indices, the next text block resuming at the previous block's temporal maximum plus one).
//!
//! A flat pack's device tables stay position-indexed (`mla_gated::rope_tables`). A VL pack's are per call: `BailingModel` builds
//! one row of 32 angles per call row (`rope::rows`, from `row_positions`) and the kernels read row `r`'s angles at row `r`
//! (`row_cos`/`row_sin`), while the cache stays at the row's KV position (see `crates/cuda/csrc/mla_gated.cu`).

use super::config::{RopeScaling, Yarn};

/// The rope pairs of one head: `qk_rope_head_dim / 2`.
pub fn pairs(rope_dim: usize) -> usize {
    rope_dim / 2
}

/// Inverse frequencies (f64) and the attention scaling of a rope of width `dim`.
pub fn inv_freq(dim: usize, theta: f64, scaling: RopeScaling) -> (Vec<f64>, f64) {
    match scaling {
        RopeScaling::Default => ((0..dim / 2).map(|i| 1.0 / theta.powf((2 * i) as f64 / dim as f64)).collect(), 1.0),
        RopeScaling::Yarn(y) => yarn(dim, theta, &y),
    }
}

/// `get_mscale` of HF's YaRN: `1` at or below a factor of one, else `0.1 * mscale * ln(factor) + 1`.
pub fn get_mscale(factor: f64, mscale: f64) -> f64 {
    if factor <= 1.0 {
        1.0
    } else {
        0.1 * mscale * factor.ln() + 1.0
    }
}

fn find_correction_dim(rot: f64, dim: usize, base: f64, max_pos: f64) -> f64 {
    (dim as f64 * (max_pos / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln())
}

/// HF `_compute_yarn_parameters` (with `truncate = true`): the blended inverse frequencies and the attention factor.
pub fn yarn(dim: usize, base: f64, y: &Yarn) -> (Vec<f64>, f64) {
    let orig = y.original_max_position_embeddings as f64;
    let low = find_correction_dim(y.beta_fast, dim, base, orig).floor().max(0.0);
    let high = find_correction_dim(y.beta_slow, dim, base, orig).ceil().min((dim - 1) as f64);
    let high = if low == high { high + 0.001 } else { high };
    let half = dim / 2;
    let inv = (0..half)
        .map(|i| {
            let pos_freq = base.powf((2 * i) as f64 / dim as f64);
            let extrap = 1.0 / pos_freq;
            let interp = 1.0 / (y.factor * pos_freq);
            let ramp = (((i as f64) - low) / (high - low)).clamp(0.0, 1.0);
            let extrap_factor = 1.0 - ramp;
            interp * (1.0 - extrap_factor) + extrap * extrap_factor
        })
        .collect();
    let attention = match (y.mscale, y.mscale_all_dim) {
        (Some(m), Some(d)) if m != 0.0 && d != 0.0 => get_mscale(y.factor, m) / get_mscale(y.factor, d),
        _ => get_mscale(y.factor, 1.0),
    };
    (inv, attention)
}

/// The MLA attention scale: `qk_head_dim^-1/2`, times `m^2` under YaRN with `mscale_all_dim` (the reference scales the softmax,
/// not the rope).
pub fn softmax_scale(qk_head_dim: usize, scaling: RopeScaling) -> f64 {
    let base = 1.0 / (qk_head_dim as f64).sqrt();
    match scaling {
        RopeScaling::Yarn(Yarn { factor, mscale_all_dim: Some(d), .. }) if d != 0.0 => {
            let m = get_mscale(factor, d);
            base * m * m
        }
        _ => base,
    }
}

/// Position-indexed rope tables in the device layout of `mla_gated::rope_tables` (`cos[p * pairs + i]`, f32, the attention factor
/// folded into both, as the reference scales `cos` and `sin` by `attention_scaling`). Serves the default RoPE through the same
/// layout as YaRN; the Ling-3.1 default keeps `mla_gated::rope_tables` so its bits do not move.
pub fn position_tables(max_pos: usize, inv: &[f64], attention: f64) -> (Vec<f32>, Vec<f32>) {
    let p = inv.len();
    let mut cos = vec![0f32; max_pos * p];
    let mut sin = vec![0f32; max_pos * p];
    for pos in 0..max_pos {
        for (i, f) in inv.iter().enumerate() {
            let a = pos as f64 * f;
            cos[pos * p + i] = (a.cos() * attention) as f32;
            sin[pos * p + i] = (a.sin() * attention) as f32;
        }
    }
    (cos, sin)
}

/// The axis a frequency pair reads: 0 = T, 1 = H, 2 = W.
pub type Axis = u8;

/// The axis of each of the `sum(section)` pairs for the `[T, H, W]` section (the reference's `apply_video_rope` layout): the first
/// `H + W` pairs alternate H (even) and W (odd), the last `T` pairs are T. The reference's second half of the 64-wide rope repeats
/// this layout, so the table has `pairs(rope_dim)` entries.
pub fn pair_axes(section: [usize; 3]) -> Vec<Axis> {
    let [t, h, w] = section;
    let mut out = Vec::with_capacity(t + h + w);
    for j in 0..h + w {
        out.push(if j % 2 == 0 { 1 } else { 2 });
    }
    out.extend(std::iter::repeat_n(0, t));
    out
}

/// Rope tables for per-token positions: `cos[t * pairs + i]` and `sin[...]` (f32), `attention` folded into both. A pair reads the
/// position of its axis (`pair_axes`); with `section = None` every pair reads T, which is the one-dimensional RoPE.
pub fn rows(positions: &[[i64; 3]], section: Option<[usize; 3]>, inv: &[f64], attention: f64) -> (Vec<f32>, Vec<f32>) {
    let p = inv.len();
    let axes: Vec<Axis> = match section {
        Some(s) => pair_axes(s),
        None => vec![0; p],
    };
    assert_eq!(axes.len(), p, "the section covers every rope pair");
    let mut cos = Vec::with_capacity(positions.len() * p);
    let mut sin = Vec::with_capacity(positions.len() * p);
    for pos in positions {
        for i in 0..p {
            let angle = pos[axes[i] as usize] as f64 * inv[i];
            cos.push((angle.cos() * attention) as f32);
            sin.push((angle.sin() * attention) as f32);
        }
    }
    (cos, sin)
}

/// A prompt with image runs: `ids` are its token ids, `grids` the `(t, h, w)` patch grid of each image in order (before the 2 x 2
/// merge). Returns the `(T, H, W)` position of every token and the rope delta: the position of the next generated token is
/// `index + delta`. Text-only prompts are the identity on all three axes.
pub fn get_rope_index(
    ids: &[u32],
    grids: &[[usize; 3]],
    image_pad: u32,
    vision_start: u32,
    merge: usize,
) -> Result<(Vec<[i64; 3]>, i64), String> {
    let n = ids.len();
    let runs = (0..n.saturating_sub(1)).filter(|&j| ids[j] == vision_start && ids[j + 1] == image_pad).count();
    if runs != grids.len() {
        return Err(format!("the prompt has {runs} image run(s) and {} image grid(s)", grids.len()));
    }
    if merge == 0 {
        return Err("the spatial merge size must be positive".into());
    }
    let mut lists: Vec<[Vec<i64>; 3]> = Vec::new();
    let mut st = 0usize;
    for g in grids {
        let ed = (st..n).find(|&j| ids[j] == image_pad).ok_or("the prompt has fewer image pads than its grids")?;
        let [t, h, w] = *g;
        if h % merge != 0 || w % merge != 0 || h == 0 || w == 0 || t == 0 {
            return Err(format!("image grid {g:?} is not a whole number of {merge} x {merge} merged blocks"));
        }
        let (lt, lh, lw) = (t, h / merge, w / merge);
        let text_len = ed - st;
        // the block resumes at the previous block's temporal maximum + 1 (0 before the first)
        let st_idx = lists.last().map_or(0, |e| e[0].iter().copied().max().unwrap_or(-1) + 1);
        if text_len > 0 {
            lists.push(std::array::from_fn(|_| (0..text_len as i64).map(|i| st_idx + i).collect()));
        }
        let (mut tt, mut hh, mut ww) = (Vec::with_capacity(lt * lh * lw), Vec::new(), Vec::new());
        let base = text_len as i64 + st_idx;
        for ti in 0..lt {
            for hi in 0..lh {
                for wi in 0..lw {
                    // two steps per temporal index; the spatial indices are centred and ride on the temporal index
                    let t_idx = ti as i64 * 2 + base;
                    tt.push(t_idx);
                    hh.push(hi as i64 - (lh as i64 - 1) / 2 + t_idx);
                    ww.push(wi as i64 - (lw as i64 - 1) / 2 + t_idx);
                }
            }
        }
        lists.push([tt, hh, ww]);
        st = ed + lt * lh * lw;
    }
    if st < n {
        let st_idx = lists.last().map_or(0, |e| e[0].iter().copied().max().unwrap_or(-1) + 1);
        let text_len = n - st;
        lists.push(std::array::from_fn(|_| (0..text_len as i64).map(|i| st_idx + i).collect()));
    }
    let mut rows: [Vec<i64>; 3] = [vec![], vec![], vec![]];
    for e in &lists {
        for (r, row) in rows.iter_mut().enumerate() {
            row.extend_from_slice(&e[r]);
        }
    }
    if rows[0].len() != n {
        return Err("internal: the position rows do not cover the prompt".into());
    }
    let pos: Vec<[i64; 3]> = (0..n).map(|j| [rows[0][j], rows[1][j], rows[2][j]]).collect();
    let delta = if n == 0 { 0 } else { rows[0].iter().copied().max().unwrap_or(-1) + 1 - n as i64 };
    Ok((pos, delta))
}

/// The (T, H, W) rope position of each row of a call (3-D M-RoPE). `rope3`, when the batch carries one, holds three entries per row:
/// a prefill chunk with image rows carries a triple for every row, text rows included. Without it a row's triple is its cache
/// position plus its slot's rope delta on all three axes, which for a text token is its one-dimensional rope position. `deltas` is
/// indexed by slot.
pub fn row_positions(positions: &[i32], slots: &[i32], deltas: &[i32], rope3: Option<&[i32]>) -> Result<Vec<[i64; 3]>, String> {
    if positions.len() != slots.len() {
        return Err(format!("{} positions for {} row slots", positions.len(), slots.len()));
    }
    match rope3 {
        Some(r3) => {
            if r3.len() != 3 * positions.len() {
                return Err(format!("rope3 holds {} entries for {} rows, expected three per row", r3.len(), positions.len()));
            }
            Ok(r3.chunks_exact(3).map(|t| [t[0] as i64, t[1] as i64, t[2] as i64]).collect())
        }
        None => positions
            .iter()
            .zip(slots)
            .map(|(&p, &s)| {
                let d = *deltas.get(s as usize).ok_or_else(|| format!("slot {s} has no rope delta"))?;
                let at = (p + d) as i64;
                Ok([at, at, at])
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IP: u32 = 157157;
    const IS: u32 = 157158;
    const IE: u32 = 157159;

    fn yarn_factor2() -> Yarn {
        Yarn {
            factor: 2.0,
            original_max_position_embeddings: 131072,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: None,
            mscale_all_dim: None,
        }
    }

    fn rel(a: f64, b: f64) -> f64 {
        ((a - b) / b).abs()
    }

    #[test]
    fn position_tables_match_the_device_default_within_f32_rounding() {
        // the default RoPE through the YaRN-capable table builder agrees with the Ling-3.1 device tables
        let (inv, a) = inv_freq(64, 6e6, RopeScaling::Default);
        let (c, s) = position_tables(300, &inv, a);
        let (dc, ds) = gb_cuda::mla_gated::rope_tables(300, 6e6);
        assert_eq!(c.len(), dc.len());
        for k in 0..c.len() {
            // the device computes its inverse frequencies in f32: at position 299 the angle error is about 3e-5
            assert!((c[k] - dc[k]).abs() < 1e-4 && (s[k] - ds[k]).abs() < 1e-4, "entry {k}");
        }
    }

    #[test]
    fn default_inv_freq_is_the_theta_power_series() {
        let (inv, a) = inv_freq(64, 6e6, RopeScaling::Default);
        assert_eq!(inv.len(), 32);
        assert_eq!(a, 1.0);
        assert_eq!(inv[0], 1.0);
        // inv[1] = theta^(-2/64)
        assert!(rel(inv[1], 6e6f64.powf(-2.0 / 64.0)) < 1e-15);
        assert!(rel(inv[13], 6e6f64.powf(-26.0 / 64.0)) < 1e-15);
    }

    #[test]
    fn yarn_inv_freq_matches_the_reference_values() {
        // The reference (`airvl-mrope-ref/ref.py`, `yarn_inv_freq(64, 6e6, 2.0, 131072, 32.0, 1.0)`).
        let (inv, attention) = yarn(64, 6_000_000.0, &yarn_factor2());
        assert!(rel(inv[0], 1.0) < 1e-15, "inv[0] = {}", inv[0]);
        assert!(rel(inv[13], 0.0017635023979053841) < 1e-12, "inv[13] = {}", inv[13]);
        assert!(rel(inv[21], 1.7815919687511163e-05) < 1e-12, "inv[21] = {}", inv[21]);
        assert!(rel(inv[31], 1.3571754045394068e-07) < 1e-12, "inv[31] = {}", inv[31]);
        assert!(rel(attention, 1.0693147180559945) < 1e-14, "attention = {attention}");
    }

    #[test]
    fn yarn_low_frequencies_are_interpolated_and_high_ones_kept() {
        // beyond the correction range the blend is pure extrapolation (the default frequency) at high index, and pure
        // interpolation (divided by the factor) at low index
        let (default, _) = inv_freq(64, 6e6, RopeScaling::Default);
        let (inv, _) = yarn(64, 6e6, &yarn_factor2());
        assert!(rel(inv[31], default[31] / 2.0) < 1e-12);
        assert!(rel(inv[0], default[0]) < 1e-15, "the highest frequency is unchanged");
    }

    #[test]
    fn yarn_attention_with_mscale_pair_is_the_ratio_and_the_softmax_scale_squares_the_all_dim_one() {
        let mut y = yarn_factor2();
        y.mscale = Some(1.0);
        y.mscale_all_dim = Some(0.5);
        let (_, a) = yarn(64, 6e6, &y);
        let want = get_mscale(2.0, 1.0) / get_mscale(2.0, 0.5);
        assert!(rel(a, want) < 1e-15);
        // softmax scale: 192^-1/2 * m^2 with m = get_mscale(2, mscale_all_dim)
        let s = softmax_scale(192, RopeScaling::Yarn(y));
        let m = get_mscale(2.0, 0.5);
        assert!(rel(s, (1.0 / 192f64.sqrt()) * m * m) < 1e-15);
        assert_eq!(softmax_scale(192, RopeScaling::Default), 1.0 / 192f64.sqrt());
    }

    #[test]
    fn pair_axes_are_the_reference_apply_video_rope_layout() {
        // [8, 12, 12]: pairs 0..24 alternate H, W (H on even pairs); pairs 24..32 are T
        let a = pair_axes([8, 12, 12]);
        assert_eq!(a.len(), 32);
        for (i, &axis) in a.iter().enumerate().take(24) {
            assert_eq!(axis, if i % 2 == 0 { 1 } else { 2 }, "pair {i}");
        }
        assert!(a[24..].iter().all(|&x| x == 0));
        assert_eq!(a.iter().filter(|&&x| x == 1).count(), 12);
        assert_eq!(a.iter().filter(|&&x| x == 2).count(), 12);
        assert_eq!(a.iter().filter(|&&x| x == 0).count(), 8);
        // the fallback [12, 10, 10]: 20 interleaved pairs, then 12 T pairs (what the HF module uses today)
        let b = pair_axes([12, 10, 10]);
        assert!(b[..20].iter().enumerate().all(|(i, &x)| x == if i % 2 == 0 { 1 } else { 2 }));
        assert!(b[20..].iter().all(|&x| x == 0));
        assert_eq!(b.iter().filter(|&&x| x == 0).count(), 12);
    }

    #[test]
    fn text_positions_are_the_one_dimensional_rope() {
        let ids = [10u32, 11, 12];
        let (pos, delta) = get_rope_index(&ids, &[], IP, IS, 2).unwrap();
        assert_eq!(pos, vec![[0; 3], [1; 3], [2; 3]]);
        assert_eq!(delta, 0);
        let (inv, _) = inv_freq(64, 6e6, RopeScaling::Default);
        let (cos, _) = rows(&pos, Some([8, 12, 12]), &inv, 1.0);
        // with every axis equal the M-RoPE rows are the text RoPE rows: row 1 pair 5 = cos(1 * inv[5])
        assert_eq!(cos[32 + 5], (inv[5]).cos() as f32);
        assert_eq!(cos.len(), 3 * 32);
    }

    #[test]
    fn a_single_image_run_matches_the_reference() {
        // The reference (`ref.py` case A): text, <|vision_start|>, six <|image_pad|> (a 1 x 4 x 6 grid merged to 2 x 3), end, text.
        let ids = [10u32, 11, IS, IP, IP, IP, IP, IP, IP, IE, 12, 13];
        let (pos, delta) = get_rope_index(&ids, &[[1, 4, 6]], IP, IS, 2).unwrap();
        let want = [
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [3, 3, 2],
            [3, 3, 3],
            [3, 3, 4],
            [3, 4, 2],
            [3, 4, 3],
            [3, 4, 4],
            [4, 4, 4],
            [5, 5, 5],
            [6, 6, 6],
        ];
        assert_eq!(pos, want.to_vec());
        assert_eq!(delta, -5);
    }

    #[test]
    fn two_image_runs_chain_their_temporal_bases_as_the_reference() {
        // The reference (`ref.py` case B): text, image (1 x 4 x 4 -> 2 x 2 pads), end, text, image (1 x 6 x 4 -> 3 x 2 pads), end, text.
        let ids = [10u32, IS, IP, IP, IP, IP, IE, 11, 12, IS, IP, IP, IP, IP, IP, IP, IE, 13];
        let (pos, delta) = get_rope_index(&ids, &[[1, 4, 4], [1, 6, 4]], IP, IS, 2).unwrap();
        let want: [[i64; 3]; 18] = [
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [2, 2, 3],
            [2, 3, 2],
            [2, 3, 3],
            [3, 3, 3],
            [4, 4, 4],
            [5, 5, 5],
            [6, 6, 6],
            [7, 6, 7],
            [7, 6, 8],
            [7, 7, 7],
            [7, 7, 8],
            [7, 8, 7],
            [7, 8, 8],
            [8, 8, 8],
            [9, 9, 9],
        ];
        assert_eq!(pos, want.to_vec());
        assert_eq!(delta, -8);
    }

    #[test]
    fn a_prompt_with_the_wrong_number_of_grids_is_refused() {
        let ids = [10u32, IS, IP, IP, IE];
        assert!(get_rope_index(&ids, &[], IP, IS, 2).unwrap_err().contains("image run"));
        assert!(get_rope_index(&ids, &[[1, 2, 2], [1, 2, 2]], IP, IS, 2).unwrap_err().contains("image run"));
        assert!(get_rope_index(&ids, &[[1, 3, 2]], IP, IS, 2).unwrap_err().contains("merged"));
    }

    #[test]
    fn generated_tokens_continue_at_index_plus_delta_on_every_axis() {
        let ids = [10u32, IS, IP, IP, IP, IP, IE, 11];
        let (pos, delta) = get_rope_index(&ids, &[[1, 4, 4]], IP, IS, 2).unwrap();
        let next = pos.iter().map(|p| p[0]).max().unwrap() + 1;
        assert_eq!(next, ids.len() as i64 + delta, "the first generated token's position");
        // rope rows of a generated token use its position on all three axes
        let (inv, _) = inv_freq(64, 6e6, RopeScaling::Default);
        let gen = [[ids.len() as i64 + delta; 3]];
        let (c, _) = rows(&gen, Some([8, 12, 12]), &inv, 1.0);
        let p = (ids.len() as i64 + delta) as f64;
        assert!((c[0] as f64 - (p * inv[0]).cos()).abs() < 1e-6);
    }

    #[test]
    fn text_rows_of_a_vl_pack_are_the_position_tables_bit_for_bit() {
        // A text token's triple is (index, index, index), so its per-row rotation is the one-dimensional table's entry at its
        // position: the same f64 angle and f32 rounding. A VL pack's text rows therefore rotate exactly as a flat pack's do.
        let (inv, a) = inv_freq(64, 6e6, RopeScaling::Default);
        let (pc, ps) = position_tables(300, &inv, a);
        let positions: Vec<i32> = (0..300).collect();
        let triples = row_positions(&positions, &vec![0; 300], &[0], None).unwrap();
        let (rc, rs) = rows(&triples, Some([8, 12, 12]), &inv, a);
        assert!(rc == pc && rs == ps, "text rows must equal the position tables entry for entry");
        // and under YaRN too, with its attention factor folded in
        let (yinv, ya) = inv_freq(64, 6e6, RopeScaling::Yarn(yarn_factor2()));
        let (yc, ys) = position_tables(300, &yinv, ya);
        let (rc, rs) = rows(&triples, Some([8, 12, 12]), &yinv, ya);
        assert!(rc == yc && rs == ys, "YaRN text rows must equal the YaRN position tables");
    }

    #[test]
    fn rope3_rows_are_used_verbatim_and_the_delta_moves_the_text_rows() {
        let r3 = [5, 6, 7, 9, 9, 9];
        assert_eq!(row_positions(&[0, 1], &[0, 0], &[0], Some(&r3)).unwrap(), vec![[5, 6, 7], [9, 9, 9]]);
        // without triples: index + the slot's delta on every axis (slot 1 has delta 4)
        assert_eq!(row_positions(&[2, 3], &[0, 1], &[0, 4], None).unwrap(), vec![[2, 2, 2], [7, 7, 7]]);
        assert!(row_positions(&[0, 1], &[0, 0], &[0], Some(&r3[..5])).unwrap_err().contains("expected three per row"));
        assert!(row_positions(&[0], &[3], &[0], None).unwrap_err().contains("no rope delta"));
    }
}
