//! Nemotron 3.5 Decision bidirectional prefill attention (`csrc/decision_attn.cu`).
//!
//! Unlike the causal paged attention of the generation families, a decision read is one complete prefill with no KV
//! cache: Q is fp32 `[rows][32][128]`, K and V are fp32 `[rows][8][128]`, and query row `r` attends two contiguous key
//! ranges, `0 .. shared` and `tail_start[r] .. tail_end[r]`. That is both attention layouts of the checkpoint without a
//! dense mask (`gb_model::families::nemotron_decision::mask::RowKeys` builds the ranges):
//!
//! - the accurate read: `shared = rows`, every tail empty;
//! - the packed read: `shared` is the state's length, a state row's tail is empty and a question row's tail is its own
//!   question. A later question's keys are NOT contiguous with the state, which is why a row carries a range and not one
//!   end: with one end, the second question of a packed read would attend the first.
//!
//! [`attention_host`] is the kernel's host twin: the same fp32 operations in the same order (the lane and warp sums of a
//! score, the online softmax over the keys in visiting order), so the two agree to the last place except where `expf`
//! differs between the device's and the host's math library. The kernel is the correctness-first implementation and
//! A development GB10 run of `tests/decision_kernels.rs` compared it with the twin; the component stays ungated
//! until a maintainer run on this head.

use crate::rt::{CudaError, DevBuf, Stream};

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_decision_attn_q32kv8_h128(q: *const c_void, k: *const c_void, v: *const c_void,
                                            tail_start: *const c_void, tail_end: *const c_void, out: *mut c_void,
                                            rows: i32, shared: i32, stream: *mut c_void) -> i32;
    }
}

pub const Q_HEADS: usize = 32;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const Q_ROW_ELEMS: usize = Q_HEADS * HEAD_DIM;
pub const KV_ROW_ELEMS: usize = KV_HEADS * HEAD_DIM;
/// Keys one block scores at once, one per warp.
pub const TILE: usize = 4;

/// Refuse key ranges the kernel must not be handed: a tail that is reversed, leaves the rows, or reaches back into the
/// shared keys (which would count those keys twice).
pub fn check_ranges(rows: usize, shared: usize, tail_start: &[u32], tail_end: &[u32]) -> Result<(), String> {
    if rows == 0 || shared == 0 || shared > rows || tail_start.len() != rows || tail_end.len() != rows {
        return Err(format!(
            "decision attention: {rows} rows, {shared} shared keys, {} and {} tail bounds",
            tail_start.len(),
            tail_end.len()
        ));
    }
    for r in 0..rows {
        let (a, b) = (tail_start[r] as usize, tail_end[r] as usize);
        if a < shared || a > b || b > rows {
            return Err(format!(
                "decision attention: row {r}'s tail {a}..{b} is not behind the {shared} shared keys of {rows} rows"
            ));
        }
    }
    Ok(())
}

/// Launch one layer's attention. `q`, `out` fp32 `[rows][32][128]`; `k`, `v` fp32 `[rows][8][128]`; `tail_start`,
/// `tail_end` u32 `[rows]` on the device, already checked with [`check_ranges`] (upload them once a read and reuse them
/// for every layer). `out` must not alias an input.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &DevBuf,
    k: &DevBuf,
    v: &DevBuf,
    tail_start: &DevBuf,
    tail_end: &DevBuf,
    out: &mut DevBuf,
    rows: usize,
    shared: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 || rows > i32::MAX as usize || shared == 0 || shared > rows {
        return Err(CudaError(1));
    }
    if q.bytes() < rows * Q_ROW_ELEMS * 4
        || out.bytes() < rows * Q_ROW_ELEMS * 4
        || k.bytes() < rows * KV_ROW_ELEMS * 4
        || v.bytes() < rows * KV_ROW_ELEMS * 4
        || tail_start.bytes() < rows * 4
        || tail_end.bytes() < rows * 4
    {
        return Err(CudaError(1));
    }
    unsafe {
        CudaError::check(ffi::gb_decision_attn_q32kv8_h128(
            q.ptr(),
            k.ptr(),
            v.ptr(),
            tail_start.ptr(),
            tail_end.ptr(),
            out.ptr(),
            rows as i32,
            shared as i32,
            st.raw(),
        ))
    }
}

/// The score of one (query head, key) pair as the kernel forms it: lane `l` sums its products over dimensions
/// `l, l + 32, ...` in order, the lanes are added by the xor butterfly 16, 8, 4, 2, 1, and the sum is scaled once.
fn score(q: &[f32], k: &[f32], head_dim: usize, softmax_scale: f32) -> f32 {
    let mut lanes = [0.0f32; 32];
    for (lane, slot) in lanes.iter_mut().enumerate() {
        let mut dot = 0.0f32;
        let mut d = lane;
        while d < head_dim {
            dot += q[d] * k[d];
            d += 32;
        }
        *slot = dot;
    }
    for m in [16usize, 8, 4, 2, 1] {
        let prev = lanes;
        for (lane, slot) in lanes.iter_mut().enumerate() {
            *slot = prev[lane] + prev[lane ^ m];
        }
    }
    lanes[0] * softmax_scale
}

/// The kernel's host twin for any head geometry (`q_heads` a multiple of `kv_heads`, `head_dim` a multiple of 32 so
/// every lane owns the same number of dimensions): `q` `[rows][q_heads][head_dim]`, `k` and `v`
/// `[rows][kv_heads][head_dim]`, the result `[rows][q_heads][head_dim]`. The served geometry is
/// `(32, 8, 128)`; the model's small CPU fixtures use others.
#[allow(clippy::too_many_arguments)]
pub fn attention_host(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    shared: usize,
    tail_start: &[u32],
    tail_end: &[u32],
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>, String> {
    if q_heads == 0 || kv_heads == 0 || q_heads % kv_heads != 0 || head_dim == 0 || head_dim % 32 != 0 {
        return Err(format!("decision attention: {q_heads} query heads over {kv_heads} KV heads of {head_dim} is not a geometry the kernel's order covers"));
    }
    let rows = tail_start.len();
    check_ranges(rows, shared, tail_start, tail_end)?;
    let (qw, kw) = (q_heads * head_dim, kv_heads * head_dim);
    if q.len() != rows * qw || k.len() != rows * kw || v.len() != rows * kw {
        return Err(format!("decision attention: {} q, {} k and {} v values for {rows} rows", q.len(), k.len(), v.len()));
    }
    let group = q_heads / kv_heads;
    let softmax_scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; rows * qw];
    for row in 0..rows {
        let (t0, t1) = (tail_start[row] as usize, tail_end[row] as usize);
        let keys = shared + (t1 - t0);
        for qh in 0..q_heads {
            let kvh = qh / group;
            let qv = &q[row * qw + qh * head_dim..row * qw + (qh + 1) * head_dim];
            let acc = &mut out[row * qw + qh * head_dim..row * qw + (qh + 1) * head_dim];
            let (mut m, mut l) = (f32::NEG_INFINITY, 0.0f32);
            for t in 0..keys {
                let key = if t < shared { t } else { t0 + (t - shared) };
                let at = key * kw + kvh * head_dim;
                let s = score(qv, &k[at..at + head_dim], head_dim, softmax_scale);
                let nm = if s > m { s } else { m };
                let a = (m - nm).exp();
                let p = (s - nm).exp();
                l = l * a + p;
                m = nm;
                for (o, &vv) in acc.iter_mut().zip(&v[at..at + head_dim]) {
                    *o *= a;
                    *o += p * vv;
                }
            }
            for o in acc.iter_mut() {
                *o /= l;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0
            })
            .collect()
    }

    /// Plain softmax attention over an explicit allowed-key list, in f64: the definition, with no order of its own.
    fn reference(q: &[f32], k: &[f32], v: &[f32], allowed: &[Vec<usize>], qh: usize, kvh: usize, hd: usize) -> Vec<f64> {
        let rows = allowed.len();
        let (qw, kw, group) = (qh * hd, kvh * hd, qh / kvh);
        let mut out = vec![0.0f64; rows * qw];
        for r in 0..rows {
            for h in 0..qh {
                let scores: Vec<f64> = allowed[r]
                    .iter()
                    .map(|&key| {
                        (0..hd).map(|d| q[r * qw + h * hd + d] as f64 * k[key * kw + (h / group) * hd + d] as f64).sum::<f64>()
                            / (hd as f64).sqrt()
                    })
                    .collect();
                let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = scores.iter().map(|s| (s - peak).exp()).collect();
                let z: f64 = w.iter().sum();
                for d in 0..hd {
                    out[r * qw + h * hd + d] =
                        allowed[r].iter().zip(&w).map(|(&key, w)| w * v[key * kw + (h / group) * hd + d] as f64).sum::<f64>() / z;
                }
            }
        }
        out
    }

    fn close(got: &[f32], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!((g as f64 - w).abs() <= 2e-5 * (1.0 + w.abs()), "element {i}: {g} vs {w}");
        }
    }

    #[test]
    fn the_accurate_layout_is_plain_bidirectional_softmax_attention() {
        let (rows, qh, kvh, hd) = (7, 32, 8, 128);
        let (q, k, v) = (fill(rows * qh * hd, 1), fill(rows * kvh * hd, 2), fill(rows * kvh * hd, 3));
        let full = vec![rows as u32; rows];
        let got = attention_host(&q, &k, &v, rows, &full, &full, qh, kvh, hd).unwrap();
        let allowed: Vec<Vec<usize>> = (0..rows).map(|_| (0..rows).collect()).collect();
        close(&got, &reference(&q, &k, &v, &allowed, qh, kvh, hd));
    }

    #[test]
    fn the_packed_layout_reads_the_state_and_the_rows_own_question_only() {
        // state rows 0..3, question A rows 3..5, question B rows 5..9
        let (rows, qh, kvh, hd) = (9, 8, 2, 64);
        let (q, k, v) = (fill(rows * qh * hd, 4), fill(rows * kvh * hd, 5), fill(rows * kvh * hd, 6));
        let tail_start = [3u32, 3, 3, 3, 3, 5, 5, 5, 5];
        let tail_end = [3u32, 3, 3, 5, 5, 9, 9, 9, 9];
        let got = attention_host(&q, &k, &v, 3, &tail_start, &tail_end, qh, kvh, hd).unwrap();
        let allowed: Vec<Vec<usize>> = (0..rows)
            .map(|r| match r {
                0..=2 => vec![0, 1, 2],
                3..=4 => vec![0, 1, 2, 3, 4],
                _ => vec![0, 1, 2, 5, 6, 7, 8],
            })
            .collect();
        close(&got, &reference(&q, &k, &v, &allowed, qh, kvh, hd));

        // question B's rows must not change when question A's keys and values do: they are not among its keys
        let (mut k2, mut v2) = (k.clone(), v.clone());
        for x in k2[3 * kvh * hd..5 * kvh * hd].iter_mut().chain(v2[3 * kvh * hd..5 * kvh * hd].iter_mut()) {
            *x = -*x * 3.0 + 0.7;
        }
        let moved = attention_host(&q, &k2, &v2, 3, &tail_start, &tail_end, qh, kvh, hd).unwrap();
        let w = qh * hd;
        assert_eq!(moved[5 * w..], got[5 * w..], "question B read question A");
        assert_eq!(moved[..3 * w], got[..3 * w], "the state read a question");
        assert_ne!(moved[3 * w..5 * w], got[3 * w..5 * w], "question A does read itself");
    }

    #[test]
    fn a_rows_output_does_not_depend_on_the_rows_beside_it() {
        // a question packed second gets the bits it gets packed alone behind the same state
        let (qh, kvh, hd) = (8, 2, 64);
        let (qw, kw) = (qh * hd, kvh * hd);
        let (q, k, v) = (fill(9 * qw, 7), fill(9 * kw, 8), fill(9 * kw, 9));
        let both =
            attention_host(&q, &k, &v, 3, &[3, 3, 3, 3, 3, 5, 5, 5, 5], &[3, 3, 3, 5, 5, 9, 9, 9, 9], qh, kvh, hd).unwrap();
        // drop question A's two rows: the state, then question B at rows 3..7
        let cut = |x: &[f32], w: usize| [&x[..3 * w], &x[5 * w..]].concat();
        let alone = attention_host(
            &cut(&q, qw),
            &cut(&k, kw),
            &cut(&v, kw),
            3,
            &[3, 3, 3, 3, 3, 3, 3],
            &[3, 3, 3, 7, 7, 7, 7],
            qh,
            kvh,
            hd,
        )
        .unwrap();
        assert_eq!(alone[3 * qw..], both[5 * qw..]);
        assert_eq!(alone[..3 * qw], both[..3 * qw]);
    }

    #[test]
    fn peaked_scores_do_not_overflow_the_online_softmax() {
        // one key far above the rest: the weights underflow to zero around it, and the output is that key's value
        let (rows, qh, kvh, hd) = (6, 4, 4, 32);
        let mut q = vec![0.0f32; rows * qh * hd];
        let mut k = vec![0.0f32; rows * kvh * hd];
        let v = fill(rows * kvh * hd, 11);
        for h in 0..qh {
            for d in 0..hd {
                q[2 * qh * hd + h * hd + d] = 40.0;
                k[4 * kvh * hd + h * hd + d] = 40.0; // the score of key 4 for row 2 is 40 * 40 * 32 / sqrt(32)
                k[1 * kvh * hd + h * hd + d] = -40.0;
            }
        }
        let full = vec![rows as u32; rows];
        let out = attention_host(&q, &k, &v, rows, &full, &full, qh, kvh, hd).unwrap();
        assert!(out.iter().all(|x| x.is_finite()));
        let w = qh * hd;
        assert_eq!(out[2 * w..3 * w], v[4 * kvh * hd..5 * kvh * hd]);
    }

    #[test]
    fn malformed_ranges_and_geometries_are_refused() {
        assert!(check_ranges(4, 2, &[2, 2, 2, 2], &[2, 2, 4, 4]).is_ok());
        assert!(check_ranges(4, 0, &[0; 4], &[0; 4]).is_err(), "no shared key");
        assert!(check_ranges(4, 5, &[5; 4], &[5; 4]).is_err(), "more shared keys than rows");
        assert!(check_ranges(4, 2, &[1, 2, 2, 2], &[2, 2, 4, 4]).is_err(), "a tail inside the shared keys");
        assert!(check_ranges(4, 2, &[2, 2, 3, 2], &[2, 2, 2, 4]).is_err(), "a reversed tail");
        assert!(check_ranges(4, 2, &[2, 2, 2, 2], &[2, 2, 4, 5]).is_err(), "a tail past the rows");
        assert!(check_ranges(4, 2, &[2, 2, 2], &[2, 2, 4, 4]).is_err());
        let z = vec![0.0f32; 4 * 64];
        assert!(attention_host(&z, &z, &z, 4, &[4; 4], &[4; 4], 2, 2, 48).is_err(), "a head width the lanes do not divide");
        assert!(
            attention_host(&z, &z, &z, 4, &[4; 4], &[4; 4], 3, 2, 32).is_err(),
            "query heads that are not groups of KV heads"
        );
        assert!(attention_host(&z[..7], &z, &z, 4, &[4; 4], &[4; 4], 2, 2, 32).is_err());
    }

    #[test]
    fn element_counts_are_the_served_geometry() {
        assert_eq!((Q_ROW_ELEMS, KV_ROW_ELEMS, Q_HEADS / KV_HEADS), (4096, 1024, 4));
    }
}
