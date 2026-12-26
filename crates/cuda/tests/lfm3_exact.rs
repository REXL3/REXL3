//! LFM3-1.7B / LFM3-VL-2B custom ops: exactness contracts on the pure-Rust host mirrors (`gb_cuda::lfm3_ops::cpu`).
//!
//! These run with no CUDA device (they only call the `cpu` mirrors, which are the kernels' arithmetic in the kernels'
//! order: `csrc/lfm3_ops.cu`). What is proven here, each against an independent float64 model of the pinned reference
//! wherever the math is not self-referential:
//!
//! * row invariance (1 row vs 7 rows vs 19 rows bit for bit) of every per-row op;
//! * raw-gamma RMSNorm and the fused residual add;
//! * the zero-tail partial RoPE of `full_attention` (dims 32..63 and 96..127 strictly unchanged, 0..31 and 64..95
//!   rotated) and the full NeoX RoPE of `sliding_attention`;
//! * short conv: chain vs per-row decode, zero-replay prefix rewind, batched slots, and the **tree conv**: a degenerate
//!   tree == chain bit for bit, a random tree == serial decoding along each node's root path bit for bit, and a wrong
//!   parent fails;
//! * **tree attention** (full and 256-token sliding over the ring) == per-path serial attention bit for bit, with a
//!   wrong key in the path table failing;
//! * the per-head sigmoid output gate (exactness, head selectivity, row invariance);
//! * the vision tower: 2x2 merge-grid unshuffle / shuffle + 3x3 depthwise conv, axial 2D RoPE (h-axis and w-axis
//!   separation), per-frame bidirectional GQA, and projector LayerNorm + exact GELU.

use gb_cuda::lfm3_ops::cpu::*;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16s(&mut self, n: usize) -> Vec<u16> {
        (0..n).map(|_| f32_to_bf16(self.f32())).collect()
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

fn close(a: f32, b: f64, abs: f64, rel: f64) -> bool {
    (a as f64 - b).abs() <= abs + rel * b.abs()
}

fn f64_of(b: u16) -> f64 {
    bf16_to_f32(b) as f64
}

fn depth_of(parents: &[i32]) -> Vec<usize> {
    (0..parents.len())
        .map(|r| {
            let mut d = 0;
            let mut q = parents[r];
            while q >= 0 {
                d += 1;
                q = parents[q as usize];
            }
            d
        })
        .collect()
}

/// Root-to-node paths (root first).
fn paths_of(parents: &[i32]) -> Vec<Vec<usize>> {
    (0..parents.len())
        .map(|r| {
            let mut p = vec![r];
            let mut q = parents[r];
            while q >= 0 {
                p.push(q as usize);
                q = parents[q as usize];
            }
            p.reverse();
            p
        })
        .collect()
}

/// The `path_table` of a tree (`rows * PATH_STRIDE`, root-to-row then -1), as `crate::tree::Tree::path_table`.
fn path_table_of(parents: &[i32]) -> Vec<i32> {
    let n = parents.len();
    let mut t = vec![-1i32; n * PATH_STRIDE];
    for (r, p) in paths_of(parents).iter().enumerate() {
        for (j, &node) in p.iter().enumerate() {
            t[r * PATH_STRIDE + j] = node as i32;
        }
    }
    t
}

/// A random tree of `n` rows with depth at most `max_depth` and branching at most `max_branch`.
fn random_tree(rng: &mut Rng, n: usize, max_depth: usize, max_branch: usize) -> Vec<i32> {
    let mut parents = vec![-1i32];
    let mut depth = vec![0usize];
    let mut children = vec![0usize];
    while parents.len() < n {
        let cands: Vec<usize> = (0..parents.len()).filter(|&i| depth[i] < max_depth && children[i] < max_branch).collect();
        if cands.is_empty() {
            break;
        }
        let p = cands[rng.below(cands.len())];
        parents.push(p as i32);
        depth.push(depth[p] + 1);
        children[p] += 1;
        children.push(0);
    }
    parents
}

/// Committed paged KV with an identity block table (`block_table[slot * max_pages + p] = p`, one slot): token row of
/// position `p` is `p`.
fn committed_paged(
    rng: &mut Rng,
    _l: usize,
    kv_heads: usize,
    head_dim: usize,
    max_pages: usize,
) -> (Vec<u16>, Vec<u16>, Vec<i32>) {
    let k = rng.bf16s(max_pages * PAGE_TOKENS * kv_heads * head_dim);
    let v = rng.bf16s(max_pages * PAGE_TOKENS * kv_heads * head_dim);
    let bt: Vec<i32> = (0..max_pages as i32).collect();
    (k, v, bt)
}

extern "C" {
    // libm's double erf (test reference only).
    fn erf(x: f64) -> f64;
}

fn erf64(x: f64) -> f64 {
    unsafe { erf(x) }
}

/// Committed ring KV: one slot, positions `0 .. l` at ring rows `p % 512`.
fn committed_ring(rng: &mut Rng, l: usize, kv_heads: usize, head_dim: usize) -> (Vec<u16>, Vec<u16>) {
    let mut k = vec![0u16; RING_TOKENS * kv_heads * head_dim];
    let mut v = vec![0u16; RING_TOKENS * kv_heads * head_dim];
    let rk = rng.bf16s(l * kv_heads * head_dim);
    let rv = rng.bf16s(l * kv_heads * head_dim);
    for p in 0..l {
        for g in 0..kv_heads {
            let src = (p * kv_heads + g) * head_dim;
            let dst = ((p % RING_TOKENS) * kv_heads + g) * head_dim;
            k[dst..dst + head_dim].copy_from_slice(&rk[src..src + head_dim]);
            v[dst..dst + head_dim].copy_from_slice(&rv[src..src + head_dim]);
        }
    }
    (k, v)
}

// ---------------------------------------------------------------------------------------------- norms

#[test]
fn rmsnorm_raw_gamma_formula_and_row_invariance() {
    let (rows, dim, eps) = (19usize, 2048usize, RMS_EPS);
    let mut rng = Rng::new(0x1234_5678_9abc_def1);
    let x = rng.bf16s(rows * dim);
    let gamma = rng.bf16s(dim);
    let y19 = rmsnorm_host(&x, &gamma, rows, dim, eps);
    // 1 row and 7 rows give the same bits for those rows
    for r in 0..rows {
        let y1 = rmsnorm_host(&x[r * dim..(r + 1) * dim], &gamma, 1, dim, eps);
        assert_eq!(&y1[..], &y19[r * dim..(r + 1) * dim], "row {r} (1 row)");
    }
    let y7 = rmsnorm_host(&x[..7 * dim], &gamma, 7, dim, eps);
    assert_eq!(&y7[..], &y19[..7 * dim], "7 rows");
    // independent f64 model: raw gamma (no 1 + w), eps 1e-5, one bf16 rounding
    for r in 0..rows {
        let xr: Vec<f64> = (0..dim).map(|d| f64_of(x[r * dim + d])).collect();
        let ss: f64 = xr.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / dim as f64 + eps as f64).sqrt();
        for d in 0..dim {
            let want = xr[d] * inv * f64_of(gamma[d]);
            assert!(
                close(bf16_to_f32(y19[r * dim + d]), want, 6e-3, 8e-3),
                "row {r} dim {d}: {} vs {want}",
                bf16_to_f32(y19[r * dim + d])
            );
        }
    }
    // a gamma of 2.0 doubles the normed value (raw gamma, not 1 + w): mean of y^2 over a row ~ 4 * mean(gamma^2)
    let ones = vec![f32_to_bf16(2.0); dim];
    let y2 = rmsnorm_host(&x[..dim], &ones, 1, dim, eps);
    let ms: f64 = (0..dim).map(|d| f64_of(y2[d]).powi(2)).sum::<f64>() / dim as f64;
    assert!((ms - 4.0).abs() < 0.15, "mean y^2 with gamma = 2 is {ms}");
}

#[test]
fn rmsnorm_add_is_fused_post_norm_residual_add() {
    let (rows, dim, eps) = (19usize, 2048usize, RMS_EPS);
    let mut rng = Rng::new(0x0f0f_1111_2222_3333);
    let x = rng.bf16s(rows * dim);
    let gamma = rng.bf16s(dim);
    let resid0 = rng.bf16s(rows * dim);
    let mut resid = resid0.clone();
    rmsnorm_add_host(&x, &gamma, &mut resid, rows, dim, eps);
    let n = rmsnorm_host(&x, &gamma, rows, dim, eps);
    for i in 0..rows * dim {
        let want = f32_to_bf16(bf16_to_f32(resid0[i]) + bf16_to_f32(n[i]));
        assert_eq!(resid[i], want, "element {i}");
    }
    // row invariant
    let mut r2 = resid0[3 * dim..4 * dim].to_vec();
    rmsnorm_add_host(&x[3 * dim..4 * dim], &gamma, &mut r2, 1, dim, eps);
    assert_eq!(&r2[..], &resid[3 * dim..4 * dim]);
}

// ---------------------------------------------------------------------------------------------- norms (fused)

#[test]
fn rmsnorm_add_norm_is_bit_identical_to_rmsnorm_add_then_rmsnorm() {
    // 2048 (one 8-element block per thread: the kernel's register path), 2056 (multiple of 8 past one block: the
    // re-read path), and 100 (not a multiple of 8: the scalar path)
    let mut rng = Rng::new(0x5151_7777_9999_abcd);
    for dim in [2048usize, 2056, 100] {
        let (rows, eps) = (19usize, RMS_EPS);
        let x = rng.bf16s(rows * dim);
        let gamma1 = rng.bf16s(dim);
        let gamma2 = rng.bf16s(dim);
        let resid0 = rng.bf16s(rows * dim);
        // fused mirror
        let mut resid_f = resid0.clone();
        let normed_f = rmsnorm_add_norm_host(&x, &gamma1, &mut resid_f, &gamma2, rows, dim, eps);
        // sequential: rmsnorm_add then rmsnorm on the new residual
        let mut resid_s = resid0.clone();
        rmsnorm_add_host(&x, &gamma1, &mut resid_s, rows, dim, eps);
        let normed_s = rmsnorm_host(&resid_s, &gamma2, rows, dim, eps);
        assert_eq!(resid_f, resid_s, "dim {dim}: fused residual differs from rmsnorm_add");
        assert_eq!(normed_f, normed_s, "dim {dim}: fused norm differs from rmsnorm on the new residual");
        // row invariance: one row alone gives the same residual and normed bits as 19 rows
        for r in [0usize, 7, 18] {
            let mut rr = resid0[r * dim..(r + 1) * dim].to_vec();
            let n1 = rmsnorm_add_norm_host(&x[r * dim..(r + 1) * dim], &gamma1, &mut rr, &gamma2, 1, dim, eps);
            assert_eq!(&rr[..], &resid_f[r * dim..(r + 1) * dim], "dim {dim} row {r} residual");
            assert_eq!(&n1[..], &normed_f[r * dim..(r + 1) * dim], "dim {dim} row {r} normed");
        }
    }
}

// ---------------------------------------------------------------------------------------------- short conv

#[test]
fn conv7_chain_row_invariance_and_batched_slots() {
    let (rows, ch) = (19usize, 64usize);
    let mut rng = Rng::new(0x2468_ace0_1357_9bdf);
    let bcx = rng.bf16s(rows * 3 * ch);
    let weight = rng.bf16s(ch * CONV_K);
    let state0 = rng.bf16s(CONV_STATE * ch);
    // one sequence of 19 rows
    let mut st19 = state0.clone();
    let y19 = conv7_forward_host(&bcx, &weight, &mut st19, &[0], &[0], &[19], ch, None);
    // 7 rows then the rest: same y and state
    let mut st = state0.clone();
    let ya = conv7_forward_host(&bcx[..7 * 3 * ch], &weight, &mut st, &[0], &[0], &[7], ch, None);
    let yb = conv7_forward_host(&bcx[7 * 3 * ch..], &weight, &mut st, &[0], &[0], &[12], ch, None);
    assert_eq!(&ya[..], &y19[..7 * ch]);
    assert_eq!(&yb[..], &y19[7 * ch..]);
    assert_eq!(st, st19);
    // 1 row at a time (serial decode with the same state)
    let mut st1 = state0.clone();
    for r in 0..rows {
        let y1 = conv7_forward_host(&bcx[r * 3 * ch..(r + 1) * 3 * ch], &weight, &mut st1, &[0], &[0], &[1], ch, None);
        assert_eq!(&y1[..], &y19[r * ch..(r + 1) * ch], "row {r}");
    }
    assert_eq!(st1, st19, "state after 1-row decode");
    // batched: two sequences on slots 1 and 0 in one call == separate calls
    let s2 = rng.bf16s(CONV_STATE * ch);
    let state_b = vec![s2.clone(), state0.clone()].concat(); // slots 0 and 1
    let bcx2 = rng.bf16s(5 * 3 * ch);
    let mut sb = state_b.clone();
    let yb_ = conv7_forward_host(
        &[bcx[..3 * 3 * ch].to_vec(), bcx2.clone()].concat(),
        &weight,
        &mut sb,
        &[1, 0],
        &[0, 3],
        &[3, 5],
        ch,
        None,
    );
    let mut s_one = state0.clone();
    let y_one = conv7_forward_host(&bcx[..3 * 3 * ch], &weight, &mut s_one, &[0], &[0], &[3], ch, None);
    let mut s_two = s2.clone();
    let y_two = conv7_forward_host(&bcx2, &weight, &mut s_two, &[0], &[0], &[5], ch, None);
    assert_eq!(&yb_[..3 * ch], &y_one[..]);
    assert_eq!(&yb_[3 * ch..], &y_two[..]);
    assert_eq!(&sb[..6 * ch], &s_two[..]);
    assert_eq!(&sb[6 * ch..], &s_one[..]);
    // independent f64 model of the serial conv: u = bf16(B * x), y = bf16(C * bf16(sum_k w[k] u[t - 6 + k])), 6 rows of state
    for c in 0..4 {
        let mut h: Vec<f64> = (0..CONV_STATE).map(|k| f64_of(state0[k * ch + c])).collect();
        for t in 0..rows {
            let u = f64_of(f32_to_bf16(bf16_to_f32(bcx[(t * 3) * ch + c]) * bf16_to_f32(bcx[(t * 3 + 2) * ch + c])));
            let mut acc = 0f64;
            for k in 0..CONV_STATE {
                acc += f64_of(weight[c * CONV_K + k]) * h[k];
            }
            acc += f64_of(weight[c * CONV_K + CONV_STATE]) * u;
            let conv = f64_of(f32_to_bf16(acc as f32));
            let want = f64_of(f32_to_bf16(bf16_to_f32(bcx[(t * 3 + 1) * ch + c]) * conv as f32));
            assert_eq!(bf16_to_f32(y19[t * ch + c]) as f64, want, "t {t} c {c}");
            h.remove(0);
            h.push(u);
        }
    }
}

#[test]
fn conv7_zero_replay_rewind_matches_recomputation() {
    let (rows, ch) = (9usize, 48usize);
    let mut rng = Rng::new(0x7777_1111_3333_5555);
    let bcx = rng.bf16s(rows * 3 * ch);
    let weight = rng.bf16s(ch * CONV_K);
    let state0 = rng.bf16s(CONV_STATE * ch);
    // a speculative round of 9 rows recording the undo window
    let mut round_state = state0.clone();
    let mut undo = vec![0u16; (CONV_STATE + rows) * ch];
    let _ = conv7_forward_host(&bcx, &weight, &mut round_state, &[0], &[0], &[rows as i32], ch, Some(&mut undo));
    for keep in 0..=rows {
        let mut st = round_state.clone();
        conv7_rewind_host(&undo, &mut st, &[0], &[0], &[keep as i32], ch);
        // the state after `keep` rows, recomputed from scratch
        let mut fresh = state0.clone();
        if keep > 0 {
            let _ = conv7_forward_host(&bcx[..keep * 3 * ch], &weight, &mut fresh, &[0], &[0], &[keep as i32], ch, None);
        }
        assert_eq!(st, fresh, "rewind to keep = {keep}");
    }
}

#[test]
fn tree_conv_degenerate_tree_equals_chain_bit_for_bit() {
    let (rows, ch) = (12usize, 32usize);
    let mut rng = Rng::new(0xdead_beef_1234_5678);
    let bcx = rng.bf16s(rows * 3 * ch);
    let weight = rng.bf16s(ch * CONV_K);
    let cstate0 = rng.bf16s(CONV_STATE * ch);
    let parents: Vec<i32> = (0..rows as i32).map(|i| i - 1).collect();

    // chain forward from the committed state
    let mut st = cstate0.clone();
    let y_chain = conv7_forward_host(&bcx, &weight, &mut st, &[0], &[0], &[rows as i32], ch, None);
    // tree with parents[i] = i - 1, committed state read-only
    let cs_before = cstate0.clone();
    let y_tree = conv7_tree_host(&bcx, &weight, &cstate0, &parents, rows, ch, 0, 1);
    assert_eq!(cstate0, cs_before, "the tree conv must not touch the committed state");
    assert_eq!(y_tree, y_chain, "degenerate tree == chain");

    // commit the full path: the committed state becomes the chain's end state
    let path: Vec<i32> = (0..rows as i32).collect();
    let mut cs = cstate0.clone();
    conv7_commit_path_host(&bcx, &mut cs, &path, rows, 0, ch, 1);
    assert_eq!(cs, st, "commit_path of the whole window == chain state");

    // commit a prefix: keep = 5 rows -> state after 5 chain rows
    let mut cs5 = cstate0.clone();
    conv7_commit_path_host(&bcx, &mut cs5, &path, 5, 0, ch, 1);
    let mut st5 = cstate0.clone();
    let _ = conv7_forward_host(&bcx[..5 * 3 * ch], &weight, &mut st5, &[0], &[0], &[5], ch, None);
    assert_eq!(cs5, st5, "commit_path prefix == partial chain state");
}

#[test]
fn tree_conv_random_tree_equals_per_path_serial_conv() {
    let (ch, n, prefix_len) = (40usize, 32usize, 9usize);
    let mut rng = Rng::new(0xabcdef01_2345_6789);
    let parents = random_tree(&mut rng, n, 10, 4);
    let n = parents.len();
    assert_eq!(n, 32, "the tree reached 32 nodes");
    let depths = depth_of(&parents);
    assert!(depths.iter().copied().max().unwrap() >= 5, "the tree is deep enough to test");
    assert!(*depths.iter().max().unwrap() <= 10);
    let paths = paths_of(&parents);
    // committed state from a real chain of prefix_len rows
    let prefix_bcx = rng.bf16s(prefix_len * 3 * ch);
    let weight = rng.bf16s(ch * CONV_K);
    let mut cstate = rng.bf16s(CONV_STATE * ch);
    let _ = conv7_forward_host(&prefix_bcx, &weight, &mut cstate, &[0], &[0], &[prefix_len as i32], ch, None);
    let cstate_before = cstate.clone();
    let bcx = rng.bf16s(n * 3 * ch);
    let y_tree = conv7_tree_host(&bcx, &weight, &cstate, &parents, n, ch, 0, 1);
    assert_eq!(cstate, cstate_before);

    for r in 0..n {
        // serial decode along node r's root path, starting from the committed state
        let p = &paths[r];
        let rows_p: Vec<u16> = p.iter().flat_map(|&node| bcx[node * 3 * ch..(node + 1) * 3 * ch].iter().copied()).collect();
        let mut st = cstate_before.clone();
        let yp = conv7_forward_host(&rows_p, &weight, &mut st, &[0], &[0], &[p.len() as i32], ch, None);
        for (k, &node) in p.iter().enumerate() {
            assert_eq!(
                &yp[k * ch..(k + 1) * ch],
                &y_tree[node * ch..(node + 1) * ch],
                "node {node} at depth {k}: tree != serial"
            );
        }
    }

    // mutation: a wrong parent (the deepest node made a root) fails for that node
    let deep = (0..n).max_by_key(|&r| depths[r]).unwrap();
    let mut bad = parents.clone();
    bad[deep] = -1;
    let y_bad = conv7_tree_host(&bcx, &weight, &cstate, &bad, n, ch, 0, 1);
    assert_ne!(
        &y_bad[deep * ch..(deep + 1) * ch],
        &y_tree[deep * ch..(deep + 1) * ch],
        "a wrong parent must change the node's bits"
    );
    // and the nodes outside that subtree are untouched
    let mut in_subtree = vec![false; n];
    for path in &paths {
        if path.contains(&deep) {
            in_subtree[*path.last().unwrap()] = true;
        }
    }
    for r in 0..n {
        if !in_subtree[r] {
            assert_eq!(&y_bad[r * ch..(r + 1) * ch], &y_tree[r * ch..(r + 1) * ch], "row {r} outside the mutated subtree");
        }
    }
}

// ---------------------------------------------------------------------------------------------- RoPE / KV write

#[test]
fn zero_tail_partial_rope_full_attention_and_sliding_full_rope() {
    let (rows, heads, kv_heads, hd) = (4usize, 16usize, 4usize, HEAD_DIM);
    let mut rng = Rng::new(0x5555_aaa1_2222_bbb3);
    let q_in = rng.bf16s(rows * heads * hd);
    let k_in = rng.bf16s(rows * kv_heads * hd);
    let v_in = rng.bf16s(rows * kv_heads * hd);
    let q_gamma = rng.bf16s(hd);
    let k_gamma = rng.bf16s(hd);
    let pos = [0i32, 1, 37, 4096];

    // ---- full_attention: zero-tail partial RoPE, 32 pairs, theta 1e6
    let (q_out, k_out, v_out) = qk_rope_kv_write_host(
        &q_in,
        &k_in,
        &v_in,
        &q_gamma,
        &k_gamma,
        &pos,
        None,
        None,
        None,
        None,
        rows,
        heads,
        kv_heads,
        hd,
        0,
        0,
        FULL_ROTARY_PAIRS,
        FULL_THETA,
        RMS_EPS,
        2,
    );
    let q_norm = rmsnorm_host(&q_in, &q_gamma, rows * heads, hd, RMS_EPS);
    let k_norm = rmsnorm_host(&k_in, &k_gamma, rows * kv_heads, hd, RMS_EPS);
    assert_eq!(v_out, v_in, "V is copied, never roped");
    let mut rotated = 0usize;
    for hrow in 0..rows * heads {
        let n = &q_norm[hrow * hd..(hrow + 1) * hd];
        let o = &q_out[hrow * hd..(hrow + 1) * hd];
        let r = hrow / heads;
        // zero tail: dims 32..63 and 96..127 are strictly unchanged (bit for bit)
        for d in 32..64 {
            assert_eq!(o[d], n[d], "tail low dim {d} changed at row {r}");
            assert_eq!(o[d + 64], n[d + 64], "tail high dim {d} changed at row {r}");
        }
        // rotated: dims 0..31 and 64..95 follow the fp32 NeoX pair formula at theta 1e6
        for d in 0..32 {
            let ang = pos[r] as f64 * FULL_THETA.f64_neg_pow((2 * d) as f64 / hd as f64);
            let (cs, sn) = (ang.cos(), ang.sin());
            let lo = f64_of(n[d]);
            let hi = f64_of(n[d + 64]);
            let want_lo = lo * cs - hi * sn;
            let want_hi = hi * cs + lo * sn;
            assert!(close(bf16_to_f32(o[d]), want_lo, 5e-3, 1e-2), "low dim {d} row {r}");
            assert!(close(bf16_to_f32(o[d + 64]), want_hi, 5e-3, 1e-2), "high dim {d} row {r}");
            if pos[r] != 0 {
                if want_lo.abs() > 0.05 {
                    rotated += usize::from(o[d] != n[d]);
                }
            } else {
                // at pos 0 the angle is 0: cos = 1, sin = 0, the rotation is the identity in value
                assert_eq!(bf16_to_f32(o[d]), bf16_to_f32(n[d]), "pos 0 dim {d}");
                assert_eq!(bf16_to_f32(o[d + 64]), bf16_to_f32(n[d + 64]), "pos 0 dim {d} high");
            }
        }
    }
    assert!(rotated > 20, "the rotating dims really rotated");
    // K uses the same rule
    for hrow in 0..rows * kv_heads {
        let n = &k_norm[hrow * hd..(hrow + 1) * hd];
        let o = &k_out[hrow * hd..(hrow + 1) * hd];
        for d in 32..64 {
            assert_eq!(o[d], n[d], "K tail dim {d}");
            assert_eq!(o[d + 64], n[d + 64], "K tail dim {d} high");
        }
    }

    // ---- sliding_attention: full NeoX, 64 pairs, theta 1e4
    let (q_s, k_s, _) = qk_rope_kv_write_host(
        &q_in,
        &k_in,
        &v_in,
        &q_gamma,
        &k_gamma,
        &pos,
        None,
        None,
        None,
        None,
        rows,
        heads,
        kv_heads,
        hd,
        0,
        0,
        SLIDING_ROTARY_PAIRS,
        SLIDING_THETA,
        RMS_EPS,
        2,
    );
    for hrow in 0..rows * heads {
        let n = &q_norm[hrow * hd..(hrow + 1) * hd];
        let o = &q_s[hrow * hd..(hrow + 1) * hd];
        let r = hrow / heads;
        for d in 0..64 {
            let ang = pos[r] as f64 * SLIDING_THETA.f64_neg_pow((2 * d) as f64 / hd as f64);
            let (cs, sn) = (ang.cos(), ang.sin());
            let lo = f64_of(n[d]);
            let hi = f64_of(n[d + 64]);
            assert!(close(bf16_to_f32(o[d]), lo * cs - hi * sn, 5e-3, 1e-2), "sliding low dim {d}");
            assert!(close(bf16_to_f32(o[d + 64]), hi * cs + lo * sn, 5e-3, 1e-2), "sliding high dim {d}");
        }
    }
    for hrow in 0..rows * kv_heads {
        let n = &k_norm[hrow * hd..(hrow + 1) * hd];
        let o = &k_s[hrow * hd..(hrow + 1) * hd];
        let r = hrow / kv_heads;
        for d in 0..64 {
            let ang = pos[r] as f64 * SLIDING_THETA.f64_neg_pow((2 * d) as f64 / hd as f64);
            let (cs, sn) = (ang.cos(), ang.sin());
            assert!(close(bf16_to_f32(o[d]), f64_of(n[d]) * cs - f64_of(n[d + 64]) * sn, 5e-3, 1e-2));
            assert!(close(bf16_to_f32(o[d + 64]), f64_of(n[d + 64]) * cs + f64_of(n[d]) * sn, 5e-3, 1e-2));
        }
    }
}

trait F64Pow {
    fn f64_neg_pow(self, ex: f64) -> f64;
}
impl F64Pow for f32 {
    fn f64_neg_pow(self, ex: f64) -> f64 {
        (self as f64).powf(-ex)
    }
}

#[test]
fn kv_write_paged_ring_tree_and_commit_path() {
    let (rows, heads, kv_heads, hd) = (6usize, 16usize, 4usize, HEAD_DIM);
    let mut rng = Rng::new(0x9999_0000_1111_2222);
    let q_in = rng.bf16s(rows * heads * hd);
    let k_in = rng.bf16s(rows * kv_heads * hd);
    let v_in = rng.bf16s(rows * kv_heads * hd);
    let q_gamma = rng.bf16s(hd);
    let k_gamma = rng.bf16s(hd);

    // mode 2 (tree scratch, row-indexed)
    let mut kc_tree = vec![0u16; rows * kv_heads * hd];
    let mut vc_tree = vec![0u16; rows * kv_heads * hd];
    let pos_tree = [10i32, 11, 18, 19, 20, 27];
    let (q_out, k_out, v_out) = qk_rope_kv_write_host(
        &q_in,
        &k_in,
        &v_in,
        &q_gamma,
        &k_gamma,
        &pos_tree,
        None,
        None,
        Some(&mut kc_tree),
        Some(&mut vc_tree),
        rows,
        heads,
        kv_heads,
        hd,
        0,
        0,
        FULL_ROTARY_PAIRS,
        FULL_THETA,
        RMS_EPS,
        2,
    );
    let _ = &q_out;
    assert_eq!(kc_tree, k_out);
    assert_eq!(vc_tree, v_out);

    // mode 0 (paged, identity block table, one slot)
    let max_pages = 2usize;
    let mut kc = vec![0u16; max_pages * PAGE_TOKENS * kv_heads * hd];
    let mut vc = vec![0u16; max_pages * PAGE_TOKENS * kv_heads * hd];
    let bt: Vec<i32> = vec![1, 0]; // page of logical page 0 is page 1, of logical page 1 is page 0
    let pos_paged = [0i32, 1, 255, 256, 257, 511];
    let (_qp, k_p, v_p) = qk_rope_kv_write_host(
        &q_in,
        &k_in,
        &v_in,
        &q_gamma,
        &k_gamma,
        &pos_paged,
        Some(&[0, 0, 0, 0, 0, 0]),
        Some(&bt),
        Some(&mut kc),
        Some(&mut vc),
        rows,
        heads,
        kv_heads,
        hd,
        max_pages,
        1,
        FULL_ROTARY_PAIRS,
        FULL_THETA,
        RMS_EPS,
        0,
    );
    for (row, &p) in pos_paged.iter().enumerate() {
        let pi = p as usize / PAGE_TOKENS;
        let page = bt[pi] as usize;
        let tok = page * PAGE_TOKENS + p as usize % PAGE_TOKENS;
        for g in 0..kv_heads {
            let src = (row * kv_heads + g) * hd;
            let dst = (tok * kv_heads + g) * hd;
            assert_eq!(&kc[dst..dst + hd], &k_p[src..src + hd], "paged K row {row}");
            assert_eq!(&vc[dst..dst + hd], &v_p[src..src + hd], "paged V row {row}");
        }
    }

    // mode 1 (ring, 2-page 512-token ring): positions wrap at 512
    let mut kr = vec![0u16; RING_TOKENS * kv_heads * hd];
    let mut vr = vec![0u16; RING_TOKENS * kv_heads * hd];
    let pos_ring = [500i32, 505, 510, 511, 512, 513];
    let (_qr, k_r, v_r) = qk_rope_kv_write_host(
        &q_in,
        &k_in,
        &v_in,
        &q_gamma,
        &k_gamma,
        &pos_ring,
        Some(&[0, 0, 0, 0, 0, 0]),
        None,
        Some(&mut kr),
        Some(&mut vr),
        rows,
        heads,
        kv_heads,
        hd,
        0,
        1,
        SLIDING_ROTARY_PAIRS,
        SLIDING_THETA,
        RMS_EPS,
        1,
    );
    for (row, &p) in pos_ring.iter().enumerate() {
        let tok = p as usize % RING_TOKENS;
        for g in 0..kv_heads {
            let src = (row * kv_heads + g) * hd;
            let dst = (tok * kv_heads + g) * hd;
            assert_eq!(&kr[dst..dst + hd], &k_r[src..src + hd], "ring K row {row}");
            assert_eq!(&vr[dst..dst + hd], &v_r[src..src + hd], "ring V row {row}");
        }
    }

    // negative position: the raw input is copied (no norm, no rope)
    let pos_neg = [-1i32, 3, -1, -1, -1, -1];
    let (q_neg, k_neg, v_neg) = qk_rope_kv_write_host(
        &q_in,
        &k_in,
        &v_in,
        &q_gamma,
        &k_gamma,
        &pos_neg,
        None,
        None,
        None,
        None,
        rows,
        heads,
        kv_heads,
        hd,
        0,
        0,
        FULL_ROTARY_PAIRS,
        FULL_THETA,
        RMS_EPS,
        2,
    );
    assert_eq!(&q_neg[..heads * hd], &q_in[..heads * hd], "row 0 copied raw");
    assert_eq!(&k_neg[..kv_heads * hd], &k_in[..kv_heads * hd]);
    assert_eq!(&v_neg[..kv_heads * hd], &v_in[..kv_heads * hd]);

    // kv_commit_path: path rows 2, 5, 3 -> positions 4, 5, 6 of the paged cache and of the ring
    let path = [2i32, 5, 3];
    let keep = 3usize;
    let base_pos = 4usize;
    let mut kc2 = vec![0u16; max_pages * PAGE_TOKENS * kv_heads * hd];
    let mut vc2 = vec![0u16; max_pages * PAGE_TOKENS * kv_heads * hd];
    let bt2: Vec<i32> = (0..max_pages as i32).collect();
    kv_commit_path_host(
        &k_out,
        &v_out,
        &path,
        keep,
        base_pos,
        0,
        Some(&bt2),
        &mut kc2,
        &mut vc2,
        kv_heads,
        hd,
        max_pages,
        1,
        false,
    );
    for (j, &node) in path.iter().enumerate() {
        let p = base_pos + j;
        for g in 0..kv_heads {
            let src = (node as usize * kv_heads + g) * hd;
            let dst = (p * kv_heads + g) * hd;
            assert_eq!(&kc2[dst..dst + hd], &k_out[src..src + hd], "commit K j {j}");
            assert_eq!(&vc2[dst..dst + hd], &v_out[src..src + hd], "commit V j {j}");
        }
    }
    let mut kr2 = vec![0u16; RING_TOKENS * kv_heads * hd];
    let mut vr2 = vec![0u16; RING_TOKENS * kv_heads * hd];
    kv_commit_path_host(&k_out, &v_out, &path, keep, 510, 0, None, &mut kr2, &mut vr2, kv_heads, hd, 0, 1, true);
    for (j, &node) in path.iter().enumerate() {
        let tok = (510 + j) % RING_TOKENS;
        for g in 0..kv_heads {
            let src = (node as usize * kv_heads + g) * hd;
            let dst = (tok * kv_heads + g) * hd;
            assert_eq!(&kr2[dst..dst + hd], &k_out[src..src + hd], "ring commit K j {j}");
            assert_eq!(&vr2[dst..dst + hd], &v_out[src..src + hd], "ring commit V j {j}");
        }
    }
}

// ---------------------------------------------------------------------------------------------- attention

/// Independent float64 causal attention over keys `0 ..= p` (cached positions 0..l plus the path) for one (row, head).
fn attn_f64_ref(q: &[u16], keys_k: &[Vec<u16>], keys_v: &[Vec<u16>], lo: usize, scale: f64) -> Vec<f64> {
    let hd = q.len();
    let mut s = Vec::new();
    for j in lo..keys_k.len() {
        let dot: f64 = (0..hd).map(|d| f64_of(q[d]) * f64_of(keys_k[j][d])).sum();
        s.push(dot * scale);
    }
    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
    let z: f64 = w.iter().sum();
    (0..hd).map(|d| (0..w.len()).map(|i| w[i] * f64_of(keys_v[lo + i][d])).sum::<f64>() / z).collect()
}

#[test]
fn gqa_chain_attention_row_invariance_and_f64_reference() {
    let (rows, heads, kv_heads, hd, l) = (19usize, 16usize, 4usize, HEAD_DIM, 10usize);
    let mut rng = Rng::new(0x4242_4242_1111_2222);
    let max_pages = 2usize;
    let (mut k_cache, mut v_cache, bt) = committed_paged(&mut rng, l, kv_heads, hd, max_pages);
    // the call's rows are written at positions l .. l + rows of the cache (identity block table: token = position)
    let q = rng.bf16s(rows * heads * hd);
    let knew = rng.bf16s(rows * kv_heads * hd);
    let vnew = rng.bf16s(rows * kv_heads * hd);
    for r in 0..rows {
        let p = l + r;
        for g in 0..kv_heads {
            let src = (r * kv_heads + g) * hd;
            let dst = (p * kv_heads + g) * hd;
            k_cache[dst..dst + hd].copy_from_slice(&knew[src..src + hd]);
            v_cache[dst..dst + hd].copy_from_slice(&vnew[src..src + hd]);
        }
    }
    let pos: Vec<i32> = (0..rows).map(|r| (l + r) as i32).collect();
    let scale = 1.0f32 / (hd as f32).sqrt();
    let slots_rows = vec![0i32; rows];
    let out = gqa_attn_host(
        &q,
        &k_cache,
        &v_cache,
        Some(&bt),
        &slots_rows,
        &pos,
        None,
        None,
        None,
        rows,
        heads,
        kv_heads,
        hd,
        0,
        max_pages,
        1,
        0,
        false,
        scale,
    );
    // row invariance: one row alone against the same cache
    for r in 0..rows {
        let o1 = gqa_attn_host(
            &q[r * heads * hd..(r + 1) * heads * hd],
            &k_cache,
            &v_cache,
            Some(&bt),
            &[0],
            &[pos[r]],
            None,
            None,
            None,
            1,
            heads,
            kv_heads,
            hd,
            0,
            max_pages,
            1,
            0,
            false,
            scale,
        );
        assert_eq!(&o1[..], &out[r * heads * hd..(r + 1) * heads * hd], "row {r} invariant");
    }
    // f64 reference at row 3, head 5 (full causal over positions 0 .. l + 3)
    let r = 3;
    let h = 5;
    let g = h / (heads / kv_heads);
    let keys_k: Vec<Vec<u16>> =
        (0..=l + r).map(|p| k_cache[(p * kv_heads + g) * hd..(p * kv_heads + g + 1) * hd].to_vec()).collect();
    let keys_v: Vec<Vec<u16>> =
        (0..=l + r).map(|p| v_cache[(p * kv_heads + g) * hd..(p * kv_heads + g + 1) * hd].to_vec()).collect();
    let qrow = &q[(r * heads + h) * hd..(r * heads + h + 1) * hd];
    let want = attn_f64_ref(qrow, &keys_k, &keys_v, 0, 1.0 / (hd as f64).sqrt());
    let o = &out[(r * heads + h) * hd..(r * heads + h + 1) * hd];
    for d in 0..hd {
        assert!(close(bf16_to_f32(o[d]), want[d], 1e-2, 1e-2), "dim {d}: {} vs {}", bf16_to_f32(o[d]), want[d]);
    }
    // sliding window 256 at the same short context equals the full attention (nothing masked yet)
    let out_w = gqa_attn_host(
        &q,
        &k_cache,
        &v_cache,
        Some(&bt),
        &slots_rows,
        &pos,
        None,
        None,
        None,
        rows,
        heads,
        kv_heads,
        hd,
        SLIDING_WINDOW as i32,
        max_pages,
        1,
        0,
        false,
        scale,
    );
    assert_eq!(out_w, out, "window 256 over a 29-key context masks nothing");
}

/// Shared-KV split-K GQA-4 mirror with the model's split count (12 workers, fixed 128-key absolute chunks).
#[allow(clippy::too_many_arguments)]
fn shared_gqa(
    q: &[u16],
    k_cache: &[u16],
    v_cache: &[u16],
    block_table: Option<&[i32]>,
    slots: &[i32],
    pos: &[i32],
    tree_k: Option<&[u16]>,
    tree_v: Option<&[u16]>,
    path_table: Option<&[i32]>,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    window: i32,
    max_pages: usize,
    n_slots: usize,
    ctx_len: i32,
    ring: bool,
    scale: f32,
) -> Vec<u16> {
    gqa_attn_tree_shared_host(
        q,
        k_cache,
        v_cache,
        block_table,
        slots,
        pos,
        tree_k,
        tree_v,
        path_table,
        rows,
        heads,
        kv_heads,
        hd,
        window,
        max_pages,
        n_slots,
        ctx_len,
        ring,
        scale,
        GQA_TREE_SHARED_SPLITS,
    )
}

/// Paged cache with the batch rows `0..rows` written at positions `l..l+rows` (identity block table: token == position),
/// so row `r` sits at position `l + r`.
fn paged_batch(rng: &mut Rng, l: usize, rows: usize, kv_heads: usize, hd: usize) -> (Vec<u16>, Vec<u16>, Vec<i32>, Vec<i32>) {
    let max_pages = (l + rows + PAGE_TOKENS - 1) / PAGE_TOKENS;
    let (mut k, mut v, bt) = committed_paged(rng, l, kv_heads, hd, max_pages);
    let knew = rng.bf16s(rows * kv_heads * hd);
    let vnew = rng.bf16s(rows * kv_heads * hd);
    for r in 0..rows {
        let p = l + r;
        for g in 0..kv_heads {
            let src = (r * kv_heads + g) * hd;
            let dst = (p * kv_heads + g) * hd;
            k[dst..dst + hd].copy_from_slice(&knew[src..src + hd]);
            v[dst..dst + hd].copy_from_slice(&vnew[src..src + hd]);
        }
    }
    let pos: Vec<i32> = (0..rows).map(|r| (l + r) as i32).collect();
    (k, v, bt, pos)
}

/// Ring cache with the batch rows `0..rows` written at positions `l..l+rows` (`pos % 512`), row `r` at `l + r`.
fn ring_batch(rng: &mut Rng, l: usize, rows: usize, kv_heads: usize, hd: usize) -> (Vec<u16>, Vec<u16>, Vec<i32>) {
    let (mut k, mut v) = committed_ring(rng, l, kv_heads, hd);
    let knew = rng.bf16s(rows * kv_heads * hd);
    let vnew = rng.bf16s(rows * kv_heads * hd);
    for r in 0..rows {
        let p = (l + r) % RING_TOKENS;
        for g in 0..kv_heads {
            let src = (r * kv_heads + g) * hd;
            let dst = (p * kv_heads + g) * hd;
            k[dst..dst + hd].copy_from_slice(&knew[src..src + hd]);
            v[dst..dst + hd].copy_from_slice(&vnew[src..src + hd]);
        }
    }
    let pos: Vec<i32> = (0..rows).map(|r| (l + r) as i32).collect();
    (k, v, pos)
}

/// Asserts the shared-KV mirror is bit-for-bit row-invariant across row counts 1, 16, 24 and 32 for a non-tree batch:
/// rows 0..24 and 0..16 of the 32-row call equal the 24- and 16-row calls, and rows 0 and 31 equal 1-row calls.
#[allow(clippy::too_many_arguments)]
fn assert_row_invariant_batch(
    q: &[u16],
    k_cache: &[u16],
    v_cache: &[u16],
    block_table: Option<&[i32]>,
    pos: &[i32],
    heads: usize,
    kv_heads: usize,
    hd: usize,
    window: i32,
    max_pages: usize,
    ring: bool,
    scale: f32,
    tag: &str,
) {
    let row_len = heads * hd;
    let slots = vec![0i32; 32];
    let out32 = shared_gqa(
        q,
        k_cache,
        v_cache,
        block_table,
        &slots,
        pos,
        None,
        None,
        None,
        32,
        heads,
        kv_heads,
        hd,
        window,
        max_pages,
        1,
        0,
        ring,
        scale,
    );
    let out24 = shared_gqa(
        &q[..24 * row_len],
        k_cache,
        v_cache,
        block_table,
        &slots[..24],
        &pos[..24],
        None,
        None,
        None,
        24,
        heads,
        kv_heads,
        hd,
        window,
        max_pages,
        1,
        0,
        ring,
        scale,
    );
    let out16 = shared_gqa(
        &q[..16 * row_len],
        k_cache,
        v_cache,
        block_table,
        &slots[..16],
        &pos[..16],
        None,
        None,
        None,
        16,
        heads,
        kv_heads,
        hd,
        window,
        max_pages,
        1,
        0,
        ring,
        scale,
    );
    assert_eq!(&out32[..24 * row_len], &out24[..], "{tag}: rows 32 != 24");
    assert_eq!(&out32[..16 * row_len], &out16[..], "{tag}: rows 32 != 16");
    for &r in &[0usize, 31] {
        let one = shared_gqa(
            &q[r * row_len..(r + 1) * row_len],
            k_cache,
            v_cache,
            block_table,
            &[0],
            &pos[r..r + 1],
            None,
            None,
            None,
            1,
            heads,
            kv_heads,
            hd,
            window,
            max_pages,
            1,
            0,
            ring,
            scale,
        );
        assert_eq!(&one[..], &out32[r * row_len..(r + 1) * row_len], "{tag}: row {r} 1-row != 32-row");
    }
}

/// Shared-KV split-K tree attention (the mirror of `gqa_attn_tree_shared_k` + `gqa_attn_reduce_k`) is bit-for-bit
/// row-invariant across rows = 1, 16, 24, 32 at ctx_len = 17, 128, 300, 1024 and 2300, with no tree mask, for full
/// paged attention and for the 512-token sliding ring (window 256 and 512).
#[test]
fn gqa_tree_shared_non_tree_is_row_invariant_full_and_swa() {
    let (heads, kv_heads, hd) = (16usize, 4usize, HEAD_DIM);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut rng = Rng::new(0x7a7a_5151_cafe_beef);
    for &l in &[17usize, 128, 300, 1024, 2300] {
        let rows = 32usize;
        let q = rng.bf16s(rows * heads * hd);
        // paged full attention: fixed absolute 128-key chunks over all committed keys
        {
            let (k_cache, v_cache, bt, pos) = paged_batch(&mut rng, l, rows, kv_heads, hd);
            let max_pages = (l + rows + PAGE_TOKENS - 1) / PAGE_TOKENS;
            assert_row_invariant_batch(
                &q,
                &k_cache,
                &v_cache,
                Some(&bt),
                &pos,
                heads,
                kv_heads,
                hd,
                0,
                max_pages,
                false,
                scale,
                &format!("paged full l={l}"),
            );
        }
        // 512-token sliding ring, window 256 with consecutive positions l..l+31 (LFM3's own config: the 256-key
        // rollback margin keeps the batch rows from overwriting any window key)
        {
            let (k_cache, v_cache, pos) = ring_batch(&mut rng, l, rows, kv_heads, hd);
            assert_row_invariant_batch(
                &q,
                &k_cache,
                &v_cache,
                None,
                &pos,
                heads,
                kv_heads,
                hd,
                SLIDING_WINDOW as i32,
                0,
                true,
                scale,
                &format!("ring window 256 l={l}"),
            );
        }
        // 512-token sliding ring, window 512: a full-ring window has no rollback margin, so all rows sit at the same
        // last committed position l - 1 (no ring slot is overwritten by the batch) and the row count still cannot
        // change any row's bits.
        {
            let (k_cache, v_cache) = committed_ring(&mut rng, l, kv_heads, hd);
            let pos = vec![(l - 1) as i32; rows];
            assert_row_invariant_batch(
                &q,
                &k_cache,
                &v_cache,
                None,
                &pos,
                heads,
                kv_heads,
                hd,
                512,
                0,
                true,
                scale,
                &format!("ring window 512 l={l}"),
            );
        }
    }
}

/// Shared-KV split-K tree attention with the tree ancestor mask (`path_table`): bit-for-bit row-invariant across
/// rows = 1, 16, 24, 32 at ctx_len = 17, 128, 300, 1024, 2300 (full paged, sliding ring window 256 and 512), equal to
/// per-path serial decoding bit for bit, and the device `ctx_len` sentinel (`-1` -> pos[0]) matches the explicit length.
#[test]
fn gqa_tree_shared_tree_is_row_invariant_and_equals_serial() {
    let (heads, kv_heads, hd) = (16usize, 4usize, HEAD_DIM);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut rng = Rng::new(0x33aa_77cc_55ee_1199);
    for &l in &[17usize, 128, 300, 1024, 2300] {
        let parents = random_tree(&mut rng, 32, 10, 4);
        let n = parents.len();
        assert_eq!(n, 32, "the random tree fills all 32 rows");
        let depths = depth_of(&parents);
        let paths = paths_of(&parents);
        let pt = path_table_of(&parents);
        let tree_k = rng.bf16s(n * kv_heads * hd);
        let tree_v = rng.bf16s(n * kv_heads * hd);
        let q = rng.bf16s(n * heads * hd);
        let pos: Vec<i32> = depths.iter().map(|&d| (l + d) as i32).collect();
        let slots = vec![0i32; n];
        for &(ring, window) in &[(false, 0i32), (true, SLIDING_WINDOW as i32), (true, 512i32)] {
            let max_pages = if ring { 0 } else { (l + n + PAGE_TOKENS - 1) / PAGE_TOKENS };
            let (k_cache, v_cache, bt) = if ring {
                let (k, v) = committed_ring(&mut rng, l, kv_heads, hd);
                (k, v, None)
            } else {
                let (k, v, bt) = committed_paged(&mut rng, l, kv_heads, hd, max_pages);
                (k, v, Some(bt))
            };
            let tag = format!("tree ring={ring} window={window} l={l}");
            let run = |rows: usize| {
                shared_gqa(
                    &q[..rows * heads * hd],
                    &k_cache,
                    &v_cache,
                    bt.as_deref(),
                    &slots[..rows],
                    &pos[..rows],
                    Some(&tree_k),
                    Some(&tree_v),
                    Some(&pt),
                    rows,
                    heads,
                    kv_heads,
                    hd,
                    window,
                    max_pages,
                    1,
                    l as i32,
                    ring,
                    scale,
                )
            };
            let out32 = run(32);
            let out24 = run(24);
            let out16 = run(16);
            assert_eq!(&out32[..24 * heads * hd], &out24[..], "{tag}: rows 32 != 24");
            assert_eq!(&out32[..16 * heads * hd], &out16[..], "{tag}: rows 32 != 16");
            let one = shared_gqa(
                &q[..heads * hd],
                &k_cache,
                &v_cache,
                bt.as_deref(),
                &[0],
                &pos[..1],
                Some(&tree_k),
                Some(&tree_v),
                Some(&pt),
                1,
                heads,
                kv_heads,
                hd,
                window,
                max_pages,
                1,
                l as i32,
                ring,
                scale,
            );
            assert_eq!(&one[..], &out32[..heads * hd], "{tag}: row 0 1-row != 32-row");
            if l == 300 && !ring {
                let dev = shared_gqa(
                    &q[..16 * heads * hd],
                    &k_cache,
                    &v_cache,
                    bt.as_deref(),
                    &slots[..16],
                    &pos[..16],
                    Some(&tree_k),
                    Some(&tree_v),
                    Some(&pt),
                    16,
                    heads,
                    kv_heads,
                    hd,
                    window,
                    max_pages,
                    1,
                    -1,
                    ring,
                    scale,
                );
                assert_eq!(&dev[..], &out16[..], "{tag}: ctx_len from pos[0] != explicit ctx_len");
            }
            // tree == per-path serial decoding bit for bit: commit the row's root path into a copy of the cache and
            // run the same mirror as a plain non-tree call at that row's position
            for &r in &[0usize, 15, 23, 31] {
                let mut kc = k_cache.clone();
                let mut vc = v_cache.clone();
                for (j, &node) in paths[r].iter().enumerate() {
                    let p = l + j;
                    for g in 0..kv_heads {
                        let src = (node * kv_heads + g) * hd;
                        let dst = if ring { ((p % RING_TOKENS) * kv_heads + g) * hd } else { (p * kv_heads + g) * hd };
                        kc[dst..dst + hd].copy_from_slice(&tree_k[src..src + hd]);
                        vc[dst..dst + hd].copy_from_slice(&tree_v[src..src + hd]);
                    }
                }
                let ser = shared_gqa(
                    &q[r * heads * hd..(r + 1) * heads * hd],
                    &kc,
                    &vc,
                    bt.as_deref(),
                    &[0],
                    &pos[r..r + 1],
                    None,
                    None,
                    None,
                    1,
                    heads,
                    kv_heads,
                    hd,
                    window,
                    max_pages,
                    1,
                    0,
                    ring,
                    scale,
                );
                assert_eq!(&ser[..], &out32[r * heads * hd..(r + 1) * heads * hd], "{tag}: tree row {r} != serial");
            }
        }
    }
}

/// Shared-KV split-K tree attention matches an independent float64 attention model within 5e-3 (BF16 output ulps) on
/// both the full paged and the sliding-ring tree paths (the same absolute chunking and split merge is only an fp32
/// reassociation of the reference softmax, not a change of formula).
#[test]
fn gqa_tree_shared_matches_f64_reference() {
    let (heads, kv_heads, hd) = (16usize, 4usize, HEAD_DIM);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let scale64 = 1.0f64 / (hd as f64).sqrt();
    let mut rng = Rng::new(0xf00d_2468_1357_9bdf);
    for &(l, ring, window) in &[(300usize, false, 0i32), (2300, false, 0), (2300, true, SLIDING_WINDOW as i32)] {
        let n = 8usize;
        let parents = random_tree(&mut rng, n, 6, 3);
        let n = parents.len();
        let depths = depth_of(&parents);
        let paths = paths_of(&parents);
        let pt = path_table_of(&parents);
        let tree_k = rng.bf16s(n * kv_heads * hd);
        let tree_v = rng.bf16s(n * kv_heads * hd);
        let q = rng.bf16s(n * heads * hd);
        let pos: Vec<i32> = depths.iter().map(|&d| (l + d) as i32).collect();
        let slots = vec![0i32; n];
        let max_pages = if ring { 0 } else { (l + n + PAGE_TOKENS - 1) / PAGE_TOKENS };
        let (k_cache, v_cache, bt) = if ring {
            let (k, v) = committed_ring(&mut rng, l, kv_heads, hd);
            (k, v, None)
        } else {
            let (k, v, bt) = committed_paged(&mut rng, l, kv_heads, hd, max_pages);
            (k, v, Some(bt))
        };
        let out = shared_gqa(
            &q,
            &k_cache,
            &v_cache,
            bt.as_deref(),
            &slots,
            &pos,
            Some(&tree_k),
            Some(&tree_v),
            Some(&pt),
            n,
            heads,
            kv_heads,
            hd,
            window,
            max_pages,
            1,
            l as i32,
            ring,
            scale,
        );
        let r = n - 1;
        let p = pos[r] as usize;
        let lo = if window > 0 { std::cmp::max(p - window as usize + 1, 0) } else { 0 };
        for &h in &[0usize, 7, 15] {
            let g = h / (heads / kv_heads);
            let mut keys_k: Vec<Vec<u16>> = Vec::with_capacity(p + 1);
            let mut keys_v: Vec<Vec<u16>> = Vec::with_capacity(p + 1);
            for j in 0..=p {
                let (src_buf_k, src_buf_v, off) = if j < l {
                    let tok = if ring { (j % RING_TOKENS) * kv_heads + g } else { j * kv_heads + g };
                    (&k_cache, &v_cache, tok * hd)
                } else {
                    let node = paths[r][j - l];
                    let off = (node * kv_heads + g) * hd;
                    (&tree_k, &tree_v, off)
                };
                keys_k.push(src_buf_k[off..off + hd].to_vec());
                keys_v.push(src_buf_v[off..off + hd].to_vec());
            }
            let qrow = &q[(r * heads + h) * hd..(r * heads + h + 1) * hd];
            let want = attn_f64_ref(qrow, &keys_k, &keys_v, lo, scale64);
            let obase = (r * heads + h) * hd;
            for d in 0..hd {
                let got = bf16_to_f32(out[obase + d]);
                assert!(
                    close(got, want[d], 5e-3, 5e-3),
                    "shared tree f64 (l={l} ring={ring} window={window}) row {r} head {h} dim {d}: {got} vs {}",
                    want[d]
                );
            }
        }
    }
}

#[test]
fn tree_attention_equals_per_path_serial_attention_full() {
    let (n, l, heads, kv_heads, hd) = (32usize, 10usize, 16usize, 4usize, HEAD_DIM);
    let mut rng = Rng::new(0x1357_9bdf_2468_ace0);
    let parents = random_tree(&mut rng, n, 10, 4);
    let n = parents.len();
    let depths = depth_of(&parents);
    let paths = paths_of(&parents);
    let pt = path_table_of(&parents);
    let max_pages = 2usize;
    let (k_cache, v_cache, bt) = committed_paged(&mut rng, l, kv_heads, hd, max_pages);
    let tree_k = rng.bf16s(n * kv_heads * hd);
    let tree_v = rng.bf16s(n * kv_heads * hd);
    let q = rng.bf16s(n * heads * hd);
    let pos: Vec<i32> = depths.iter().map(|&d| (l + d) as i32).collect();
    let scale = 1.0f32 / (hd as f32).sqrt();
    let slots_rows = vec![0i32; n];
    let out = gqa_attn_host(
        &q,
        &k_cache,
        &v_cache,
        Some(&bt),
        &slots_rows,
        &pos,
        Some(&tree_k),
        Some(&tree_v),
        Some(&pt),
        n,
        heads,
        kv_heads,
        hd,
        0,
        max_pages,
        1,
        l as i32,
        false,
        scale,
    );
    // serial decode along each node's root path: committed cache + the path's K/V at positions l .. l + d
    for r in 0..n {
        let d = depths[r];
        let mut kc = k_cache.clone();
        let mut vc = v_cache.clone();
        for (j, &node) in paths[r].iter().enumerate() {
            let p = l + j;
            for g in 0..kv_heads {
                let src = (node * kv_heads + g) * hd;
                let dst = (p * kv_heads + g) * hd;
                kc[dst..dst + hd].copy_from_slice(&tree_k[src..src + hd]);
                vc[dst..dst + hd].copy_from_slice(&tree_v[src..src + hd]);
            }
        }
        let qrow = &q[r * heads * hd..(r + 1) * heads * hd];
        let o = gqa_attn_host(
            qrow,
            &kc,
            &vc,
            Some(&bt),
            &[0],
            &[pos[r]],
            None,
            None,
            None,
            1,
            heads,
            kv_heads,
            hd,
            0,
            max_pages,
            1,
            0,
            false,
            scale,
        );
        assert_eq!(&o[..], &out[r * heads * hd..(r + 1) * heads * hd], "node {r} depth {d}: tree != serial");
    }
    // the degenerate tree (parents[i] = i - 1) over the same committed cache == chain attention
    let chain_parents: Vec<i32> = (0..n as i32).map(|i| i - 1).collect();
    let chain_depths = depth_of(&chain_parents);
    let chain_pt = path_table_of(&chain_parents);
    let chain_pos: Vec<i32> = chain_depths.iter().map(|&d| (l + d) as i32).collect();
    let chain_tree = gqa_attn_host(
        &q,
        &k_cache,
        &v_cache,
        Some(&bt),
        &slots_rows,
        &chain_pos,
        Some(&tree_k),
        Some(&tree_v),
        Some(&chain_pt),
        n,
        heads,
        kv_heads,
        hd,
        0,
        max_pages,
        1,
        l as i32,
        false,
        scale,
    );
    let mut kc = k_cache.clone();
    let mut vc = v_cache.clone();
    for r in 0..n {
        let p = l + r;
        for g in 0..kv_heads {
            let src = (r * kv_heads + g) * hd;
            let dst = (p * kv_heads + g) * hd;
            kc[dst..dst + hd].copy_from_slice(&tree_k[src..src + hd]);
            vc[dst..dst + hd].copy_from_slice(&tree_v[src..src + hd]);
        }
    }
    let chain = gqa_attn_host(
        &q,
        &kc,
        &vc,
        Some(&bt),
        &slots_rows,
        &chain_pos,
        None,
        None,
        None,
        n,
        heads,
        kv_heads,
        hd,
        0,
        max_pages,
        1,
        0,
        false,
        scale,
    );
    assert_eq!(chain_tree, chain, "degenerate tree attention == chain attention");

    // mutation: a path entry pointing at the parent instead of the node (a wrong key) fails
    let target = (0..n).filter(|&r| depths[r] == depths.iter().copied().max().unwrap()).next().unwrap();
    let d = depths[target];
    let mut bad_pt = pt.clone();
    bad_pt[target * PATH_STRIDE + d] = parents[target];
    let out_bad = gqa_attn_host(
        &q,
        &k_cache,
        &v_cache,
        Some(&bt),
        &slots_rows,
        &pos,
        Some(&tree_k),
        Some(&tree_v),
        Some(&bad_pt),
        n,
        heads,
        kv_heads,
        hd,
        0,
        max_pages,
        1,
        l as i32,
        false,
        scale,
    );
    assert_ne!(
        &out_bad[target * heads * hd..(target + 1) * heads * hd],
        &out[target * heads * hd..(target + 1) * heads * hd],
        "a wrong path key must change the node's attention"
    );
    for r in 0..n {
        if r != target {
            assert_eq!(&out_bad[r * heads * hd..(r + 1) * heads * hd], &out[r * heads * hd..(r + 1) * heads * hd], "row {r}");
        }
    }
}

#[test]
fn tree_attention_equals_per_path_serial_attention_sliding_ring() {
    let (n, heads, kv_heads, hd) = (32usize, 16usize, 4usize, HEAD_DIM);
    // committed length past the 256-token window: the window is live and keys wrap the ring near 512
    let l = 300usize;
    let mut rng = Rng::new(0x2222_3333_4444_5555);
    let parents = random_tree(&mut rng, n, 10, 4);
    let n = parents.len();
    let depths = depth_of(&parents);
    let paths = paths_of(&parents);
    let pt = path_table_of(&parents);
    assert!(depths.iter().copied().max().unwrap() <= 10);
    let (k_cache, v_cache) = committed_ring(&mut rng, l, kv_heads, hd);
    let tree_k = rng.bf16s(n * kv_heads * hd);
    let tree_v = rng.bf16s(n * kv_heads * hd);
    let q = rng.bf16s(n * heads * hd);
    let pos: Vec<i32> = depths.iter().map(|&d| (l + d) as i32).collect();
    let scale = 1.0f32 / (hd as f32).sqrt();
    let slots_rows = vec![0i32; n];
    let out = gqa_attn_host(
        &q,
        &k_cache,
        &v_cache,
        None,
        &slots_rows,
        &pos,
        Some(&tree_k),
        Some(&tree_v),
        Some(&pt),
        n,
        heads,
        kv_heads,
        hd,
        SLIDING_WINDOW as i32,
        0,
        1,
        l as i32,
        true,
        scale,
    );
    for r in 0..n {
        let d = depths[r];
        let mut kc = k_cache.clone();
        let mut vc = v_cache.clone();
        for (j, &node) in paths[r].iter().enumerate() {
            let tok = (l + j) % RING_TOKENS;
            for g in 0..kv_heads {
                let src = (node * kv_heads + g) * hd;
                let dst = (tok * kv_heads + g) * hd;
                kc[dst..dst + hd].copy_from_slice(&tree_k[src..src + hd]);
                vc[dst..dst + hd].copy_from_slice(&tree_v[src..src + hd]);
            }
        }
        let qrow = &q[r * heads * hd..(r + 1) * heads * hd];
        let o = gqa_attn_host(
            qrow,
            &kc,
            &vc,
            None,
            &[0],
            &[pos[r]],
            None,
            None,
            None,
            1,
            heads,
            kv_heads,
            hd,
            SLIDING_WINDOW as i32,
            0,
            1,
            0,
            true,
            scale,
        );
        assert_eq!(&o[..], &out[r * heads * hd..(r + 1) * heads * hd], "sliding node {r} depth {d}: tree != serial");
    }
    // the sliding window really masks: row 0 (the root, at position 300) attends only positions 45 .. 300, so its
    // output differs from the full attention at the same position
    let full = gqa_attn_host(
        &q,
        &k_cache,
        &v_cache,
        None,
        &slots_rows,
        &pos,
        Some(&tree_k),
        Some(&tree_v),
        Some(&pt),
        n,
        heads,
        kv_heads,
        hd,
        0,
        0,
        1,
        l as i32,
        true,
        scale,
    );
    assert_ne!(&full[..heads * hd], &out[..heads * hd], "the 256-token window must mask committed keys");
}

// ---------------------------------------------------------------------------------------------- head gate

#[test]
fn attn_head_gate_exactness_selectivity_and_row_invariance() {
    let (rows, heads, hidden, hd) = (19usize, 16usize, 2048usize, HEAD_DIM);
    let mut rng = Rng::new(0x8888_7777_6666_5555);
    let h_in = rng.bf16s(rows * hidden);
    let gate_proj = rng.bf16s(heads * hidden);
    let attn0 = rng.bf16s(rows * heads * hd);
    let mut out = attn0.clone();
    attn_head_gate_host(&h_in, &gate_proj, &mut out, rows, heads, hidden, hd);

    // independent f64 reference of g = sigmoid(dot(h_in[r], gate_proj[h])), then bf16(bf16(attn) * bf16(g))
    for r in 0..rows {
        for h in 0..heads {
            let dot: f64 = (0..hidden).map(|d| f64_of(h_in[r * hidden + d]) * f64_of(gate_proj[h * hidden + d])).sum();
            let g = (1.0 / (1.0 + (-dot).exp())) as f32;
            let g_bf = bf16_to_f32(f32_to_bf16(g)) as f64;
            for d in 0..hd {
                let i = (r * heads + h) * hd + d;
                let want = f64_of(attn0[i]) * g_bf;
                assert!(close(bf16_to_f32(out[i]), want, 3e-3, 1e-2), "r {r} h {h} d {d}");
            }
        }
    }
    // row invariance: 1 row and 7 rows give the same bits
    let mut o1 = attn0[5 * heads * hd..6 * heads * hd].to_vec();
    attn_head_gate_host(&h_in[5 * hidden..6 * hidden], &gate_proj, &mut o1, 1, heads, hidden, hd);
    assert_eq!(&o1[..], &out[5 * heads * hd..6 * heads * hd]);
    let mut o7 = attn0[..7 * heads * hd].to_vec();
    attn_head_gate_host(&h_in[..7 * hidden], &gate_proj, &mut o7, 7, heads, hidden, hd);
    assert_eq!(&o7[..], &out[..7 * heads * hd]);
    // head selectivity: gate_proj row h only scales head h
    let mut gp2 = gate_proj.clone();
    for d in 0..hidden {
        gp2[3 * hidden + d] = f32_to_bf16(-f32::from(bf16_to_f32(gp2[3 * hidden + d])));
    }
    let mut out2 = attn0.clone();
    attn_head_gate_host(&h_in, &gp2, &mut out2, rows, heads, hidden, hd);
    for r in 0..rows {
        for h in 0..heads {
            let (a, b) = ((r * heads + h) * hd, (r * heads + h + 1) * hd);
            if h == 3 {
                assert_ne!(&out2[a..b], &out[a..b], "head 3 must change");
            } else {
                assert_eq!(&out2[a..b], &out[a..b], "head {h} must not depend on gate_proj row 3");
            }
        }
    }
    // the gate is a sigmoid in (0, 1): a zero h_in gives the 0.5 gate, a large positive dot approaches 1
    let zeros = vec![0u16; rows * hidden];
    let mut out0 = attn0.clone();
    attn_head_gate_host(&zeros, &gate_proj, &mut out0, rows, heads, hidden, hd);
    let half = bf16_to_f32(f32_to_bf16(0.5));
    for i in 0..rows * heads * hd {
        let want = f32_to_bf16(bf16_to_f32(attn0[i]) * half);
        assert_eq!(out0[i], want);
    }
}

// ---------------------------------------------------------------------------------------------- vision

#[test]
fn vision_conv2d_unshuffle_shuffle_and_reference_layout() {
    let mut rng = Rng::new(0x6666_1111_2222_3333);
    // structural check: 1.0 on the center tap of channel 0 with B = C = 1 picks the same raster cell
    let (hgt, wid, ch) = (4usize, 6usize, 8usize);
    let len = hgt * wid;
    let w2 = wid / 2;
    let mut bcx = vec![0u16; len * 3 * ch];
    for t in 0..len {
        for c in 0..ch {
            bcx[(t * 3) * ch + c] = f32_to_bf16(1.0); // B
            bcx[(t * 3 + 1) * ch + c] = f32_to_bf16(1.0); // C
            bcx[(t * 3 + 2) * ch + c] = f32_to_bf16((t as f32 + 0.25 * c as f32) / 7.0);
            // x: distinct per token
        }
    }
    // inverse mapping check: token t = (i * W2 + j) * 4 + a * 2 + b is raster row h = 2i + a, col w = 2j + b
    for t in 0..len {
        let blk = t / 4;
        let (gi, gj) = (blk / w2, blk % w2);
        let (a, b) = ((t % 4) / 2, t % 2);
        let (h, w) = (2 * gi + a, 2 * gj + b);
        assert_eq!(((h / 2) * w2 + (w / 2)) * 4 + (h % 2) * 2 + (w % 2), t, "raster/token map is a bijection");
    }
    for &(kh, kw) in &[(0usize, 0usize), (1, 1), (2, 1), (0, 2), (2, 0)] {
        let mut weight = vec![0u16; ch * 9];
        weight[0 * 9 + kh * 3 + kw] = f32_to_bf16(1.0); // channel 0 only
        let y = vision_conv2d_host(&bcx, &weight, &[0, len as i32], &[hgt as i32], &[wid as i32], 1, ch);
        for t in 0..len {
            // raster of token t
            let blk = t / 4;
            let (gi, gj) = (blk / w2, blk % w2);
            let (a, b) = ((t % 4) / 2, t % 2);
            let (h, w) = (2 * gi + a, 2 * gj + b);
            let nh = h as i64 + kh as i64 - 1;
            let nw = w as i64 + kw as i64 - 1;
            let want = if nh >= 0 && nh < hgt as i64 && nw >= 0 && nw < wid as i64 {
                let t2 = (((nh as usize) / 2) * w2 + (nw as usize) / 2) * 4 + (nh as usize % 2) * 2 + (nw as usize % 2);
                bcx[(t2 * 3 + 2) * ch] // B = C = 1: y = x[neighbor]
            } else {
                0
            };
            assert_eq!(y[t * ch], want, "tap ({kh},{kw}) token {t}");
            // channels 1.. untouched by the weight
            for c in 1..ch {
                assert_eq!(y[t * ch + c], 0, "channel {c} has a zero weight row");
            }
        }
    }

    // random weights, two frames of different shapes, against an f64 model of the reference view/permute path
    let (h0, w0) = (2usize, 4usize);
    let (h1, w1) = (4usize, 6usize);
    let (len0, len1) = (h0 * w0, h1 * w1);
    let rows = len0 + len1;
    let bcx = rng.bf16s(rows * 3 * ch);
    let weight = rng.bf16s(ch * 9);
    let frame_off = [0i32, len0 as i32, rows as i32];
    let frame_h = [h0 as i32, h1 as i32];
    let frame_w = [w0 as i32, w1 as i32];
    let y = vision_conv2d_host(&bcx, &weight, &frame_off, &frame_h, &frame_w, 2, ch);
    // f64 model: raster[h][w] = u[token(i = h/2, j = w/2, a = h%2, b = w%2)], 3x3 pad-1 depthwise conv, C * conv
    for f in 0..2usize {
        let (hgt, wid) = (frame_h[f] as usize, frame_w[f] as usize);
        let off = frame_off[f] as usize;
        let w2 = wid / 2;
        for c in 0..ch {
            // raster of u for this channel
            let mut uc = vec![vec![0f64; wid]; hgt];
            for h in 0..hgt {
                for w in 0..wid {
                    let t = ((h / 2) * w2 + (w / 2)) * 4 + (h % 2) * 2 + (w % 2);
                    let b = f64_of(bcx[((off + t) * 3) * ch + c]);
                    let x = f64_of(bcx[((off + t) * 3 + 2) * ch + c]);
                    uc[h][w] = ((b * x) as f32) as f64;
                }
            }
            for h in 0..hgt {
                for w in 0..wid {
                    let mut acc = 0f64;
                    for kh in 0..3i64 {
                        for kw in 0..3i64 {
                            let nh = h as i64 + kh - 1;
                            let nw = w as i64 + kw - 1;
                            let v = if nh >= 0 && nh < hgt as i64 && nw >= 0 && nw < wid as i64 {
                                uc[nh as usize][nw as usize]
                            } else {
                                0.0
                            };
                            acc += f64_of(weight[c * 9 + kh as usize * 3 + kw as usize]) * v;
                        }
                    }
                    let conv = (acc as f32) as f64; // the conv sum rounds to bf16
                    let t = ((h / 2) * w2 + (w / 2)) * 4 + (h % 2) * 2 + (w % 2);
                    let cc = f64_of(bcx[((off + t) * 3 + 1) * ch + c]);
                    let want = cc * conv;
                    assert!(
                        close(bf16_to_f32(y[(off + t) * ch + c]), want, 2e-2, 2e-2),
                        "frame {f} c {c} h {h} w {w}: {} vs {want}",
                        bf16_to_f32(y[(off + t) * ch + c])
                    );
                }
            }
        }
    }
    // frame isolation: each frame alone gives the same bits as in the batch
    let y0 = vision_conv2d_host(&bcx[..len0 * 3 * ch], &weight, &[0, len0 as i32], &[h0 as i32], &[w0 as i32], 1, ch);
    let y1 = vision_conv2d_host(&bcx[len0 * 3 * ch..], &weight, &[0, len1 as i32], &[h1 as i32], &[w1 as i32], 1, ch);
    assert_eq!(&y0[..], &y[..len0 * ch]);
    assert_eq!(&y1[..], &y[len0 * ch..]);
}

#[test]
fn vision_axial_rope_2d_axis_separation_and_reference() {
    let (rows, heads, kv_heads, hd) = (5usize, 16usize, 8usize, VISION_HEAD_DIM);
    let mut rng = Rng::new(0x1234_aaaa_5678_bbbb);
    let q_in = rng.bf16s(rows * heads * hd);
    let k_in = rng.bf16s(rows * kv_heads * hd);
    let q_gamma = rng.bf16s(hd);
    let k_gamma = rng.bf16s(hd);
    let pos_h = [0i32, 1, 3, 7, 2];
    let pos_w = [0i32, 0, 2, 1, 9];
    let (q_out, k_out) = vision_qk_axial_rope_host(
        &q_in,
        &k_in,
        &q_gamma,
        &k_gamma,
        &pos_h,
        &pos_w,
        rows,
        heads,
        kv_heads,
        hd,
        VISION_EPS,
        VISION_THETA,
    );
    // independent f64 model of modeling_lfm3_vl.py: RMSNorm(64, raw gamma), inv_freq = 1 / theta^(2 i / 32) for i in 0..16,
    // freqs = cat(h * inv_freq, w * inv_freq) doubled to 64, split-half rotate on pairs (d, d + 32)
    let inv_f: Vec<f64> = (0..16).map(|i| (VISION_THETA as f64).powf(-(2.0 * i as f64) / 32.0)).collect();
    for (is_k, x_in, gamma, x_out, nh) in [(false, &q_in, &q_gamma, &q_out, heads), (true, &k_in, &k_gamma, &k_out, kv_heads)] {
        // QK RMSNorm equals the plain rmsnorm mirror on each head vector (raw gamma, one rounding)
        let normed = rmsnorm_host(x_in, gamma, rows * nh, hd, VISION_EPS);
        for r in 0..rows {
            for h in 0..nh {
                let base = (r * nh + h) * hd;
                let n = &normed[base..base + hd];
                let o = &x_out[base..base + hd];
                for d in 0..32 {
                    let idx = if d < 16 { (pos_h[r], d) } else { (pos_w[r], d - 16) };
                    let ang = idx.0 as f64 * inv_f[idx.1];
                    let (cs, sn) = (ang.cos(), ang.sin());
                    let lo = f64_of(n[d]);
                    let hi = f64_of(n[d + 32]);
                    assert!(
                        close(bf16_to_f32(o[d]), lo * cs - hi * sn, 5e-3, 1e-2),
                        "{} d {d} r {r}",
                        if is_k { "K" } else { "Q" }
                    );
                    assert!(
                        close(bf16_to_f32(o[d + 32]), hi * cs + lo * sn, 5e-3, 1e-2),
                        "{} d {d} high",
                        if is_k { "K" } else { "Q" }
                    );
                }
            }
        }
    }
    // axis separation: changing pos_h (and not pos_w) leaves the w-axis dims (16..31 and 48..63) bit for bit, and
    // changes the h-axis dims (0..15 and 32..47); changing pos_w does the mirror image
    let pos_h2 = [1i32, 5, 4, 8, 3];
    let (q_h, _) = vision_qk_axial_rope_host(
        &q_in,
        &k_in,
        &q_gamma,
        &k_gamma,
        &pos_h2,
        &pos_w,
        rows,
        heads,
        kv_heads,
        hd,
        VISION_EPS,
        VISION_THETA,
    );
    for r in 0..rows {
        for h in 0..heads {
            let base = (r * heads + h) * hd;
            for d in 0..32 {
                if d < 16 {
                    // the lowest-frequency h dims (af <= 1, inv_freq >= 0.42) move visibly at bf16 resolution; the
                    // higher frequencies rotate by too small an angle to change a bf16 value
                    if d < 2 {
                        assert_ne!(q_h[base + d], q_out[base + d], "h-axis low dim {d} must move when pos_h changes");
                    }
                } else {
                    assert_eq!(q_h[base + d], q_out[base + d], "w-axis low dim {d} must not move");
                    assert_eq!(q_h[base + d + 32], q_out[base + d + 32], "w-axis high dim {d} must not move");
                }
            }
        }
    }
    let pos_w2 = [1i32, 2, 3, 4, 10];
    let (q_w, _) = vision_qk_axial_rope_host(
        &q_in,
        &k_in,
        &q_gamma,
        &k_gamma,
        &pos_h,
        &pos_w2,
        rows,
        heads,
        kv_heads,
        hd,
        VISION_EPS,
        VISION_THETA,
    );
    for r in 0..rows {
        for h in 0..heads {
            let base = (r * heads + h) * hd;
            for d in 0..32 {
                if d < 16 {
                    assert_eq!(q_w[base + d], q_out[base + d], "h-axis low dim {d} must not move when pos_w changes");
                    assert_eq!(q_w[base + d + 32], q_out[base + d + 32], "h-axis high dim {d} must not move");
                } else if d < 18 {
                    assert_ne!(q_w[base + d], q_out[base + d], "w-axis low dim {d} must move when pos_w changes");
                }
            }
        }
    }
}

#[test]
fn vision_bidir_attn_exactness_and_frame_isolation() {
    let (heads, kv_heads, hd) = (16usize, 8usize, 64usize);
    let mut rng = Rng::new(0xabcd_0123_4567_89ab);
    let len0 = 8usize; // 2 x 4
    let len1 = 24usize; // 4 x 6
    let rows = len0 + len1;
    let q = rng.bf16s(rows * heads * hd);
    let k = rng.bf16s(rows * kv_heads * hd);
    let v = rng.bf16s(rows * kv_heads * hd);
    let frame_off = [0i32, len0 as i32, rows as i32];
    let scale = 1.0f32 / (hd as f32).sqrt();
    let out = vision_bidir_attn_host(&q, &k, &v, &frame_off, rows, 2, heads, kv_heads, hd, scale);
    // frame isolation: each frame alone is bit for bit the same
    let o0 = vision_bidir_attn_host(
        &q[..len0 * heads * hd],
        &k[..len0 * kv_heads * hd],
        &v[..len0 * kv_heads * hd],
        &[0, len0 as i32],
        len0,
        1,
        heads,
        kv_heads,
        hd,
        scale,
    );
    let o1 = vision_bidir_attn_host(
        &q[len0 * heads * hd..],
        &k[len0 * kv_heads * hd..],
        &v[len0 * kv_heads * hd..],
        &[0, len1 as i32],
        len1,
        1,
        heads,
        kv_heads,
        hd,
        scale,
    );
    assert_eq!(&o0[..], &out[..len0 * heads * hd]);
    assert_eq!(&o1[..], &out[len0 * heads * hd..]);
    // f64 reference of bidirectional softmax attention for one (row, head) of frame 1: attends every key of frame 1
    let r = len0 + 3;
    let h = 6;
    let g = h / (heads / kv_heads);
    let keys_k: Vec<Vec<u16>> = (len0..rows).map(|t| k[(t * kv_heads + g) * hd..(t * kv_heads + g + 1) * hd].to_vec()).collect();
    let keys_v: Vec<Vec<u16>> = (len0..rows).map(|t| v[(t * kv_heads + g) * hd..(t * kv_heads + g + 1) * hd].to_vec()).collect();
    let qrow = &q[(r * heads + h) * hd..(r * heads + h + 1) * hd];
    // attn_f64_ref attends keys [lo .. n): lo = 0 over the frame's own key list
    let want = attn_f64_ref(qrow, &keys_k, &keys_v, 0, 1.0 / (hd as f64).sqrt());
    let o = &out[(r * heads + h) * hd..(r * heads + h + 1) * hd];
    for d in 0..hd {
        assert!(close(bf16_to_f32(o[d]), want[d], 1e-2, 1e-2), "dim {d}: {} vs {}", bf16_to_f32(o[d]), want[d]);
    }
    // bidirectional: the first row of frame 1 changes when the frame's last key changes (a causal mask would not)
    let mut k2 = k.clone();
    for g2 in 0..kv_heads {
        let i = ((rows - 1) * kv_heads + g2) * hd;
        k2[i] = f32_to_bf16(-bf16_to_f32(k2[i]));
    }
    let out2 = vision_bidir_attn_host(&q, &k2, &v, &frame_off, rows, 2, heads, kv_heads, hd, scale);
    assert_ne!(&out2[len0 * heads * hd..len0 * heads * hd + hd], &out[len0 * heads * hd..len0 * heads * hd + hd]);
    // and frame 0 is untouched (frames do not attend each other)
    assert_eq!(&out2[..len0 * heads * hd], &out[..len0 * heads * hd]);
}

/// LFM3-VL-2B vision attention at the real model shape (`rows = 768`, `heads = 16`, `kv_heads = 8`, `head_dim = 64`,
/// GQA-2) on the tensor-core `vision_bidir_attn_mma_k` mirror: one frame of 768 rows and a multi-frame batch whose frame
/// boundaries (37, 130) straddle 32-row query tiles and 64-key tiles. Selected rows / heads agree with an independent
/// float64 bidirectional oracle within 2e-3, and each frame's output bits are identical to running that frame alone
/// (0-ULP frame isolation: the kernel aligns its key blocks to each frame's own start).
#[test]
fn vision_bidir_attn_vl2b_mma_matches_f64_and_frame_isolation() {
    let (heads, kv_heads, hd) = (16usize, 8usize, 64usize);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let scale64 = 1.0f64 / (hd as f64).sqrt();
    let rows = 768usize;
    let mut rng = Rng::new(0x7ab1_e0d2_5c93_4417);
    let q = rng.bf16s(rows * heads * hd);
    let k = rng.bf16s(rows * kv_heads * hd);
    let v = rng.bf16s(rows * kv_heads * hd);
    let probe_rows = [0usize, 15, 31, 32, 36, 37, 62, 63, 64, 129, 130, 400, 703, 767];
    let frame_sets: [&[i32]; 2] = [&[0, 768], &[0, 37, 130, 768]];
    for (fi, fo) in frame_sets.iter().enumerate() {
        let n_frames = fo.len() - 1;
        let out = vision_bidir_attn_host(&q, &k, &v, fo, rows, n_frames, heads, kv_heads, hd, scale);
        let mut max_abs = 0f64;
        for &r in probe_rows.iter() {
            let mut f = 0usize;
            while f + 1 < n_frames && r >= fo[f + 1] as usize {
                f += 1;
            }
            let lo = fo[f] as usize;
            let hi = fo[f + 1] as usize;
            for &h in &[0usize, 5, 15] {
                let g = h / (heads / kv_heads);
                let keys_k: Vec<Vec<u16>> =
                    (lo..hi).map(|j| k[(j * kv_heads + g) * hd..(j * kv_heads + g + 1) * hd].to_vec()).collect();
                let keys_v: Vec<Vec<u16>> =
                    (lo..hi).map(|j| v[(j * kv_heads + g) * hd..(j * kv_heads + g + 1) * hd].to_vec()).collect();
                let qrow = &q[(r * heads + h) * hd..(r * heads + h + 1) * hd];
                let want = attn_f64_ref(qrow, &keys_k, &keys_v, 0, scale64);
                let obase = (r * heads + h) * hd;
                for d in 0..hd {
                    let got = bf16_to_f32(out[obase + d]) as f64;
                    max_abs = max_abs.max((got - want[d]).abs());
                }
            }
        }
        assert!(max_abs < 2e-3, "frame set {fi}: VL-2B vision max_abs vs f64 oracle {max_abs}");
        // frame isolation: each frame alone is bit for bit the same slice
        for f in 0..n_frames {
            let lo = fo[f] as usize;
            let hi = fo[f + 1] as usize;
            let len = hi - lo;
            let one = vision_bidir_attn_host(
                &q[lo * heads * hd..hi * heads * hd],
                &k[lo * kv_heads * hd..hi * kv_heads * hd],
                &v[lo * kv_heads * hd..hi * kv_heads * hd],
                &[0, len as i32],
                len,
                1,
                heads,
                kv_heads,
                hd,
                scale,
            );
            assert_eq!(&one[..], &out[lo * heads * hd..hi * heads * hd], "frame set {fi} frame {f}: isolation");
        }
    }
}

#[test]
fn layernorm_gelu_exactness_and_row_invariance() {
    let (rows, dim, eps) = (19usize, 1024usize, LN_EPS);
    let mut rng = Rng::new(0xfeed_face_0000_1111);
    let x = rng.bf16s(rows * dim);
    let w = rng.bf16s(dim);
    let b = rng.bf16s(dim);
    let y = layernorm_gelu_host(&x, &w, &b, rows, dim, eps, 0);
    // LayerNorm against an f64 model (population variance, weight + bias, one bf16 rounding)
    for r in 0..rows {
        let xr: Vec<f64> = (0..dim).map(|d| f64_of(x[r * dim + d])).collect();
        let mean = xr.iter().sum::<f64>() / dim as f64;
        let var = xr.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / dim as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();
        for d in 0..dim {
            let want = (xr[d] - mean) * inv * f64_of(w[d]) + f64_of(b[d]);
            assert!(close(bf16_to_f32(y[r * dim + d]), want, 8e-3, 1e-2), "ln r {r} d {d}");
        }
    }
    // row invariance (1 row and 7 rows)
    let y1 = layernorm_gelu_host(&x[4 * dim..5 * dim], &w, &b, 1, dim, eps, 0);
    assert_eq!(&y1[..], &y[4 * dim..5 * dim]);
    let y7 = layernorm_gelu_host(&x[..7 * dim], &w, &b, 7, dim, eps, 0);
    assert_eq!(&y7[..], &y[..7 * dim]);
    // GELU: exact (0.5 x (1 + erf(x / sqrt 2))) against f64, plus the known anchors
    let g = gelu_host(&x, rows * dim);
    for i in 0..rows * dim {
        let xf = f64_of(x[i]);
        let want = 0.5 * xf * (1.0 + erf64(xf / 2f64.sqrt()));
        assert!(close(bf16_to_f32(g[i]), want, 4e-3, 1e-2), "gelu i {i}: {} vs {want}", bf16_to_f32(g[i]));
    }
    let anchors: Vec<f32> = vec![-10.0, -2.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 10.0];
    let ab: Vec<u16> = anchors.iter().map(|&v| f32_to_bf16(v)).collect();
    let ag = gelu_host(&ab, anchors.len());
    for (i, &v) in anchors.iter().enumerate() {
        let want = 0.5 * v as f64 * (1.0 + erf64(v as f64 / 2f64.sqrt()));
        assert!(close(bf16_to_f32(ag[i]), want, 4e-3, 1e-2), "anchor {v}");
    }
    assert_eq!(ag[3], 0, "gelu(0) = 0");
    assert!(bf16_to_f32(ag[0]).abs() < 1e-15, "gelu(-10) is ~0");
    assert_eq!(ag[8], f32_to_bf16(10.0), "gelu(10) = 10 in bf16");
    // mode 2: gelu applied to the fp32 LayerNorm value (not to the rounded LayerNorm output)
    let y2 = layernorm_gelu_host(&x, &w, &b, rows, dim, eps, 2);
    for r in 0..rows {
        let xr: Vec<f64> = (0..dim).map(|d| f64_of(x[r * dim + d])).collect();
        let mean = xr.iter().sum::<f64>() / dim as f64;
        let var = xr.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / dim as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();
        for d in 0..dim {
            let ln = (xr[d] - mean) * inv * f64_of(w[d]) + f64_of(b[d]);
            let want = 0.5 * ln * (1.0 + erf64(ln / 2f64.sqrt()));
            assert!(close(bf16_to_f32(y2[r * dim + d]), want, 1.5e-2, 2e-2), "ln+gelu r {r} d {d}");
        }
    }
    // mode 1 is gelu over rows * dim elements
    assert_eq!(layernorm_gelu_host(&x, &w, &b, rows, dim, eps, 1), g);
}

// ---------------------------------------------------------------------------------------------- graph / split-K

#[test]
fn gqa_attn_ctx_len_pos0_and_split_k_parity() {
    let (n, l, heads, kv_heads, hd) = (24usize, 12usize, 16usize, 4usize, HEAD_DIM);
    let mut rng = Rng::new(0x5151_2a2a_7777_9999);
    let parents = random_tree(&mut rng, n, 8, 4);
    let n = parents.len();
    let depths = depth_of(&parents);
    let paths = paths_of(&parents);
    let pt = path_table_of(&parents);
    let max_pages = 2usize;
    let (k_cache, v_cache, bt) = committed_paged(&mut rng, l, kv_heads, hd, max_pages);
    let tree_k = rng.bf16s(n * kv_heads * hd);
    let tree_v = rng.bf16s(n * kv_heads * hd);
    let q = rng.bf16s(n * heads * hd);
    let pos: Vec<i32> = depths.iter().map(|&d| (l + d) as i32).collect();
    let scale = 1.0f32 / (hd as f32).sqrt();
    let slots_rows = vec![0i32; n];
    let call = |ctx_len: i32| {
        gqa_attn_host(
            &q,
            &k_cache,
            &v_cache,
            Some(&bt),
            &slots_rows,
            &pos,
            Some(&tree_k),
            Some(&tree_v),
            Some(&pt),
            n,
            heads,
            kv_heads,
            hd,
            0,
            max_pages,
            1,
            ctx_len,
            false,
            scale,
        )
    };
    let explicit = call(l as i32);
    let device = call(-1); // usize::MAX on the host: the kernel reads pos[0] on device
    assert_eq!(pos[0], l as i32, "the root row sits at the committed length");
    assert_eq!(explicit, device, "ctx_len from device pos[0] == explicit committed length");

    // every node's tree attention equals serial decoding along its root path bit for bit
    for r in 0..n {
        let mut kc = k_cache.clone();
        let mut vc = v_cache.clone();
        for (j, &node) in paths[r].iter().enumerate() {
            let p = l + j;
            for g in 0..kv_heads {
                let src = (node * kv_heads + g) * hd;
                let dst = (p * kv_heads + g) * hd;
                kc[dst..dst + hd].copy_from_slice(&tree_k[src..src + hd]);
                vc[dst..dst + hd].copy_from_slice(&tree_v[src..src + hd]);
            }
        }
        let o = gqa_attn_host(
            &q[r * heads * hd..(r + 1) * heads * hd],
            &kc,
            &vc,
            Some(&bt),
            &[0],
            &[pos[r]],
            None,
            None,
            None,
            1,
            heads,
            kv_heads,
            hd,
            0,
            max_pages,
            1,
            0,
            false,
            scale,
        );
        assert_eq!(&o[..], &explicit[r * heads * hd..(r + 1) * heads * hd], "node {r}: tree != serial");
    }

    // split-K mirror: device ctx_len, exact row invariance, and agreement with the f64 reference
    let splits = 16usize;
    let split = |ctx_len: i32| {
        gqa_attn_split_host(
            &q,
            &k_cache,
            &v_cache,
            Some(&bt),
            &slots_rows,
            &pos,
            Some(&tree_k),
            Some(&tree_v),
            Some(&pt),
            n,
            heads,
            kv_heads,
            hd,
            0,
            max_pages,
            1,
            ctx_len,
            false,
            scale,
            splits,
        )
    };
    let out_split = split(-1);
    assert_eq!(out_split, split(l as i32), "split-K ctx_len from device pos[0]");
    for r in 0..n {
        let mut kc = k_cache.clone();
        let mut vc = v_cache.clone();
        for (j, &node) in paths[r].iter().enumerate() {
            let p = l + j;
            for g in 0..kv_heads {
                let src = (node * kv_heads + g) * hd;
                let dst = (p * kv_heads + g) * hd;
                kc[dst..dst + hd].copy_from_slice(&tree_k[src..src + hd]);
                vc[dst..dst + hd].copy_from_slice(&tree_v[src..src + hd]);
            }
        }
        let o = gqa_attn_split_host(
            &q[r * heads * hd..(r + 1) * heads * hd],
            &kc,
            &vc,
            Some(&bt),
            &[0],
            &[pos[r]],
            None,
            None,
            None,
            1,
            heads,
            kv_heads,
            hd,
            0,
            max_pages,
            1,
            0,
            false,
            scale,
            splits,
        );
        assert_eq!(&o[..], &out_split[r * heads * hd..(r + 1) * heads * hd], "split-K row {r} invariant");
    }
    let (r, h) = (n - 1, 3usize);
    let g = h / (heads / kv_heads);
    let mut keys_k: Vec<Vec<u16>> = Vec::new();
    let mut keys_v: Vec<Vec<u16>> = Vec::new();
    for p in 0..l {
        keys_k.push(k_cache[(p * kv_heads + g) * hd..(p * kv_heads + g + 1) * hd].to_vec());
        keys_v.push(v_cache[(p * kv_heads + g) * hd..(p * kv_heads + g + 1) * hd].to_vec());
    }
    for &node in &paths[r] {
        keys_k.push(tree_k[(node * kv_heads + g) * hd..(node * kv_heads + g + 1) * hd].to_vec());
        keys_v.push(tree_v[(node * kv_heads + g) * hd..(node * kv_heads + g + 1) * hd].to_vec());
    }
    let qrow = &q[(r * heads + h) * hd..(r * heads + h + 1) * hd];
    let want = attn_f64_ref(qrow, &keys_k, &keys_v, 0, 1.0 / (hd as f64).sqrt());
    for d in 0..hd {
        let got = bf16_to_f32(out_split[(r * heads + h) * hd + d]);
        assert!(close(got, want[d], 1e-2, 1e-2), "split-K f64 dim {d}: {got} vs {}", want[d]);
    }
}

#[test]
fn long_context_l2500_attention_f64_parity_and_row_invariance() {
    let (rows, heads, kv_heads, hd) = (32usize, 16usize, 4usize, HEAD_DIM);
    let l_context = 2500usize;
    let max_pages = (l_context + rows + PAGE_TOKENS - 1) / PAGE_TOKENS;
    let mut rng = Rng::new(0x10c0_de01_2500_aa55);
    let (k_cache, v_cache, bt) = committed_paged(&mut rng, l_context + rows, kv_heads, hd, max_pages);
    let q = rng.bf16s(rows * heads * hd);
    let base = l_context - 1;
    let pos: Vec<i32> = (0..rows).map(|r| (base + r) as i32).collect();
    let slots_rows = vec![0i32; rows];
    let scale = 1.0f32 / (hd as f32).sqrt();
    let run = |q_sub: &[u16], pos_sub: &[i32], nrows: usize| {
        gqa_attn_host(
            q_sub,
            &k_cache,
            &v_cache,
            Some(&bt),
            &slots_rows[..nrows],
            pos_sub,
            None,
            None,
            None,
            nrows,
            heads,
            kv_heads,
            hd,
            0,
            max_pages,
            1,
            0,
            false,
            scale,
        )
    };
    let out32 = run(&q, &pos, rows);
    let out7 = run(&q[..7 * heads * hd], &pos[..7], 7);
    assert_eq!(&out7[..], &out32[..7 * heads * hd], "rows 7 == rows 32");
    let out1a = run(&q[..heads * hd], &pos[..1], 1);
    assert_eq!(&out1a[..], &out32[..heads * hd], "row 0 at rows 1 == rows 32");
    let last = rows - 1;
    let out1 = run(&q[last * heads * hd..(last + 1) * heads * hd], &pos[last..last + 1], 1);
    assert_eq!(&out1[..], &out32[last * heads * hd..(last + 1) * heads * hd], "rows 1 == rows 32");

    // naive FP64 attention over the 2,531-key context at the last row, four heads
    let p = pos[last] as usize;
    let mut max_diff = 0f64;
    for &h in &[0usize, 5, 11, 15] {
        let g = h / (heads / kv_heads);
        let keys_k: Vec<Vec<u16>> =
            (0..=p).map(|t| k_cache[(t * kv_heads + g) * hd..(t * kv_heads + g + 1) * hd].to_vec()).collect();
        let keys_v: Vec<Vec<u16>> =
            (0..=p).map(|t| v_cache[(t * kv_heads + g) * hd..(t * kv_heads + g + 1) * hd].to_vec()).collect();
        let qrow = &q[(last * heads + h) * hd..(last * heads + h + 1) * hd];
        let want = attn_f64_ref(qrow, &keys_k, &keys_v, 0, 1.0 / (hd as f64).sqrt());
        let o = &out32[(last * heads + h) * hd..(last * heads + h + 1) * hd];
        for d in 0..hd {
            max_diff = max_diff.max((bf16_to_f32(o[d]) as f64 - want[d]).abs());
        }
    }
    assert!(max_diff < 1e-3, "L=2500 f64 max diff {max_diff}");

    // sliding window 256 at the same long context is still row invariant and masks the old keys
    let run_w = |q_sub: &[u16], pos_sub: &[i32], nrows: usize| {
        gqa_attn_host(
            q_sub,
            &k_cache,
            &v_cache,
            Some(&bt),
            &slots_rows[..nrows],
            pos_sub,
            None,
            None,
            None,
            nrows,
            heads,
            kv_heads,
            hd,
            SLIDING_WINDOW as i32,
            max_pages,
            1,
            0,
            false,
            scale,
        )
    };
    let w32 = run_w(&q, &pos, rows);
    let w1 = run_w(&q[last * heads * hd..(last + 1) * heads * hd], &pos[last..last + 1], 1);
    assert_eq!(&w1[..], &w32[last * heads * hd..(last + 1) * heads * hd], "sliding row invariant");
    assert_ne!(&w32[last * heads * hd..(last + 1) * heads * hd], &out32[last * heads * hd..(last + 1) * heads * hd]);
}

// ------------------------------------------------------------------------------ batched all-layer commits

/// `conv7_commit_path_all_host` across all 13 short-conv layers is bit-for-bit the per-layer `conv7_commit_path_host`
/// (and leaves the non-target state slots untouched, for every path length from 0 to beyond the 6-row window).
#[test]
fn conv7_commit_path_all_layers_bit_for_bit() {
    let (n_conv, channels, rows, state_slots) = (13usize, 2048usize, 12usize, 3usize);
    let slot = 1usize;
    let mut rng = Rng::new(0xa11_c0de_5123_4567);
    let bcx_layers: Vec<Vec<u16>> = (0..n_conv).map(|_| rng.bf16s(rows * 3 * channels)).collect();
    let init: Vec<Vec<u16>> = (0..n_conv).map(|_| rng.bf16s(state_slots * CONV_STATE * channels)).collect();
    let bcx_refs: Vec<&[u16]> = bcx_layers.iter().map(|v| v.as_slice()).collect();
    let stride = CONV_STATE * channels;
    let slot_range = slot * stride..(slot + 1) * stride;

    for (case, (keep, path)) in
        [(0usize, vec![]), (4usize, vec![0, 3, 2, 5]), (8usize, vec![0, 1, 4, 3, 6, 5, 9, 7])].into_iter().enumerate()
    {
        let path: Vec<i32> = path.into_iter().map(|v| v as i32).collect();
        let mut reference = init.clone();
        let mut ref_slices: Vec<&mut [u16]> = reference.iter_mut().map(|v| v.as_mut_slice()).collect();
        for li in 0..n_conv {
            conv7_commit_path_host(&bcx_layers[li], ref_slices[li], &path, keep, slot, channels, state_slots);
        }
        drop(ref_slices);
        let mut batched = init.clone();
        let mut all_slices: Vec<&mut [u16]> = batched.iter_mut().map(|v| v.as_mut_slice()).collect();
        conv7_commit_path_all_host(&bcx_refs, &mut all_slices, &path, keep, slot, channels, state_slots);
        assert_eq!(batched, reference, "conv7_commit_path_all layer mismatch, keep {keep} case {case}");
        for li in 0..n_conv {
            assert_eq!(&batched[li][slot_range.clone()], &reference[li][slot_range.clone()], "slot {slot} layer {li}");
            for other in 0..state_slots {
                if other != slot {
                    let r = other * stride..(other + 1) * stride;
                    assert_eq!(&batched[li][r.clone()], &init[li][r], "non-target slot {other} layer {li} touched");
                }
            }
        }
        if keep > 0 {
            assert_ne!(&batched[0][slot_range.clone()], &init[0][slot_range.clone()], "keep {keep} must move the state");
        } else {
            assert_eq!(batched, init, "keep 0 is the identity shift");
        }
    }
}

/// `kv_commit_path_all_host` across all 11 attention layers (6 paged + 5 sliding rings) is bit-for-bit the per-layer
/// `kv_commit_path_host`, including paged page-table permutation / page-boundary crossing and ring wrap-around.
#[test]
fn kv_commit_path_all_layers_bit_for_bit() {
    let (n_attn, kv_heads, hd, rows, slots, max_pages) = (11usize, 4usize, 128usize, 16usize, 2usize, 2usize);
    let slot = 1i32;
    let mut rng = Rng::new(0xa11_c0de_7e57_1234);
    let is_ring: Vec<i32> = (0..n_attn).map(|l| i32::from(l % 2 == 1)).collect(); // 6 paged (0), 5 ring (1)
    let paged_tokens = slots * max_pages * PAGE_TOKENS;
    let ring_tokens = slots * RING_TOKENS;
    let k_init: Vec<Vec<u16>> = (0..n_attn)
        .map(|l| {
            let n = if is_ring[l] != 0 { ring_tokens } else { paged_tokens } * kv_heads * hd;
            vec![0x5a5au16; n]
        })
        .collect();
    let v_init: Vec<Vec<u16>> = (0..n_attn)
        .map(|l| {
            let n = if is_ring[l] != 0 { ring_tokens } else { paged_tokens } * kv_heads * hd;
            vec![0xa5a5u16; n]
        })
        .collect();
    let k_row_layers: Vec<Vec<u16>> = (0..n_attn).map(|_| rng.bf16s(rows * kv_heads * hd)).collect();
    let v_row_layers: Vec<Vec<u16>> = (0..n_attn).map(|_| rng.bf16s(rows * kv_heads * hd)).collect();
    let k_rows: Vec<&[u16]> = k_row_layers.iter().map(|v| v.as_slice()).collect();
    let v_rows: Vec<&[u16]> = v_row_layers.iter().map(|v| v.as_slice()).collect();
    // non-identity page table: slot 0 -> pages 2, 3; slot 1 -> pages 1, 0
    let block_table = [2i32, 3, 1, 0];
    let path_cases: [(&[i32], usize, usize); 2] = [(&[0, 3, 2, 5], 4, 254), (&[7, 1, 4, 6], 4, 510)];

    for (case, &(path, keep, base_pos)) in path_cases.iter().enumerate() {
        let path: Vec<i32> = path.to_vec();
        let mut ref_k = k_init.clone();
        let mut ref_v = v_init.clone();
        {
            let mut rk: Vec<&mut [u16]> = ref_k.iter_mut().map(|v| v.as_mut_slice()).collect();
            let mut rv: Vec<&mut [u16]> = ref_v.iter_mut().map(|v| v.as_mut_slice()).collect();
            for li in 0..n_attn {
                let ring = is_ring[li] != 0;
                kv_commit_path_host(
                    &k_row_layers[li],
                    &v_row_layers[li],
                    &path,
                    keep,
                    base_pos,
                    slot,
                    if ring { None } else { Some(&block_table) },
                    rk[li],
                    rv[li],
                    kv_heads,
                    hd,
                    max_pages,
                    slots,
                    ring,
                );
            }
        }
        let mut k_all = k_init.clone();
        let mut v_all = v_init.clone();
        {
            let mut ka: Vec<&mut [u16]> = k_all.iter_mut().map(|v| v.as_mut_slice()).collect();
            let mut va: Vec<&mut [u16]> = v_all.iter_mut().map(|v| v.as_mut_slice()).collect();
            kv_commit_path_all_host(
                &k_rows,
                &v_rows,
                &mut ka,
                &mut va,
                &is_ring,
                &path,
                keep,
                base_pos,
                slot,
                Some(&block_table),
                kv_heads,
                hd,
                max_pages,
                slots,
            );
        }
        assert_eq!(k_all, ref_k, "kv_commit_path_all K mismatch, case {case}");
        assert_eq!(v_all, ref_v, "kv_commit_path_all V mismatch, case {case}");
        let row = kv_heads * hd;
        for li in 0..n_attn {
            if is_ring[li] != 0 {
                // slot 0's ring is untouched; slot 1's ring moved
                assert_eq!(&k_all[li][..RING_TOKENS * row], &k_init[li][..RING_TOKENS * row], "ring slot 0 K layer {li}");
                assert_ne!(&k_all[li][RING_TOKENS * row..], &k_init[li][RING_TOKENS * row..], "ring slot 1 K layer {li}");
            } else {
                // pages 2 and 3 belong to slot 0 and stay untouched; slot 1 writes pages 1 and 0
                assert_eq!(
                    &k_all[li][2 * PAGE_TOKENS * row..],
                    &k_init[li][2 * PAGE_TOKENS * row..],
                    "paged slot 0 K layer {li}"
                );
                assert_eq!(
                    &v_all[li][2 * PAGE_TOKENS * row..],
                    &v_init[li][2 * PAGE_TOKENS * row..],
                    "paged slot 0 V layer {li}"
                );
                assert_ne!(
                    &k_all[li][..2 * PAGE_TOKENS * row],
                    &k_init[li][..2 * PAGE_TOKENS * row],
                    "paged slot 1 K layer {li}"
                );
            }
        }
    }
}

/// Greedy argmax host mirror (`gb_lfm3_argmax_bf16`): value DESC, lower id on ties, NaN -> -inf, -0 -> +0 — the exact
/// top-1 of `glue::topk` — checked against an independent reference on random rows, deliberate tie / NaN / signed-zero
/// rows, scalar and uint4 vocab lengths, and for row invariance (a row's `(id, val)` does not depend on the batch).
#[test]
fn argmax_bf16_topk1_order_ties_nan_and_row_invariance() {
    // Independent reference from the documented contract: canonical bf16 (NaN -> -inf, -0 -> +0), strict `>` scan
    // keeping the earliest (lowest) id on equal values.
    fn canonical(bits: u16) -> f32 {
        let u = if bits & 0x7FFF > 0x7F80 {
            0xFF80
        } else if bits & 0x7FFF == 0 {
            0
        } else {
            bits
        };
        bf16_to_f32(u)
    }
    fn reference_row(row: &[u16]) -> (i32, f32) {
        let mut best_id = 0i32;
        let mut best_v = canonical(row[0]);
        for (i, &b) in row.iter().enumerate().skip(1) {
            let v = canonical(b);
            if v > best_v {
                best_v = v;
                best_id = i as i32;
            }
        }
        (best_id, best_v)
    }

    // 1. Deliberate ties, NaNs and signed zeros (vocab 97 walks the scalar path; vocab 128000 walks the uint4 path).
    for vocab in [1usize, 8, 97, 128000] {
        let mut rows_bits: Vec<Vec<u16>> = Vec::new();
        // max at ids 5, 10 and 3 (equal bf16 value 3.0) -> lowest id 3, value 3.0
        let mut r = vec![f32_to_bf16(0.5); vocab];
        for &i in &[3usize, 5, 10] {
            if i < vocab {
                r[i] = f32_to_bf16(3.0);
            }
        }
        rows_bits.push(r);
        // all NaN (several bit patterns) -> NaN reads as -inf, id 0, value -inf
        let nans = [0x7FC0u16, 0xFFC0, 0x7F81, 0xFFFF];
        rows_bits.push((0..vocab).map(|i| nans[i % nans.len()]).collect());
        // a finite max beats NaN and -inf even when they come earlier
        let mut r = vec![0xFF80u16; vocab];
        for i in 0..vocab.min(4) {
            r[i] = if i % 2 == 0 { 0x7FC0 } else { 0xFF80 };
        }
        r[vocab - 1] = f32_to_bf16(-1.25);
        rows_bits.push(r);
        // +0/-0 tie: -0 (0x8000) and +0 (0x0000) both read as +0.0 and tie to the lower id
        let mut r = vec![0x8000u16; vocab];
        r[0] = 0x8000;
        if vocab > 2 {
            r[2] = 0x0001;
        }
        let zero_at = vocab.min(3) - 1;
        r[zero_at] = 0x0000;
        rows_bits.push(r);
        // negative values only: the least-negative (largest) wins, -0.0 (canonical +0) would beat it if present
        rows_bits.push((0..vocab).map(|i| f32_to_bf16(-1.0 - (i % 7) as f32 * 0.25)).collect());
        // the largest finite magnitude
        let mut r = vec![0x8001u16; vocab]; // -smallest subnormal
        r[vocab / 2] = f32_to_bf16(7.75);
        rows_bits.push(r);

        let rows = rows_bits.len();
        let flat: Vec<u16> = rows_bits.iter().flatten().copied().collect();
        let (ids, vals) = argmax_bf16_host(&flat, rows, vocab);
        for (ri, row) in rows_bits.iter().enumerate() {
            let (rid, rv) = reference_row(row);
            assert_eq!(ids[ri], rid, "vocab {vocab} row {ri}: id");
            assert_eq!(vals[ri].to_bits(), rv.to_bits(), "vocab {vocab} row {ri}: value bits");
        }
        // single-row calls equal the batch rows (row invariance)
        for ri in 0..rows {
            let (sid, sv) = argmax_bf16_host(&rows_bits[ri], 1, vocab);
            assert_eq!((sid[0], sv[0].to_bits()), (ids[ri], vals[ri].to_bits()), "vocab {vocab} row {ri} alone");
        }
    }

    // 2. Random rows across vocab lengths (uint4 and scalar paths), row invariance 1 vs 24 rows, and key round-trip.
    let mut rng = Rng::new(0x0a7a_11a3_5eed_1357);
    for (vocab, rows) in [(4096usize, 24usize), (128000, 4), (1031, 7), (63, 24)] {
        let logits = rng.bf16s(rows * vocab);
        let (ids, vals) = argmax_bf16_host(&logits, rows, vocab);
        for ri in 0..rows {
            let row = &logits[ri * vocab..(ri + 1) * vocab];
            let (rid, rv) = reference_row(row);
            assert_eq!(ids[ri], rid, "random vocab {vocab} row {ri}: id");
            assert_eq!(vals[ri].to_bits(), rv.to_bits(), "random vocab {vocab} row {ri}: value bits");
            let (sid, sv) = argmax_bf16_host(row, 1, vocab);
            assert_eq!((sid[0], sv[0].to_bits()), (ids[ri], vals[ri].to_bits()), "random row {ri} alone");
        }
    }

    // 3. Key <-> (value, id) round trip matches the canonical bf16 value for every interesting bit pattern.
    for &bits in &[0u16, 0x8000, 0x0001, 0x8001, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0xFFFF] {
        let id = 17u32;
        let key = topk1_key_host(bits, id);
        let (did, dv) = topk1_decode_host(key);
        assert_eq!(did, id as i32, "key decode id for {bits:#06x}");
        assert_eq!(dv.to_bits(), canonical(bits).to_bits(), "key decode value for {bits:#06x}");
    }
}

// ------------------------------------------------------------------------------------------------ tensor-core MMA tree attention

/// Root-to-node ancestor bitmask of `row`: bit `d` is set when the row's `path_table` has a valid node at depth `d`.
fn tree_anc_mask(parents: &[i32], row: usize) -> u128 {
    let mut mask = 0u128;
    let mut q = row as i32;
    let mut d = 0usize;
    while q >= 0 {
        mask |= 1u128 << d;
        d += 1;
        q = parents[q as usize];
    }
    mask
}

/// Both the tensor-core shared-KV tree mirror (`gqa_attn_tree_mma_host`) and the Wave-14 legacy per-(row, head) mirror
/// (`gqa_attn_host`) match an independent float64 model within 3e-3 (bf16 output ulps) across rows = 1, 8, 16, 24, 32,
/// ctx_len = 17, 128, 300, 1024, full paged attention and the 512-token sliding ring (window 512), with a tree ancestor
/// mask; and the MMA mirror is bit-for-bit row-invariant across rows = 16, 24 and 32 (rows 0..16 of the 24/32-row calls
/// equal the 16-row call).
#[test]
fn gqa_tree_mma_and_legacy_match_f64_and_row_invariance() {
    let (heads, kv_heads, hd) = (16usize, 4usize, HEAD_DIM);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let scale64 = 1.0f64 / (hd as f64).sqrt();
    let mut rng = Rng::new(0x17a4_9c3d_51f0_8b21);
    let parents = random_tree(&mut rng, 32, 10, 4);
    let n = parents.len();
    assert_eq!(n, 32, "the random tree fills all 32 rows");
    let depths = depth_of(&parents);
    let paths = paths_of(&parents);
    let pt = path_table_of(&parents);
    let anc: Vec<u128> = (0..n).map(|r| tree_anc_mask(&parents, r)).collect();
    for r in 0..n {
        assert_eq!(anc[r], (1u128 << (depths[r] + 1)) - 1, "ancestor mask row {r}");
    }
    let tree_k = rng.bf16s(n * kv_heads * hd);
    let tree_v = rng.bf16s(n * kv_heads * hd);
    let q = rng.bf16s(n * heads * hd);
    for &l in &[17usize, 128, 300, 1024] {
        let pos: Vec<i32> = depths.iter().map(|&d| (l + d) as i32).collect();
        let slots = vec![0i32; n];
        for &(ring, window) in &[(false, 0i32), (true, 512i32)] {
            let max_pages = if ring { 0 } else { (l + n + PAGE_TOKENS - 1) / PAGE_TOKENS };
            let (k_cache, v_cache, bt) = if ring {
                let (k, v) = committed_ring(&mut rng, l, kv_heads, hd);
                (k, v, None)
            } else {
                let (k, v, bt) = committed_paged(&mut rng, l, kv_heads, hd, max_pages);
                (k, v, Some(bt))
            };
            let run_mma = |rows: usize| {
                gqa_attn_tree_mma_host(
                    &q[..rows * heads * hd],
                    &k_cache,
                    &v_cache,
                    bt.as_deref(),
                    &slots[..rows],
                    &pos[..rows],
                    Some(&tree_k),
                    Some(&tree_v),
                    Some(&pt),
                    rows,
                    heads,
                    kv_heads,
                    hd,
                    window,
                    max_pages,
                    1,
                    l as i32,
                    ring,
                    scale,
                )
            };
            let run_legacy = |rows: usize| {
                gqa_attn_host(
                    &q[..rows * heads * hd],
                    &k_cache,
                    &v_cache,
                    bt.as_deref(),
                    &slots[..rows],
                    &pos[..rows],
                    Some(&tree_k),
                    Some(&tree_v),
                    Some(&pt),
                    rows,
                    heads,
                    kv_heads,
                    hd,
                    window,
                    max_pages,
                    1,
                    l as i32,
                    ring,
                    scale,
                )
            };
            let out_mma32 = run_mma(32);
            let out_mma24 = run_mma(24);
            let out_mma16 = run_mma(16);
            let out_mma8 = run_mma(8);
            let out_mma1 = run_mma(1);
            assert_eq!(&out_mma32[..24 * heads * hd], &out_mma24[..], "mma l={l} ring={ring}: rows 32 != 24");
            assert_eq!(&out_mma32[..16 * heads * hd], &out_mma16[..], "mma l={l} ring={ring}: rows 32 != 16");
            assert_eq!(&out_mma32[..8 * heads * hd], &out_mma8[..], "mma l={l} ring={ring}: rows 32 != 8");
            assert_eq!(&out_mma32[..heads * hd], &out_mma1[..], "mma l={l} ring={ring}: row 0 != 1-row");
            let out_legacy32 = run_legacy(32);
            let out_legacy24 = run_legacy(24);
            let out_legacy16 = run_legacy(16);
            let out_legacy8 = run_legacy(8);
            let out_legacy1 = run_legacy(1);
            assert_eq!(&out_legacy32[..24 * heads * hd], &out_legacy24[..], "legacy l={l} ring={ring}: rows 32 != 24");
            assert_eq!(&out_legacy32[..16 * heads * hd], &out_legacy16[..], "legacy l={l} ring={ring}: rows 32 != 16");
            assert_eq!(&out_legacy32[..8 * heads * hd], &out_legacy8[..], "legacy l={l} ring={ring}: rows 32 != 8");
            assert_eq!(&out_legacy32[..heads * hd], &out_legacy1[..], "legacy l={l} ring={ring}: row 0 != 1-row");
            // Independent float64 attention on selected rows/heads against both kernels' mirrors.
            for &r in &[0usize, 15, 31] {
                let p = pos[r] as usize;
                let lo = if window > 0 { (p as i64 - window as i64 + 1).max(0) as usize } else { 0 };
                for &h in &[0usize, 7, 15] {
                    let g = h / (heads / kv_heads);
                    let mut keys_k: Vec<Vec<u16>> = Vec::with_capacity(p + 1);
                    let mut keys_v: Vec<Vec<u16>> = Vec::with_capacity(p + 1);
                    for j in 0..=p {
                        if j < l {
                            let off = if ring { ((j % RING_TOKENS) * kv_heads + g) * hd } else { (j * kv_heads + g) * hd };
                            keys_k.push(k_cache[off..off + hd].to_vec());
                            keys_v.push(v_cache[off..off + hd].to_vec());
                        } else {
                            let d = j - l;
                            assert!(((anc[r] >> d) & 1) == 1, "ancestor mask l={l} r={r} d={d}");
                            let node = paths[r][d];
                            let off = (node * kv_heads + g) * hd;
                            keys_k.push(tree_k[off..off + hd].to_vec());
                            keys_v.push(tree_v[off..off + hd].to_vec());
                        }
                    }
                    let qrow = &q[(r * heads + h) * hd..(r * heads + h + 1) * hd];
                    let want = attn_f64_ref(qrow, &keys_k, &keys_v, lo, scale64);
                    let obase = (r * heads + h) * hd;
                    let mut diff_mma = 0f64;
                    let mut diff_legacy = 0f64;
                    for d in 0..hd {
                        let got_mma = bf16_to_f32(out_mma32[obase + d]) as f64;
                        let got_legacy = bf16_to_f32(out_legacy32[obase + d]) as f64;
                        diff_mma = diff_mma.max((got_mma - want[d]).abs());
                        diff_legacy = diff_legacy.max((got_legacy - want[d]).abs());
                    }
                    assert!(diff_mma < 3e-3, "mma f64 l={l} ring={ring} window={window} r={r} h={h}: max diff {diff_mma}");
                    assert!(
                        diff_legacy < 3e-3,
                        "legacy f64 l={l} ring={ring} window={window} r={r} h={h}: max diff {diff_legacy}"
                    );
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ fused SwiGLU + rot_in

/// `swiglu_rot_in_frag_host` is `glue::swiglu` followed by `gb_exl3_rotate_in` / `gb_exl3_rotate_in_frag` bit for bit
/// at rows = 1, 16, 24 and 32 (both layouts), i.e. 0 differing bits; and one 128-block equals an independent float64
/// Walsh-Hadamard model within one fp16 ulp.
#[test]
fn swiglu_rot_in_frag_is_bit_identical_to_swiglu_then_exl3_forward() {
    let hidden = 512usize;
    let mut rng = Rng::new(0x51a7_9e3d_0b2c_4f61);
    let suh_f16: Vec<u16> = (0..hidden).map(|_| f32_to_f16_bits(0.5 + rng.f32() * 0.5)).collect();
    for &rows in &[1usize, 16, 24, 32, 33, 48, 49, 64] {
        let gate = rng.bf16s(rows * hidden);
        let up = rng.bf16s(rows * hidden);
        let act = swiglu_host(&gate, &up, rows * hidden);
        let want_row = rot_in_host(&act, &suh_f16, rows, hidden);
        let want_frag = rot_in_frag_host(&act, &suh_f16, rows, hidden);
        let got_row = swiglu_rot_in_frag_host(&gate, &up, &suh_f16, rows, hidden, false);
        let got_frag = swiglu_rot_in_frag_host(&gate, &up, &suh_f16, rows, hidden, true);
        assert_eq!(got_row.len(), rows * hidden);
        assert_eq!(got_frag.len(), rows.div_ceil(16) * 16 * hidden);
        let diff_row = got_row.iter().zip(want_row.iter()).filter(|(a, b)| a != b).count();
        let diff_frag = got_frag.iter().zip(want_frag.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(diff_row, 0, "rows {rows}: fused row-major != swiglu + rot_in ({diff_row} differing fp16)");
        assert_eq!(diff_frag, 0, "rows {rows}: fused fragment layout != swiglu + rot_in_frag ({diff_frag} differing fp16)");
    }
    // one row, the model's 7680-wide intermediate: still 0 differing bits
    let hidden = 7680usize;
    let gate = rng.bf16s(hidden);
    let up = rng.bf16s(hidden);
    let suh: Vec<u16> = (0..hidden).map(|_| f32_to_f16_bits(0.5 + rng.f32() * 0.5)).collect();
    let act = swiglu_host(&gate, &up, hidden);
    let want = rot_in_host(&act, &suh, 1, hidden);
    let got = swiglu_rot_in_frag_host(&gate, &up, &suh, 1, hidden, false);
    assert_eq!(got.iter().zip(want.iter()).filter(|(a, b)| a != b).count(), 0, "rows 1 hidden 7680");
    // independent float64 model of the first 128-block: y[c] = sum_k a[k] * (-1)^popcount(c & k) / sqrt(128)
    let row = &got[..128];
    let mut a = [0f64; 128];
    for (k, ak) in a.iter_mut().enumerate() {
        *ak = f64_of(act[k]) * f16_bits_to_f32(suh[k]) as f64;
    }
    for c in 0..128 {
        let mut sum = 0f64;
        for k in 0..128 {
            sum += a[k] * if ((c & k).count_ones() & 1) == 0 { 1.0 } else { -1.0 };
        }
        let want64 = sum / (128f64).sqrt();
        let got64 = f16_bits_to_f32(row[c]) as f64;
        assert!((got64 - want64).abs() <= 1e-3 * want64.abs().max(1.0), "block c={c}: {got64} vs {want64}");
    }
}

// ------------------------------------------------------------------------------------------------ conv7 0-ULP

/// Multi-step short-conv chain: 1-row serial `conv7_forward`, batched chain windows and exact tree windows (random
/// trees and degenerate chains) with `conv7_commit_path` state shifts all agree 0 ULP at every step and every state
/// word. Covers `conv7_tree_k` vs `conv7_forward_k` tap order (k = 0..6) and BF16 `u = bf16(B * x)` rounding.
#[test]
fn conv7_serial_vs_tree_is_0_ulp_bit_identical() {
    let (ch, total) = (64usize, 56usize);
    let mut rng = Rng::new(0xc0f7_5e1a_9b2d_7e41);
    let bcx = rng.bf16s(total * 3 * ch);
    let weight = rng.bf16s(ch * CONV_K);
    let state0 = rng.bf16s(CONV_STATE * ch);

    // `state_serial` is the chain/serial decode that consumes the committed accepted tokens one at a time.
    let mut st_serial = state0.clone();
    let mut st_tree = state0.clone();
    let mut accepted_rows: Vec<usize> = Vec::new();
    let mut serial_outs: Vec<u16> = Vec::new();
    let mut pos = 0usize;
    let mut round = 0usize;
    while pos < total {
        // alternate random trees and degenerate chains (the chain covers depth > CONV_K)
        let chain = round % 2 == 1;
        let want = std::cmp::min(if chain { 12 } else { 8 }, total - pos);
        let parents: Vec<i32> = if chain { (0..want as i32).map(|i| i - 1).collect() } else { random_tree(&mut rng, want, 6, 3) };
        let cap = parents.len();
        assert!(cap >= 1 && cap <= want);
        let depths = depth_of(&parents);
        let paths = paths_of(&parents);
        let win = &bcx[pos * 3 * ch..(pos + cap) * 3 * ch];
        let y_tree = conv7_tree_host(win, &weight, &st_tree, &parents, cap, ch, 0, 1);
        // every node equals serial decoding of its own root path from the same committed state, bit for bit
        for r in 0..cap {
            let mut rows_p = Vec::with_capacity(paths[r].len() * 3 * ch);
            for &node in &paths[r] {
                rows_p.extend_from_slice(&win[node * 3 * ch..(node + 1) * 3 * ch]);
            }
            let mut stp = st_tree.clone();
            let yp = conv7_forward_host(&rows_p, &weight, &mut stp, &[0], &[0], &[paths[r].len() as i32], ch, None);
            for (k, &node) in paths[r].iter().enumerate() {
                assert_eq!(
                    &y_tree[node * ch..(node + 1) * ch],
                    &yp[k * ch..(k + 1) * ch],
                    "round {round} node {node} depth {k}: conv tree != per-path serial conv"
                );
            }
        }
        // degenerate chain: tree rows == chain window forward bit for bit, and the state after the chain
        let mut st_chain = st_tree.clone();
        if chain {
            let y_chain = conv7_forward_host(win, &weight, &mut st_chain, &[0], &[0], &[cap as i32], ch, None);
            assert_eq!(y_tree, y_chain, "round {round}: degenerate chain tree conv != chain conv");
        }
        // commit a root-to-leaf path on the tree slot and the same token rows as a chain on the serial state
        let path: Vec<usize> = if chain {
            (0..cap).collect()
        } else {
            let leaf = (0..cap).max_by_key(|&i| depths[i]).unwrap();
            paths[leaf].clone()
        };
        let mut rows_path = Vec::with_capacity(path.len() * 3 * ch);
        for &node in &path {
            rows_path.extend_from_slice(&win[node * 3 * ch..(node + 1) * 3 * ch]);
        }
        let y_ser = conv7_forward_host(&rows_path, &weight, &mut st_serial, &[0], &[0], &[path.len() as i32], ch, None);
        serial_outs.extend_from_slice(&y_ser);
        for &node in &path {
            accepted_rows.push(pos + node);
        }
        let path_i32: Vec<i32> = path.iter().map(|&n| n as i32).collect();
        conv7_commit_path_host(win, &mut st_tree, &path_i32, path.len(), 0, ch, 1);
        assert_eq!(st_tree, st_serial, "round {round}: committed conv state != serial state at {}", pos + path.len());
        if chain {
            assert_eq!(st_tree, st_chain, "round {round}: chain tree commit state != chain forward state");
        }
        for (k, &node) in path.iter().enumerate() {
            assert_eq!(
                &y_tree[node * ch..(node + 1) * ch],
                &y_ser[k * ch..(k + 1) * ch],
                "round {round} accepted node {node} step {k}: tree != serial chain"
            );
        }
        pos += path.len();
        round += 1;
    }
    assert_eq!(pos, total, "the tree rounds cover the whole chain");
    // one serial chain over the whole accepted token stream from state0 == the per-round accepted outputs and state
    let mut acc_bcx = Vec::with_capacity(accepted_rows.len() * 3 * ch);
    for &r in &accepted_rows {
        acc_bcx.extend_from_slice(&bcx[r * 3 * ch..(r + 1) * 3 * ch]);
    }
    let mut st_ref = state0.clone();
    let y_ref = conv7_forward_host(&acc_bcx, &weight, &mut st_ref, &[0], &[0], &[accepted_rows.len() as i32], ch, None);
    assert_eq!(st_serial, st_ref, "serial state after the accepted stream != 1-row serial decode");
    assert_eq!(serial_outs, y_ref, "per-round accepted conv outputs != one serial chain over the accepted stream");
    assert_eq!(st_tree, st_ref, "final tree conv state != serial chain state");
}

// ------------------------------------------------------------------------------------------------ MMA attn 0-ULP

/// Tensor-core MMA attention mirror: serial (1-row, all keys in the committed cache — the model's serial decode),
/// chain (degenerate tree) and tree nodes all match 0 ULP at ctx_len = 17, 63, 64, 65, 511, 512, 513 and 600 for
/// BOTH full paged attention and the 256-token sliding ring (window wraparound), including depths past the trailing
/// 16-key window (tree keys in the absolute 16-key block region). Also proves the "serial passes its current token
/// as a 1-node tree" equivalence.
#[test]
fn gqa_attn_mma_serial_vs_tree_full_and_sliding_ring_is_0_ulp_bit_identical() {
    let (heads, kv_heads, hd) = (16usize, 4usize, HEAD_DIM);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut rng = Rng::new(0x7117_0b5e_c4d2_a9f3);
    for &ctx in &[17usize, 63, 64, 65, 511, 512, 513, 600] {
        for &(ring, window) in &[(false, 0i32), (true, SLIDING_WINDOW as i32)] {
            // (1) a random tree of 24 nodes, depth up to 9, and (2) a 20-node chain (depth 19 > tail 16)
            let rand_parents = random_tree(&mut rng, 24, 9, 3);
            let rand_parents = if rand_parents.len() < 24 { random_tree(&mut rng, 24, 12, 4) } else { rand_parents };
            let chain_parents: Vec<i32> = (0..20i32).map(|i| i - 1).collect();
            for (shape, parents) in [("random", rand_parents), ("chain", chain_parents)] {
                let n = parents.len();
                let depths = depth_of(&parents);
                let paths = paths_of(&parents);
                let pt = path_table_of(&parents);
                let max_depth = *depths.iter().max().unwrap();
                let tree_k = rng.bf16s(n * kv_heads * hd);
                let tree_v = rng.bf16s(n * kv_heads * hd);
                let q = rng.bf16s(n * heads * hd);
                let pos: Vec<i32> = depths.iter().map(|&d| (ctx + d) as i32).collect();
                let slots_rows = vec![0i32; n];
                let max_pages = if ring { 0 } else { (ctx + max_depth + 1 + PAGE_TOKENS - 1) / PAGE_TOKENS };
                let (k_cache, v_cache, bt) = if ring {
                    let (k, v) = committed_ring(&mut rng, ctx, kv_heads, hd);
                    (k, v, None)
                } else {
                    let (k, v, bt) = committed_paged(&mut rng, ctx, kv_heads, hd, max_pages);
                    (k, v, Some(bt))
                };
                let out_tree = gqa_attn_tree_mma_host(
                    &q,
                    &k_cache,
                    &v_cache,
                    bt.as_deref(),
                    &slots_rows,
                    &pos,
                    Some(&tree_k),
                    Some(&tree_v),
                    Some(&pt),
                    n,
                    heads,
                    kv_heads,
                    hd,
                    window,
                    max_pages,
                    1,
                    ctx as i32,
                    ring,
                    scale,
                );
                let write_kv = |kc: &mut Vec<u16>, vc: &mut Vec<u16>, p: usize, node: usize| {
                    for gh in 0..kv_heads {
                        let src = (node * kv_heads + gh) * hd;
                        let dst = if ring { ((p % RING_TOKENS) * kv_heads + gh) * hd } else { (p * kv_heads + gh) * hd };
                        kc[dst..dst + hd].copy_from_slice(&tree_k[src..src + hd]);
                        vc[dst..dst + hd].copy_from_slice(&tree_v[src..src + hd]);
                    }
                };
                for r in 0..n {
                    let d = depths[r];
                    assert_eq!(pos[r], (ctx + d) as i32);
                    // serial decode at position ctx + d: committed cache holds the whole root path
                    let mut kc = k_cache.clone();
                    let mut vc = v_cache.clone();
                    for (j, &node) in paths[r].iter().enumerate() {
                        write_kv(&mut kc, &mut vc, ctx + j, node);
                    }
                    let serial = gqa_attn_tree_mma_host(
                        &q[r * heads * hd..(r + 1) * heads * hd],
                        &kc,
                        &vc,
                        bt.as_deref(),
                        &[0i32],
                        &[pos[r]],
                        None,
                        None,
                        None,
                        1,
                        heads,
                        kv_heads,
                        hd,
                        window,
                        max_pages,
                        1,
                        0,
                        ring,
                        scale,
                    );
                    assert_eq!(
                        &serial[..],
                        &out_tree[r * heads * hd..(r + 1) * heads * hd],
                        "ctx={ctx} ring={ring} shape={shape} node {r} depth {d}: serial (all-cache) != tree"
                    );
                    // ... and serial with its own current token supplied as the single tree node (ctx_len = pos,
                    // path [0]) is the same bit-for-bit
                    let mut kc_pre = k_cache.clone();
                    let mut vc_pre = v_cache.clone();
                    for (j, &node) in paths[r].iter().enumerate().take(d) {
                        write_kv(&mut kc_pre, &mut vc_pre, ctx + j, node);
                    }
                    let own_k = &tree_k[paths[r][d] * kv_heads * hd..(paths[r][d] + 1) * kv_heads * hd];
                    let own_v = &tree_v[paths[r][d] * kv_heads * hd..(paths[r][d] + 1) * kv_heads * hd];
                    let mut pt1 = vec![-1i32; PATH_STRIDE];
                    pt1[0] = 0;
                    let serial_tree = gqa_attn_tree_mma_host(
                        &q[r * heads * hd..(r + 1) * heads * hd],
                        &kc_pre,
                        &vc_pre,
                        bt.as_deref(),
                        &[0i32],
                        &[pos[r]],
                        Some(own_k),
                        Some(own_v),
                        Some(&pt1),
                        1,
                        heads,
                        kv_heads,
                        hd,
                        window,
                        max_pages,
                        1,
                        pos[r],
                        ring,
                        scale,
                    );
                    assert_eq!(
                        &serial_tree[..],
                        &serial[..],
                        "ctx={ctx} ring={ring} shape={shape} node {r}: serial-as-tree != serial"
                    );
                }
            }
        }
    }
}

// ------------------------------------------------------------------- fused rot-in producer kernels 0-ULP

fn f16_vec(rng: &mut Rng, n: usize) -> Vec<u16> {
    (0..n).map(|_| f32_to_f16_bits(0.5 + rng.f32() * 0.5)).collect()
}

fn chain_parents(rows: usize) -> Vec<i32> {
    (0..rows as i32).map(|i| i - 1).collect()
}

#[test]
fn rmsnorm_rot_in_is_0_ulp_bit_identical() {
    let dim = 512usize;
    let mut rng = Rng::new(0x7a11_b0c5_1234_9e01);
    let gamma = rng.bf16s(dim);
    let suh = f16_vec(&mut rng, dim);
    for &rows in &[1usize, 16, 24, 32, 33, 48, 49, 64] {
        let frag = rows > 16;
        let x = rng.bf16s(rows * dim);
        let normed = rmsnorm_host(&x, &gamma, rows, dim, RMS_EPS);
        let want = if frag { rot_in_frag_host(&normed, &suh, rows, dim) } else { rot_in_host(&normed, &suh, rows, dim) };
        let got = rmsnorm_rot_in_host(&x, &gamma, &suh, rows, dim, RMS_EPS, frag);
        assert_eq!(got.len(), if frag { rows.div_ceil(16) * 16 * dim } else { rows * dim });
        let diff = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "rows {rows}: rmsnorm_rot_in != rmsnorm + rot_in ({diff} differing fp16)");
    }
}

#[test]
fn rmsnorm_add_norm_rot_in_is_0_ulp_bit_identical() {
    let dim = 512usize;
    let mut rng = Rng::new(0x7a12_b0c5_5678_9e02);
    let gamma1 = rng.bf16s(dim);
    let gamma2 = rng.bf16s(dim);
    let suhs_all = [f16_vec(&mut rng, dim), f16_vec(&mut rng, dim), f16_vec(&mut rng, dim)];
    for &rows in &[1usize, 16, 24, 32, 33, 48, 49, 64] {
        let frag = rows > 16;
        let x = rng.bf16s(rows * dim);
        let resid = rng.bf16s(rows * dim);
        for n_out in 1..=3usize {
            let suhs = &suhs_all[..n_out];
            let mut want_resid = resid.clone();
            let normed = rmsnorm_add_norm_host(&x, &gamma1, &mut want_resid, &gamma2, rows, dim, RMS_EPS);
            let want: Vec<Vec<u16>> = suhs
                .iter()
                .map(|suh| if frag { rot_in_frag_host(&normed, suh, rows, dim) } else { rot_in_host(&normed, suh, rows, dim) })
                .collect();
            let mut got_resid = resid.clone();
            let suh_refs: Vec<&[u16]> = suhs.iter().map(|s| s.as_slice()).collect();
            let got = rmsnorm_add_norm_rot_in_host(&x, &gamma1, &mut got_resid, &gamma2, &suh_refs, rows, dim, RMS_EPS, frag);
            assert_eq!(got_resid, want_resid, "rows {rows} n_out {n_out}: resid differs");
            for o in 0..n_out {
                let diff = got[o].iter().zip(want[o].iter()).filter(|(a, b)| a != b).count();
                assert_eq!(diff, 0, "rows {rows} n_out {n_out} o {o}: {diff} differing fp16");
            }
        }
    }
}

#[test]
fn gate_mul_rot_in_is_0_ulp_bit_identical() {
    let (heads, hidden, head_dim) = (4usize, 512usize, 128usize);
    let q_dim = heads * head_dim;
    let mut rng = Rng::new(0x7a13_b0c5_9abc_9e03);
    let gate_proj = rng.bf16s(heads * hidden);
    let suh = f16_vec(&mut rng, q_dim);
    for &rows in &[1usize, 16, 24, 32, 33, 48, 49, 64] {
        let frag = rows > 16;
        let h_in = rng.bf16s(rows * hidden);
        let attn_out = rng.bf16s(rows * q_dim);
        let mut scaled = attn_out.clone();
        attn_head_gate_host(&h_in, &gate_proj, &mut scaled, rows, heads, hidden, head_dim);
        let want = if frag { rot_in_frag_host(&scaled, &suh, rows, q_dim) } else { rot_in_host(&scaled, &suh, rows, q_dim) };
        let got = gate_mul_rot_in_host(&h_in, &gate_proj, &attn_out, &suh, rows, heads, hidden, head_dim, frag);
        let diff = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "rows {rows}: gate_mul_rot_in != attn_head_gate + rot_in ({diff} differing fp16)");
    }
}

#[test]
fn conv7_tree_rot_in_is_0_ulp_bit_identical() {
    let channels = 512usize;
    let mut rng = Rng::new(0x7a14_b0c5_def0_9e04);
    let cstate = rng.bf16s(CONV_STATE * channels);
    let weight = rng.bf16s(channels * CONV_K);
    let suh = f16_vec(&mut rng, channels);
    for &rows in &[1usize, 16, 24, 32, 33, 48, 49, 64] {
        let frag = rows > 16;
        let bcx = rng.bf16s(rows * 3 * channels);
        let parents = chain_parents(rows);
        let y = conv7_tree_host(&bcx, &weight, &cstate, &parents, rows, channels, 0, 1);
        let want = if frag { rot_in_frag_host(&y, &suh, rows, channels) } else { rot_in_host(&y, &suh, rows, channels) };
        let got = conv7_tree_rot_in_host(&bcx, &weight, &cstate, &parents, &suh, rows, channels, 0, 1, frag);
        let diff = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "rows {rows}: conv7_tree_rot_in != conv7_tree + rot_in ({diff} differing fp16)");
    }
}

#[test]
fn conv7_forward_rot_in_is_0_ulp_bit_identical_and_matches_tree() {
    let channels = 512usize;
    let mut rng = Rng::new(0x7a15_b0c5_2345_9e05);
    let state0 = rng.bf16s(CONV_STATE * channels);
    let weight = rng.bf16s(channels * CONV_K);
    let suh = f16_vec(&mut rng, channels);
    let slots = [0i32];
    let off = [0i32];
    for &rows in &[1usize, 16, 24, 32, 33, 48, 49, 64] {
        let frag = rows > 16;
        let bcx = rng.bf16s(rows * 3 * channels);
        let len = [rows as i32];
        let mut want_state = state0.clone();
        let y = conv7_forward_host(&bcx, &weight, &mut want_state, &slots, &off, &len, channels, None);
        let want = if frag { rot_in_frag_host(&y, &suh, rows, channels) } else { rot_in_host(&y, &suh, rows, channels) };
        let mut got_state = state0.clone();
        let got = conv7_forward_rot_in_host(&bcx, &weight, &mut got_state, &slots, &off, &len, None, &suh, rows, channels, frag);
        assert_eq!(got_state, want_state, "rows {rows}: conv7_forward_rot_in state differs");
        let diff = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "rows {rows}: conv7_forward_rot_in != conv7_forward + rot_in ({diff} differing fp16)");
        // the same chain window through the exact tree conv + rotate-in gives the same xh bits
        let parents = chain_parents(rows);
        let tree = conv7_tree_rot_in_host(&bcx, &weight, &state0, &parents, &suh, rows, channels, 0, 1, frag);
        assert_eq!(tree, got, "rows {rows}: chain conv rot_in != tree conv rot_in");
        // undo window: the old state rows and the u rows agree with conv7_forward's
        let undolen = (CONV_STATE + rows) * channels;
        let mut undo_want = vec![0u16; undolen];
        let mut st2 = state0.clone();
        let _ = conv7_forward_host(&bcx, &weight, &mut st2, &slots, &off, &len, channels, Some(&mut undo_want));
        let mut undo_got = vec![0u16; undolen];
        let mut st3 = state0.clone();
        let _ = conv7_forward_rot_in_host(
            &bcx,
            &weight,
            &mut st3,
            &slots,
            &off,
            &len,
            Some(&mut undo_got),
            &suh,
            rows,
            channels,
            frag,
        );
        assert_eq!(st3, st2, "rows {rows}: undo-path state differs");
        assert_eq!(undo_got, undo_want, "rows {rows}: undo window differs");
    }
}

// ------------------------------------------------------------------------------ prefill Wave 2 (0-ULP kernels)

/// 2D parallel prefill short conv `conv7_prefill_k` + `conv7_state_commit_k` (mirror `conv7_prefill_host`) is 0-ULP
/// bit-identical to the chain `conv7_forward_k` (`conv7_forward_host`) for BOTH `y` and the final `state` at
/// rows = 1, 3, 6, 7, 31, 32, 65, 256 and 1024 (strip sizes 32 rows, history taps crossing old state / bcx rows), and
/// only the requested slot is written (multi-slot state untouched).
#[test]
fn conv7_prefill_is_0_ulp_bit_identical_to_conv7_forward() {
    let channels = 64usize;
    let mut rng = Rng::new(0x9f2a_7c41_d3e8_1057);
    let weight = rng.bf16s(channels * CONV_K);
    let state0 = rng.bf16s(3 * CONV_STATE * channels);
    for &rows in &[1usize, 3, 6, 7, 31, 32, 65, 256, 1024] {
        let bcx = rng.bf16s(rows * 3 * channels);
        for &slot in &[0usize, 1] {
            let mut st_ref = state0.clone();
            let y_ref = conv7_forward_host(&bcx, &weight, &mut st_ref, &[slot as i32], &[0], &[rows as i32], channels, None);
            let mut st_got = state0.clone();
            let y_got = conv7_prefill_host(&bcx, &weight, &mut st_got, slot, rows, channels, 3);
            assert_eq!(y_got.len(), y_ref.len(), "rows {rows} slot {slot}: y length");
            let diff = y_got.iter().zip(y_ref.iter()).filter(|(a, b)| a != b).count();
            assert_eq!(diff, 0, "rows {rows} slot {slot}: conv7_prefill y != conv7_forward ({diff} differing bf16)");
            assert_eq!(st_got, st_ref, "rows {rows} slot {slot}: conv7_prefill final state != conv7_forward state");
        }
    }
    // slot out of range is a no-op that writes nothing
    let bcx = rng.bf16s(7 * 3 * channels);
    let mut st = state0.clone();
    let y = conv7_prefill_host(&bcx, &weight, &mut st, 3, 7, channels, 3);
    assert_eq!(y, vec![0u16; 7 * channels], "out-of-range slot leaves y zero");
    assert_eq!(st, state0, "out-of-range slot leaves state untouched");
}

/// Causal FlashAttention-2 prefill (`gqa_attn_prefill_mma_k` mirror `gqa_attn_prefill_mma_host`) on the paged full
/// cache: 1 chunk of 512 rows vs 2 x 256 vs 4 x 128 gives 0-ULP identical outputs, and selected rows/heads agree with
/// an independent float64 attention oracle within 2e-3.
#[test]
fn gqa_prefill_mma_full_matches_f64_and_is_chunk_invariant() {
    let (heads, kv_heads, hd) = (HEADS, KV_HEADS, HEAD_DIM);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let scale64 = 1.0f64 / (hd as f64).sqrt();
    let mut rng = Rng::new(0xb1a5_77e2_40cd_9f13);
    let total = 512usize;
    let q = rng.bf16s(total * heads * hd);
    let k_all = rng.bf16s(total * kv_heads * hd);
    let v_all = rng.bf16s(total * kv_heads * hd);
    let max_pages = total.div_ceil(PAGE_TOKENS);
    assert_eq!(max_pages, 2);
    let bt: Vec<i32> = (0..max_pages as i32).collect();
    let mut k_cache = vec![0u16; max_pages * PAGE_TOKENS * kv_heads * hd];
    let mut v_cache = vec![0u16; max_pages * PAGE_TOKENS * kv_heads * hd];
    k_cache[..total * kv_heads * hd].copy_from_slice(&k_all);
    v_cache[..total * kv_heads * hd].copy_from_slice(&v_all);
    let run = |q: &[u16], start: usize, n: usize| {
        gqa_attn_prefill_mma_host(
            q,
            &k_cache,
            &v_cache,
            None,
            None,
            Some(&bt),
            0,
            start as i32,
            n,
            heads,
            kv_heads,
            hd,
            0,
            max_pages,
            1,
            false,
            scale,
        )
    };
    let out_one = run(&q, 0, total);
    for &chunk in &[256usize, 128] {
        let mut got = Vec::with_capacity(out_one.len());
        let mut start = 0usize;
        while start < total {
            let n = chunk.min(total - start);
            got.extend_from_slice(&run(&q[start * heads * hd..(start + n) * heads * hd], start, n));
            start += n;
        }
        assert_eq!(got.len(), out_one.len(), "chunk {chunk}: output length");
        let diff = got.iter().zip(out_one.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "full prefill chunk {chunk} vs 1 x 512: {diff} differing bf16");
    }
    // independent float64 causal attention oracle
    let mut max_abs = 0f64;
    for &r in &[0usize, 15, 127, 255, 256, 511] {
        for &h in &[0usize, 15] {
            let g = h / (heads / kv_heads);
            let keys_k: Vec<Vec<u16>> =
                (0..=r).map(|j| k_cache[(j * kv_heads + g) * hd..(j * kv_heads + g + 1) * hd].to_vec()).collect();
            let keys_v: Vec<Vec<u16>> =
                (0..=r).map(|j| v_cache[(j * kv_heads + g) * hd..(j * kv_heads + g + 1) * hd].to_vec()).collect();
            let qrow = &q[(r * heads + h) * hd..(r * heads + h + 1) * hd];
            let want = attn_f64_ref(qrow, &keys_k, &keys_v, 0, scale64);
            let obase = (r * heads + h) * hd;
            for d in 0..hd {
                let got = bf16_to_f32(out_one[obase + d]) as f64;
                max_abs = max_abs.max((got - want[d]).abs());
            }
        }
    }
    assert!(max_abs < 2e-3, "full prefill max_abs vs f64 oracle {max_abs}");
}

/// SWA prefill with the ring-safe helper: `qk_rope_kv_write` mode 3 writes `q_out` / `k_out` / `v_out` without touching
/// the ring, `gqa_attn_prefill_mma_k` reads `[ring history (< start_pos) || chunk rows (>= start_pos)]` (window 256),
/// and `swa_ring_commit_tail` folds the last min(rows, 512) rows into the ring. One chunk of 600 rows vs 3 x 200 gives
/// 0-ULP identical outputs across chunkings, the final ring is bit-identical to sequential `qk_rope_kv_write` mode 1,
/// and selected rows agree with the float64 sliding-window oracle within 2e-3. Also checks a 300-row committed prefix
/// (non-zero start_pos with ring history).
#[test]
fn gqa_prefill_mma_swa_ring_plus_chunk_matches_f64_and_is_chunk_invariant() {
    let (heads, kv_heads, hd) = (HEADS, KV_HEADS, HEAD_DIM);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let scale64 = 1.0f64 / (hd as f64).sqrt();
    let mut rng = Rng::new(0x5aa7_1e3b_c904_d2f5);
    let q_gamma = rng.bf16s(hd);
    let k_gamma = rng.bf16s(hd);
    let body = 600usize;
    for &prefix in &[0usize, 300] {
        let n_all = prefix + body;
        let q_in = rng.bf16s(n_all * heads * hd);
        let k_in = rng.bf16s(n_all * kv_heads * hd);
        let v_in = rng.bf16s(n_all * kv_heads * hd);
        let pos_all: Vec<i32> = (0..n_all as i32).collect();
        let slots_all = vec![0i32; n_all];
        let ring_len = RING_TOKENS * kv_heads * hd;
        // sequential reference: mode 1 writes every converted K/V row at pos % 512 in order
        let mut ring_ref_k = vec![0u16; ring_len];
        let mut ring_ref_v = vec![0u16; ring_len];
        let (q_ref, k_ref, v_ref) = qk_rope_kv_write_host(
            &q_in,
            &k_in,
            &v_in,
            &q_gamma,
            &k_gamma,
            &pos_all,
            Some(&slots_all),
            None,
            Some(&mut ring_ref_k),
            Some(&mut ring_ref_v),
            n_all,
            heads,
            kv_heads,
            hd,
            0,
            1,
            SLIDING_ROTARY_PAIRS,
            SLIDING_THETA,
            RMS_EPS,
            1,
        );
        // committed prefix ring (positions 0 .. prefix) via only the prefix rows
        let mut ring_pre_k = vec![0u16; ring_len];
        let mut ring_pre_v = vec![0u16; ring_len];
        if prefix > 0 {
            let pos_pre: Vec<i32> = (0..prefix as i32).collect();
            let slots_pre = vec![0i32; prefix];
            let _ = qk_rope_kv_write_host(
                &q_in,
                &k_in,
                &v_in,
                &q_gamma,
                &k_gamma,
                &pos_pre,
                Some(&slots_pre),
                None,
                Some(&mut ring_pre_k),
                Some(&mut ring_pre_v),
                prefix,
                heads,
                kv_heads,
                hd,
                0,
                1,
                SLIDING_ROTARY_PAIRS,
                SLIDING_THETA,
                RMS_EPS,
                1,
            );
        }
        // one chunk of `body` rows starting at `prefix`: mode 3 rope, attention over ring || chunk, tail commit
        let q_body = &q_in[prefix * heads * hd..];
        let k_body_in = &k_in[prefix * kv_heads * hd..];
        let v_body_in = &v_in[prefix * kv_heads * hd..];
        let pos_body: Vec<i32> = (prefix as i32..n_all as i32).collect();
        let (q_rope, k_rope, v_rope) = qk_rope_kv_write_host(
            q_body,
            k_body_in,
            v_body_in,
            &q_gamma,
            &k_gamma,
            &pos_body,
            None,
            None,
            None,
            None,
            body,
            heads,
            kv_heads,
            hd,
            0,
            1,
            SLIDING_ROTARY_PAIRS,
            SLIDING_THETA,
            RMS_EPS,
            3,
        );
        // mode 3 produces exactly the mode-1 row vectors for the same positions
        assert_eq!(&q_rope[..], &q_ref[prefix * heads * hd..], "prefix {prefix}: mode 3 q_rope != mode 1");
        assert_eq!(&k_rope[..], &k_ref[prefix * kv_heads * hd..], "prefix {prefix}: mode 3 k_rope != mode 1");
        assert_eq!(&v_rope[..], &v_ref[prefix * kv_heads * hd..], "prefix {prefix}: mode 3 v != mode 1");
        let mut ring_one_k = ring_pre_k.clone();
        let mut ring_one_v = ring_pre_v.clone();
        let out_one = gqa_attn_prefill_mma_host(
            &q_rope,
            &ring_one_k,
            &ring_one_v,
            Some(&k_rope),
            Some(&v_rope),
            None,
            0,
            prefix as i32,
            body,
            heads,
            kv_heads,
            hd,
            SLIDING_WINDOW as i32,
            0,
            1,
            true,
            scale,
        );
        swa_ring_commit_tail_host(&k_rope, &v_rope, &mut ring_one_k, &mut ring_one_v, 0, prefix, body, kv_heads, hd, 1);
        // the ring after [prefix || body] tail commit is bit-identical to sequential mode-1 writes
        assert_eq!(ring_one_k, ring_ref_k, "prefix {prefix}: final ring K != sequential mode 1");
        assert_eq!(ring_one_v, ring_ref_v, "prefix {prefix}: final ring V != sequential mode 1");
        // 3 x 200 chunks
        let mut ring_k = ring_pre_k.clone();
        let mut ring_v = ring_pre_v.clone();
        let mut got = Vec::with_capacity(out_one.len());
        let mut off = 0usize;
        while off < body {
            let n = 200.min(body - off);
            let start_pos = prefix + off;
            let qi = &q_body[off * heads * hd..(off + n) * heads * hd];
            let ki = &k_body_in[off * kv_heads * hd..(off + n) * kv_heads * hd];
            let vi = &v_body_in[off * kv_heads * hd..(off + n) * kv_heads * hd];
            let pos_c: Vec<i32> = (start_pos as i32..(start_pos + n) as i32).collect();
            let (qc, kc, vc) = qk_rope_kv_write_host(
                qi,
                ki,
                vi,
                &q_gamma,
                &k_gamma,
                &pos_c,
                None,
                None,
                None,
                None,
                n,
                heads,
                kv_heads,
                hd,
                0,
                1,
                SLIDING_ROTARY_PAIRS,
                SLIDING_THETA,
                RMS_EPS,
                3,
            );
            let oc = gqa_attn_prefill_mma_host(
                &qc,
                &ring_k,
                &ring_v,
                Some(&kc),
                Some(&vc),
                None,
                0,
                start_pos as i32,
                n,
                heads,
                kv_heads,
                hd,
                SLIDING_WINDOW as i32,
                0,
                1,
                true,
                scale,
            );
            got.extend_from_slice(&oc);
            swa_ring_commit_tail_host(&kc, &vc, &mut ring_k, &mut ring_v, 0, start_pos, n, kv_heads, hd, 1);
            off += n;
        }
        assert_eq!(got.len(), out_one.len(), "prefix {prefix}: chunked length");
        let diff = got.iter().zip(out_one.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "prefix {prefix}: 3 x 200 SWA chunks != 1 x 600 ({diff} differing bf16)");
        assert_eq!(ring_k, ring_one_k, "prefix {prefix}: chunked final ring K != one-chunk ring");
        assert_eq!(ring_v, ring_one_v, "prefix {prefix}: chunked final ring V != one-chunk ring");
        // float64 sliding-window oracle on selected body rows (across chunk boundaries and the ring wrap)
        let mut max_abs = 0f64;
        for &r in &[0usize, 199, 200, 255, 256, 399, 599] {
            let p = prefix + r;
            let lo = p.saturating_sub(SLIDING_WINDOW - 1);
            for &h in &[0usize, 15] {
                let g = h / (heads / kv_heads);
                let keys_k: Vec<Vec<u16>> =
                    (lo..=p).map(|j| k_ref[(j * kv_heads + g) * hd..(j * kv_heads + g + 1) * hd].to_vec()).collect();
                let keys_v: Vec<Vec<u16>> =
                    (lo..=p).map(|j| v_ref[(j * kv_heads + g) * hd..(j * kv_heads + g + 1) * hd].to_vec()).collect();
                let qrow = &q_ref[(p * heads + h) * hd..(p * heads + h + 1) * hd];
                let want = attn_f64_ref(qrow, &keys_k, &keys_v, 0, scale64);
                let obase = (r * heads + h) * hd;
                for d in 0..hd {
                    let gotd = bf16_to_f32(out_one[obase + d]) as f64;
                    max_abs = max_abs.max((gotd - want[d]).abs());
                }
            }
        }
        assert!(max_abs < 2e-3, "prefix {prefix}: SWA prefill max_abs vs f64 oracle {max_abs}");
    }
}
