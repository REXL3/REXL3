//! Bilinear position-embedding interpolation in float64, `align_corners = False`.
//!
//! A learned position table of `side x side` entries (Inkling-2-Mini: 32 x 32, `INKLING2_POSEMB_SIDE`) is resampled to the `rows x cols`
//! patch grid of an image. On each axis, patch `p` of `target` takes table entries `i` with the triangular kernel of the reference
//! (`vision_utils`' position weights): the centre is `(p + 0.5) * side / target`, the radius one entry. That is torch's bilinear
//! `align_corners = False` rule with source coordinate `(p + 0.5) * side / target - 0.5`, and the weights are normalised over the
//! entries the kernel reaches, so a border patch takes its nearest entry alone, as torch clamps the coordinate. The 2-D weight is the
//! product of the two axes' weights, and the sums run in f64 and round to f32 once per output.

/// The side of the Inkling-2-Mini position table (`posemb_grid_size`).
pub const INKLING2_POSEMB_SIDE: usize = 32;

/// The nonzero taps of table entry `index` for patch `index` of `target` on one axis, over a `size`-entry axis: `(entry, weight)` with
/// the weights in f64 and summing to 1.
pub fn axis_weights(index: usize, target: usize, size: usize) -> Vec<(usize, f64)> {
    assert!(index < target && target > 0 && size > 0, "patch {index} of {target} over {size} entries");
    // f64 throughout: an f32 quotient `size / target` is off by about 1e-7 of an entry, which is visible on the weights of a 52-patch grid
    let center = (index as f64 + 0.5) * size as f64 / target as f64;
    let mut out: Vec<(usize, f64)> = Vec::with_capacity(2);
    let mut total = 0f64;
    for i in 0..size {
        let w = (1.0 - (i as f64 + 0.5 - center).abs()).max(0.0);
        if w > 0.0 {
            out.push((i, w));
            total += w;
        }
    }
    for tap in &mut out {
        tap.1 /= total;
    }
    out
}

/// Resample `table` (`[side * side, dim]` row-major, entries ordered `(y, x)`) to a `rows x cols` grid: `[rows * cols, dim]` row-major.
///
/// Each output row is `sum over the y taps, then the x taps, of w_y * w_x * table[y, x]` in f64, rounded to f32 once. The loop order is
/// part of the contract (it is the reference's, and the tests pin it).
pub fn interpolate(table: &[f32], side: usize, dim: usize, rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(table.len(), side * side * dim, "position table is not [{side} x {side}, {dim}]");
    assert!(rows > 0 && cols > 0, "an empty patch grid");
    let mut out = Vec::with_capacity(rows * cols * dim);
    let mut acc = vec![0f64; dim];
    for y in 0..rows {
        let wy = axis_weights(y, rows, side);
        for x in 0..cols {
            let wx = axis_weights(x, cols, side);
            acc.iter_mut().for_each(|a| *a = 0.0);
            for &(i, wi) in &wy {
                for &(j, wj) in &wx {
                    let w = wi * wj;
                    let base = (i * side + j) * dim;
                    for (a, &src) in acc.iter_mut().zip(&table[base..base + dim]) {
                        *a += w * src as f64;
                    }
                }
            }
            out.extend(acc.iter().map(|&a| a as f32));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// torch's bilinear `align_corners = False` taps for destination index `p`, written from its definition: the source coordinate
    /// `(p + 0.5) * scale - 0.5` clamped to the axis, then the floor and the fraction.
    fn torch_taps(p: usize, target: usize, size: usize) -> Vec<(usize, f64)> {
        let scale = size as f64 / target as f64;
        let src = ((p as f64 + 0.5) * scale - 0.5).clamp(0.0, (size - 1) as f64);
        let i0 = src.floor() as usize;
        let lambda = src - i0 as f64;
        if i0 + 1 >= size || lambda == 0.0 {
            return vec![(i0.min(size - 1), 1.0)];
        }
        vec![(i0, 1.0 - lambda), (i0 + 1, lambda)]
    }

    fn dense(taps: &[(usize, f64)], size: usize) -> Vec<f64> {
        let mut v = vec![0f64; size];
        for &(i, w) in taps {
            v[i] += w;
        }
        v
    }

    #[test]
    fn at_the_table_size_each_patch_takes_its_own_entry_alone() {
        for p in 0..INKLING2_POSEMB_SIDE {
            assert_eq!(axis_weights(p, INKLING2_POSEMB_SIDE, INKLING2_POSEMB_SIDE), vec![(p, 1.0)], "patch {p}");
        }
    }

    #[test]
    fn every_axis_of_every_grid_sums_to_one() {
        for target in [1usize, 2, 3, 4, 7, 16, 31, 32, 33, 52, 64, 100, 128] {
            for p in 0..target {
                let total: f64 = axis_weights(p, target, INKLING2_POSEMB_SIDE).iter().map(|t| t.1).sum();
                assert!((total - 1.0).abs() < 1e-12, "target {target} patch {p}: {total}");
            }
        }
    }

    #[test]
    fn the_taps_are_torch_bilinear_align_corners_false_at_every_patch_of_the_grids_that_matter() {
        // down (52 -> 32 is up on the position table, 16 -> 32 and 64 -> 32 are down) and up, including the borders
        for target in [1usize, 5, 16, 24, 32, 40, 52, 64, 96] {
            let side = INKLING2_POSEMB_SIDE;
            let mut worst = 0f64;
            for p in 0..target {
                let got = dense(&axis_weights(p, target, side), side);
                let want = dense(&torch_taps(p, target, side), side);
                for (g, w) in got.iter().zip(&want) {
                    worst = worst.max((g - w).abs());
                }
            }
            assert!(worst < 1e-12, "target {target}: taps differ from torch's by {worst:e}");
        }
    }

    #[test]
    fn a_constant_table_is_reproduced_exactly_and_the_output_has_the_grid_shape() {
        let (side, dim) = (INKLING2_POSEMB_SIDE, 6);
        let table = vec![0.25f32; side * side * dim];
        for (rows, cols) in [(1, 1), (3, 7), (52, 52), (17, 40)] {
            let out = interpolate(&table, side, dim, rows, cols);
            assert_eq!(out.len(), rows * cols * dim);
            assert!(out.iter().all(|&v| v == 0.25), "{rows}x{cols}");
        }
    }

    #[test]
    fn the_identity_grid_returns_the_table_bit_for_bit() {
        let (side, dim) = (INKLING2_POSEMB_SIDE, 3);
        let table: Vec<f32> = (0..side * side * dim).map(|k| (k as f32 * 0.37).sin()).collect();
        assert_eq!(interpolate(&table, side, dim, side, side), table);
    }

    #[test]
    fn a_linear_ramp_in_y_is_kept_in_the_interior_of_an_upsampled_grid() {
        // table value at (y, x) = y: bilinear reproduces a linear function away from the border (no clamping there)
        let (side, dim) = (INKLING2_POSEMB_SIDE, 1);
        let table: Vec<f32> = (0..side * side).map(|k| (k / side) as f32).collect();
        let (rows, cols) = (64usize, 64usize);
        let out = interpolate(&table, side, dim, rows, cols);
        for y in 2..rows - 2 {
            let src = (y as f64 + 0.5) * side as f64 / rows as f64 - 0.5;
            let got = out[y * cols + 5] as f64;
            assert!((got - src).abs() < 1e-5, "row {y}: {got} vs {src}");
        }
    }

    #[test]
    fn interpolate_is_the_double_loop_in_the_documented_order() {
        let (side, dim) = (8usize, 2usize);
        let table: Vec<f32> = (0..side * side * dim).map(|k| ((k * 7919) % 1013) as f32 / 1013.0 - 0.5).collect();
        let (rows, cols) = (5usize, 11usize);
        let got = interpolate(&table, side, dim, rows, cols);
        for y in 0..rows {
            for x in 0..cols {
                let mut acc = vec![0f64; dim];
                for (i, wi) in axis_weights(y, rows, side) {
                    for (j, wj) in axis_weights(x, cols, side) {
                        for d in 0..dim {
                            acc[d] += wi * wj * table[(i * side + j) * dim + d] as f64;
                        }
                    }
                }
                for d in 0..dim {
                    assert_eq!(got[(y * cols + x) * dim + d], acc[d] as f32, "({y},{x},{d})");
                }
            }
        }
    }
}
