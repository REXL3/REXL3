//! Row bootstrap intervals, seeded and reproducible.
//!
//! The generator is SplitMix64 (seed 0 by default); each resample draws `rows` row indices with replacement and takes the
//! position-weighted mean. Intervals are the 2.5 and 97.5 percentiles of 10,000 resamples (linear interpolation between
//! order statistics, numpy's default). The point estimates are exact; the intervals agree with numpy's bootstrap in
//! distribution only, since the generators differ. Every figure that carries an interval names this method.

/// The method text the receipts carry for an interval from [`interval`].
pub const METHOD: &str = "95% row bootstrap, 10,000 resamples, SplitMix64 seed 0, position-weighted";

pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> SplitMix64 {
        SplitMix64(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform in `0..n`
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }
}

/// Weighted mean.
pub fn pooled(v: &[f64], w: &[f64]) -> f64 {
    let s: f64 = w.iter().sum();
    if s == 0.0 {
        return f64::NAN;
    }
    v.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() / s
}

pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q / 100.0 * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// The interval of a statistic of resampled rows: `stat(indices)` for each of `n` resamples.
pub fn resample(rows: usize, n: usize, seed: u64, mut stat: impl FnMut(&[usize]) -> f64) -> [f64; 2] {
    if rows == 0 {
        return [f64::NAN, f64::NAN];
    }
    let mut rng = SplitMix64::new(seed);
    let mut idx = vec![0usize; rows];
    let mut b: Vec<f64> = (0..n)
        .map(|_| {
            for i in idx.iter_mut() {
                *i = rng.below(rows);
            }
            stat(&idx)
        })
        .filter(|v| v.is_finite())
        .collect();
    b.sort_by(f64::total_cmp);
    [percentile(&b, 2.5), percentile(&b, 97.5)]
}

/// The 95% interval of the position-weighted mean of per-row values.
pub fn interval(values: &[f64], weights: &[f64]) -> [f64; 2] {
    resample(values.len(), 10_000, 0, |ix| {
        let (mut s, mut w) = (0.0, 0.0);
        for &i in ix {
            s += values[i] * weights[i];
            w += weights[i];
        }
        s / w
    })
}

/// The 95% interval of a ratio of two position-weighted means over the same rows, resampled jointly (both sums from the
/// same drawn rows), so the interval carries the floor's own uncertainty.
pub fn ratio_interval(num: &[f64], den: &[f64], weights: &[f64]) -> [f64; 2] {
    resample(num.len(), 10_000, 0, |ix| {
        let (mut a, mut b) = (0.0, 0.0);
        for &i in ix {
            a += num[i] * weights[i];
            b += den[i] * weights[i];
        }
        a / b
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intervals_are_reproducible_and_contain_the_estimate() {
        let v = [1.0, 2.0, 3.0, 4.0, 10.0];
        let w = [1.0, 1.0, 2.0, 1.0, 1.0];
        let a = interval(&v, &w);
        assert_eq!(a, interval(&v, &w));
        let m = pooled(&v, &w);
        assert!(a[0] <= m && m <= a[1], "{a:?} {m}");
        let r = ratio_interval(&v, &[2.0; 5], &w);
        assert!((r[0] - a[0] / 2.0).abs() < 1e-12 && (r[1] - a[1] / 2.0).abs() < 1e-12);
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 50.0), 2.5);
    }
}
