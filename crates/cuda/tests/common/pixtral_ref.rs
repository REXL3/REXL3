//! Reader of the NemoChonk vision tower's fp32 reference: a folder of safetensors files (`tower_ref_nano.safetensors`, `tower_ref_flash.safetensors`)
//! that `REXL3_NCK_VISION_REF` names. Tensors are `<model>.<image>.{patches, ln_pre, layer.NN, rows, ..}` and `<image>.pixels`; patches are in reading
//! order and are put in the engine's block order here.
#![allow(dead_code)]

use gb_cuda::pixtral_vision::patch_position;
use std::path::PathBuf;

/// Environment variable that names the reference folder.
pub const ENV: &str = "REXL3_NCK_VISION_REF";

pub struct Reference {
    ck: gb_exl3::checkpoint::Checkpoint,
}

/// The reference, or `None` with the line the test logs are searched for.
pub fn open() -> Option<Reference> {
    let Some(dir) = std::env::var_os(ENV).map(PathBuf::from) else {
        eprintln!("{ENV} is not set: not run");
        return None;
    };
    let ck = gb_exl3::checkpoint::scan(&dir, false).unwrap_or_else(|e| panic!("{ENV}={}: {e}", dir.display()));
    assert!(ck.issues.is_empty(), "{ENV}: {:?}", ck.issues);
    Some(Reference { ck })
}

impl Reference {
    pub fn has(&self, name: &str) -> bool {
        self.ck.plain.get(name).is_some()
    }

    /// Shape and fp32 values of one tensor, as stored.
    pub fn f32(&self, name: &str) -> (Vec<usize>, Vec<f32>) {
        let e = self.ck.plain.get(name).unwrap_or_else(|| panic!("the reference has no {name}"));
        assert_eq!(e.dtype, "F32", "{name}");
        let bytes = self.ck.read_tensor(e).unwrap_or_else(|x| panic!("{name}: {x}"));
        let v = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        (e.shape.iter().map(|&d| d as usize).collect(), v)
    }

    /// A tensor with one row a patch, in block order: `[rows * cols, width]` for a grid of `rows` x `cols` patches.
    pub fn patches(&self, name: &str, grid: (usize, usize)) -> Vec<f32> {
        let (shape, v) = self.f32(name);
        assert_eq!(shape[0], grid.0 * grid.1, "{name}: {shape:?} is not one row a patch of {grid:?}");
        block_order(&v, grid)
    }
}

/// Rows in reading order put in block order.
pub fn block_order<T: Copy>(v: &[T], (rows, cols): (usize, usize)) -> Vec<T> {
    let width = v.len() / (rows * cols);
    let mut out = Vec::with_capacity(v.len());
    for p in 0..rows * cols {
        let (r, c) = patch_position(p, cols);
        let at = (r * cols + c) * width;
        out.extend_from_slice(&v[at..at + width]);
    }
    out
}

/// Root mean square of the difference over the root mean square of the reference, and the median and the largest over the rows of
/// `|difference| / |row|`: the measures of the recorded floors.
pub fn measure(got: &[f32], want: &[f32], width: usize) -> (f64, f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut dd, mut ww) = (0f64, 0f64);
    let mut rows: Vec<f64> = got
        .chunks_exact(width)
        .zip(want.chunks_exact(width))
        .map(|(g, w)| {
            let d: f64 = g.iter().zip(w).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum();
            let n: f64 = w.iter().map(|&b| (b as f64).powi(2)).sum();
            dd += d;
            ww += n;
            (d / n.max(1e-300)).sqrt()
        })
        .collect();
    assert!(rows.iter().all(|r| r.is_finite()), "a row is not finite");
    rows.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = rows.len();
    let median = if n % 2 == 1 { rows[n / 2] } else { (rows[n / 2 - 1] + rows[n / 2]) / 2.0 };
    ((dd / ww.max(1e-300)).sqrt(), median, rows[n - 1])
}
