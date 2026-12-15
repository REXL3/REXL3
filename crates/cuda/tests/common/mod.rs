//! Helpers shared by the kernel integration tests: a tiny .npy reader for the reference dumps in `testdata/ref`
//! (written by tools/dump_reference.py), error metrics, and a seeded generator.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

/// The repository root: `REXL3_REPO_ROOT` when set (a prebuilt test binary run from an installed bin directory that carries the
/// tree's `testdata/`, e.g. on a node without this checkout), else the checkout this binary was built from.
pub fn repo_root() -> PathBuf {
    std::env::var_os("REXL3_REPO_ROOT").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

/// Where the ExLlamaV3 reference dumps live: `REXL3_REF_DIR`, else this checkout's `testdata/ref` (an agent worktree,
/// which does not carry the git-ignored dumps, sets `REXL3_REF_DIR` to the main checkout's).
pub fn ref_dir() -> PathBuf {
    if let Ok(d) = std::env::var("REXL3_REF_DIR") {
        return PathBuf::from(d);
    }
    repo_root().join("testdata/ref")
}

/// True when the reference dumps exist (they are git-ignored; regenerate with tools/dump_reference.py).
pub fn have_refs() -> bool {
    ref_dir().join("manifest.json").exists()
}

pub struct Npy {
    pub shape: Vec<usize>,
    pub dtype: String,
    pub data: Vec<u8>,
}

impl Npy {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    /// Any float dtype as f32 (f2, f4, f8; bf16 is not a numpy dtype and never appears in the dumps).
    pub fn to_f32(&self) -> Vec<f32> {
        match self.dtype.as_str() {
            "<f4" => self.data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            "<f8" => self.data.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            "<f2" => {
                self.data.chunks_exact(2).map(|c| gb_exl3::f16::f16_to_f64(u16::from_le_bytes([c[0], c[1]])) as f32).collect()
            }
            d => panic!("to_f32 on dtype {d}"),
        }
    }
    pub fn to_i64(&self) -> Vec<i64> {
        match self.dtype.as_str() {
            "<i8" => self.data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
            "<i4" => self.data.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64).collect(),
            d => panic!("to_i64 on dtype {d}"),
        }
    }
}

pub fn read_npy(path: &Path) -> Npy {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&b[..6], b"\x93NUMPY", "{} is not a .npy file", path.display());
    let (hlen, off) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        _ => (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12),
    };
    let header = std::str::from_utf8(&b[off..off + hlen]).unwrap();
    let field = |key: &str| -> &str {
        let i = header.find(key).unwrap_or_else(|| panic!("no {key} in {header}")) + key.len();
        &header[i..]
    };
    let descr = field("'descr':").trim_start().trim_start_matches('\'');
    let dtype = descr[..descr.find('\'').unwrap()].to_string();
    assert!(field("'fortran_order':").trim_start().starts_with("False"), "fortran-order arrays are not supported");
    let sh = field("'shape':").trim_start();
    let sh = &sh[1..sh.find(')').unwrap()];
    let shape: Vec<usize> = sh.split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().unwrap()).collect();
    Npy { shape, dtype, data: b[off + hlen..].to_vec() }
}

pub fn ref_npy(rel: &str) -> Npy {
    read_npy(&ref_dir().join(rel))
}

/// (cosine similarity, relative RMS error) of `got` against `want`.
pub fn cos_rel_rms(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut dot, mut gg, mut ww, mut ee) = (0f64, 0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (g as f64, w as f64);
        dot += g * w;
        gg += g * g;
        ww += w * w;
        ee += (g - w) * (g - w);
    }
    (dot / (gg.sqrt() * ww.sqrt()).max(1e-30), (ee / ww.max(1e-30)).sqrt())
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    /// Uniform in [lo, hi).
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next_u64() >> 40) as f32 / 16777216.0)
    }
    pub fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform(lo, hi)).collect()
    }
}

pub mod exl3_synth;
pub mod golden {
    //! Committed goldens and bit pins per GPU architecture, selected by the arch this crate was built for.
    //!
    //! Serving is byte-exact within one architecture, not across architectures: a kernel may take another path on another arch (other
    //! tensor-core shapes, another split), so its bits are pinned per arch, never with a tolerance. The built arch is the one
    //! `crates/cuda/build.rs` compiled the kernels for (`REXL3_CUDA_ARCH`, default `sm_121`), exported to every target of this crate.
    //!
    //! - **Files.** The reference arch (`sm_121`, the GB10) keeps its goldens at their historical place, `testdata/gpu/<name>`, unchanged,
    //!   because `scripts/gpu_gate.sh` and the docs read them there. Every other arch has its own copy at `testdata/gpu/<arch>/<name>`.
    //! - **Inline pins.** A table of `(arch, value)` rows; the `sm_121` row is the value the test pinned before.
    //! - **Missing.** A built arch with no committed golden fails with `no committed golden for <arch>: <what>`. It never passes or skips.
    //! - **Regenerating** (only on the arch being pinned, only on purpose): `REXL3_GOLDEN_WRITE=1` makes [`check_file`] write the built
    //!   arch's file instead of comparing, and [`check_pin`] print a `GOLDEN <what> <arch> <value>` line instead of asserting. Both say
    //!   so on stderr. Review the written files and printed rows like any other golden change: in their own commit.

    use std::fmt::Debug;
    use std::path::{Path, PathBuf};

    /// The arch whose goldens live at the historical, arch-less paths.
    pub const REFERENCE_ARCH: &str = "sm_121";

    /// The environment variable that turns comparisons into writes (files) and prints (pins).
    pub const WRITE_ENV: &str = "REXL3_GOLDEN_WRITE";

    /// The arch the kernels of this build were compiled for (`none` in a stub build).
    pub fn built_arch() -> &'static str {
        env!("REXL3_CUDA_ARCH")
    }

    /// True when this run regenerates goldens instead of checking them.
    pub fn writing() -> bool {
        std::env::var_os(WRITE_ENV).is_some_and(|v| !v.is_empty() && v != "0")
    }

    /// Where the committed golden `name` of `arch` lives under the repository root `root`.
    pub fn file_for(root: &Path, arch: &str, name: &str) -> PathBuf {
        if arch == REFERENCE_ARCH {
            root.join("testdata/gpu").join(name)
        } else {
            root.join("testdata/gpu").join(arch).join(name)
        }
    }

    /// The text of the committed golden `name` for `arch`, or the named error when that arch has none.
    pub fn read_for(root: &Path, arch: &str, name: &str) -> Result<(PathBuf, String), String> {
        let path = file_for(root, arch, name);
        match std::fs::read_to_string(&path) {
            Ok(text) => Ok((path, text)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                Err(format!("no committed golden for {arch}: {} (regenerate it on {arch} with {WRITE_ENV}=1)", path.display()))
            }
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    /// The committed golden `name` of the built arch; panics with the named error when there is none.
    pub fn read(name: &str) -> (PathBuf, String) {
        read_for(&super::repo_root(), built_arch(), name).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Checks a freshly computed golden text against the built arch's committed file `name` and returns the committed text and its path
    /// for the caller's own comparison; with [`WRITE_ENV`] set it writes `got` there instead and returns it.
    pub fn check_file(name: &str, got: &str) -> (PathBuf, String) {
        let root = super::repo_root();
        if writing() {
            let path = file_for(&root, built_arch(), name);
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            }
            std::fs::write(&path, got).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            eprintln!("{WRITE_ENV}: wrote the {} golden {}", built_arch(), path.display());
            return (path, got.to_string());
        }
        read(name)
    }

    /// The pinned value of `arch` in `table`, or the named error.
    pub fn pin_for<T: Copy>(table: &[(&str, T)], arch: &str, what: &str) -> Result<T, String> {
        table
            .iter()
            .find(|(a, _)| *a == arch)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("no committed golden for {arch}: {what} (print it on {arch} with {WRITE_ENV}=1)"))
    }

    /// Asserts `got` equals the built arch's row of `table`; with [`WRITE_ENV`] set it prints the row instead.
    pub fn check_pin<T: Copy + PartialEq + Debug>(table: &[(&str, T)], what: &str, got: T) {
        if writing() {
            eprintln!("GOLDEN {what} {} {got:x?}", built_arch());
            return;
        }
        let want = pin_for(table, built_arch(), what).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(got, want, "{what} ({}): the bits moved: got {got:x?}", built_arch());
    }
}
