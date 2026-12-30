//! Whether the GPU in use can run this build's kernels.
//!
//! A build carries kernels for exactly one architecture (`REXL3_CUDA_ARCH`, `sm_121` by default: the GB10). On a GPU that
//! cannot run them the driver only says "CUDA error 209" at the first kernel, hours into a run that began with a download.
//! [`usable`] says it by name, and [`crate::core::dev::Gpu::new`], the one place that opens the device, asks it first.

use crate::gpu::GpuError;

/// How a device relates to the architecture the kernels were built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// The device's compute capability is the build's.
    Exact,
    /// The kernels run (same major version, higher minor), but no build of REXL3 was tested on such a GPU.
    Untested,
    /// The kernels cannot run on this device, or the build has none.
    Foreign,
}

/// `sm_86` -> (8, 6), `sm_121` -> (12, 1). Anything but `sm_` with two or three digits is `None`.
pub fn parse(arch: &str) -> Option<(i32, i32)> {
    let digits = arch.strip_prefix("sm_")?;
    if !(2..=3).contains(&digits.len()) || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: i32 = digits.parse().ok()?;
    Some((n / 10, n % 10))
}

/// The fit of a device of compute capability `device` for kernels built for `built`.
pub fn fit(built: &str, device: (i32, i32)) -> Fit {
    match parse(built) {
        Some(b) if b == device => Fit::Exact,
        Some((major, minor)) if device.0 == major && device.1 > minor => Fit::Untested,
        _ => Fit::Foreign,
    }
}

/// The line `rexl3-quant info` prints for a device.
pub fn describe(built: &str, device: (i32, i32)) -> String {
    let what = match fit(built, device) {
        Fit::Exact => "this build is for it".to_string(),
        Fit::Untested => format!("this build is for {built}, which runs here but was never tested here"),
        Fit::Foreign => format!("this build is for {built} and cannot run on it"),
    };
    format!("gpu compute capability {}.{}: {what}", device.0, device.1)
}

/// Refuses a device that cannot run the kernels, and a host without one.
pub fn check(built: &'static str, device: Option<(i32, i32)>) -> Result<(), GpuError> {
    match device {
        None => Err(GpuError::NoDevice),
        Some(d) if fit(built, d) == Fit::Foreign => Err(GpuError::OtherGpu { built, device: d }),
        Some(_) => Ok(()),
    }
}

/// [`check`] for this build and the current device. A build without CUDA says so instead.
pub fn usable() -> Result<(), GpuError> {
    if cfg!(gb_quant_no_cuda) {
        return Err(GpuError::NoCuda);
    }
    check(gb_cuda::rt::versions().arch, gb_cuda::rt::compute_capability())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_targets_parse_and_everything_else_does_not() {
        assert_eq!(parse("sm_86"), Some((8, 6)));
        assert_eq!(parse("sm_121"), Some((12, 1)));
        assert_eq!(parse("sm_100"), Some((10, 0)));
        for bad in ["", "none", "86", "sm_", "sm_8", "sm_1210", "sm_86a", "sm_121a", "compute_86", "SM_86", "sm_8x"] {
            assert_eq!(parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn a_gpu_fits_its_own_target_and_a_higher_minor_of_the_same_major_only_runs() {
        for (built, device, want) in [
            ("sm_121", (12, 1), Fit::Exact),
            ("sm_121", (12, 2), Fit::Untested),
            ("sm_121", (12, 0), Fit::Foreign),
            ("sm_121", (8, 6), Fit::Foreign),
            ("sm_86", (8, 6), Fit::Exact),
            ("sm_86", (8, 9), Fit::Untested),
            ("sm_86", (8, 0), Fit::Foreign),
            ("sm_86", (12, 1), Fit::Foreign),
            ("none", (12, 1), Fit::Foreign),
        ] {
            assert_eq!(fit(built, device), want, "{built} on {device:?}");
        }
    }

    #[test]
    fn the_refusal_and_the_info_line_name_the_build_and_the_gpu() {
        assert_eq!(check("sm_121", Some((12, 1))), Ok(()));
        assert_eq!(check("sm_121", Some((12, 2))), Ok(()));
        let e = check("sm_121", Some((8, 6))).unwrap_err().to_string();
        assert!(e.contains("sm_121") && e.contains("8.6"), "{e}");
        assert!(check("sm_121", None).unwrap_err().to_string().contains("no CUDA device"));
        assert_eq!(describe("sm_121", (12, 1)), "gpu compute capability 12.1: this build is for it");
        assert!(describe("sm_121", (8, 6)).ends_with("cannot run on it"));
        assert!(describe("sm_121", (12, 2)).ends_with("never tested here"));
    }
}
