//! The EXL3 pinned prefill GEMM's cublasLt algorithm follows the device's compute capability:
//! sm_87 (Jetson AGX Orin) pins algo 21 directly, without probing for algo 67 first; the other pre-Hopper devices
//! (major < 9) keep the default dispatch, algo 21 only when cublasLt lacks algo 67; sm_90 and newer (including GB10,
//! sm_121) pin algo 67.

#![cfg(not(gb_no_cuda))]

use gb_cuda::exl3_linear::{prefill_algo67_available, prefill_pin_name};
use gb_cuda::rt::compute_capability;

#[test]
fn the_prefill_pin_follows_the_compute_capability() {
    let (major, minor) = compute_capability().expect("current device compute capability");
    let algo_21 = if (major, minor) == (8, 7) {
        true
    } else if major < 9 {
        !prefill_algo67_available()
    } else {
        false
    };
    let name = prefill_pin_name();
    if algo_21 {
        assert!(name.contains("algo 21"), "compute capability {major}.{minor} must pin algo 21, got `{name}`");
        assert!(!name.contains("algo 67"), "compute capability {major}.{minor} must not pin algo 67, got `{name}`");
    } else {
        assert!(name.contains("algo 67"), "compute capability {major}.{minor} must pin algo 67, got `{name}`");
        assert!(!name.contains("algo 21"), "compute capability {major}.{minor} must not pin algo 21, got `{name}`");
    }
}
