//! The refused-begin classification of the window graph capture in the three families that capture a window and fall back
//! to eager when the runtime refuses: MiniCPM-V-4.7, Bailing-MoE-V3 and Qwen Flash-Next (`capture_and_launch` in each `model.rs`).
//! Each family's begin arm calls its own `begin_refusal_is_fatal`; these tests pin all three to the same rule. Pure: no device is
//! touched, so this runs on a CPU-only build.

use gb_cuda::graph::{is_sticky, CaptureError};
use gb_cuda::CudaError;
use gb_model::families::{bailing_moe_v3, minicpmv4_7, qwen_flash_next};

/// The three families' refused-begin classifiers, by name.
fn families() -> [(&'static str, fn(&CudaError) -> bool); 3] {
    [
        ("minicpmv4_7", minicpmv4_7::model::begin_refusal_is_fatal),
        ("bailing_moe_v3", bailing_moe_v3::model::begin_refusal_is_fatal),
        ("qwen_flash_next", qwen_flash_next::model::begin_refusal_is_fatal),
    ]
}

/// The capture's own refusals (invalid value, invalid configuration, the stream-capture family 900-910) and the 801 code.
/// These spoil the capture, not the device: the work runs eagerly.
const CAPTURE_REFUSALS: [i32; 14] = [1, 9, 801, 900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910];

/// The retryable codes: this allocation or launch shape did not fit; the process goes on.
const RETRYABLE: [i32; 3] = [2, 600, 701];

/// Sticky device faults (the codes `CudaError::is_fatal` names as sticky): the device or the engine's state is gone, so a refused
/// begin must stop the process.
const STICKY: [i32; 13] = [226, 700, 702, 710, 714, 715, 716, 717, 718, 719, 721, 810, 911];

#[test]
fn a_refused_begin_runs_eagerly_unless_the_device_is_faulted() {
    for (family, begin_refusal_is_fatal) in families() {
        for code in CAPTURE_REFUSALS.into_iter().chain(RETRYABLE) {
            assert!(!begin_refusal_is_fatal(&CudaError(code)), "{family}: {code} is recoverable, the process goes on");
        }
        for code in STICKY {
            assert!(begin_refusal_is_fatal(&CudaError(code)), "{family}: {code} is a sticky device fault");
        }
    }
}

#[test]
fn a_900_series_refusal_was_fatal_under_is_fatal() {
    // the defect this pins: `CudaError::is_fatal` fails closed on every code outside its retryable list, so the begin arm
    // used to stop the process on a capture refusal. The three families now classify those codes as recoverable.
    for code in [801].into_iter().chain(900..=910) {
        assert!(CudaError(code).is_fatal(), "{code} was fatal under is_fatal");
        for (family, begin_refusal_is_fatal) in families() {
            assert!(!begin_refusal_is_fatal(&CudaError(code)), "{family}: {code} must not be fatal on begin");
        }
    }
}

#[test]
fn every_family_and_the_finish_path_classify_every_code_alike() {
    // a refused begin and a refused finish of one capture must agree, and no family may drift from `is_sticky`
    for code in 0..=1000 {
        let expected = is_sticky(code);
        let finish_fatal = CaptureError::<()>::Refused(CudaError(code)).fatal().is_some();
        assert_eq!(finish_fatal, expected, "finish path, code {code}");
        for (family, begin_refusal_is_fatal) in families() {
            assert_eq!(begin_refusal_is_fatal(&CudaError(code)), expected, "{family}: begin, code {code}");
        }
    }
}
