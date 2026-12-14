//! The helpers of the crate's build script (`build.rs`), which `cargo test` does not otherwise compile.

#[allow(dead_code)]
#[path = "../build.rs"]
mod build_script;

/// REXL3/REXL3#156: the script reads each setting as `REXL3_<name>` or the old `GB_<name>`, so both spellings must rerun
/// it. `GB_CUDA_ARCH` was missing: changing it left the quantizer's kernels compiled for the old architecture.
#[test]
fn every_variable_the_script_reads_reruns_it() {
    let vars = build_script::rerun_env();
    for v in ["REXL3_CUDA_ARCH", "GB_CUDA_ARCH", "REXL3_NO_CUDA", "GB_NO_CUDA", "CUDA_HOME", "CUDA_PATH"] {
        assert!(vars.iter().any(|x| x == v), "{v} is read by the build script and must rerun it");
    }
    assert_eq!(vars.len(), 6, "{vars:?}");
}

#[test]
fn each_setting_is_registered_in_both_spellings() {
    let vars = build_script::rerun_env();
    for s in build_script::SETTINGS {
        for prefix in ["REXL3_", "GB_"] {
            assert!(vars.contains(&format!("{prefix}{s}")), "{prefix}{s}");
        }
    }
}
