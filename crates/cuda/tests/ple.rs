//! PLE kernels (`gb_cuda::ple`) on synthetic data: the n-gram table row decode bit for bit against a CPU decoder, the
//! projection / gate / conv stage against a CPU reference, row invariance (a row's result does not depend on the window
//! or chunk it runs in), and the golden hashes `scripts/gpu_gate.sh` compares:
//!
//!     REXL3_GOLDEN_OUT=golden_ple.txt cargo test --release -p gb-cuda --test ple golden_ple_hashes -- --ignored
/// Elements of one n-gram table row: Flash-Next's 160.
const ROW: usize = gb_cuda::ple::ROW;
include!("ple/cases.rs");
