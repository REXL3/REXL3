//! QSA kernels (`gb_cuda::qsa`) on synthetic data: a CPU reference for pooling, scores, selection and attention; row
//! invariance (a row's results do not depend on the batch it runs in, or on how a sequence was chunked); and the golden
//! hashes `scripts/gpu_gate.sh` compares:
//!
//!     REXL3_GOLDEN_OUT=golden_qsa.txt cargo test --release -p gb-cuda --test qsa golden_qsa_hashes -- --ignored
//!     REXL3_REQUIRE_GPU=1 cargo test --release -p gb-cuda --test qsa qsa_attend_parts_one_matches_window_parts -- --ignored --nocapture --test-threads=1
//!
//! GPU setup is optional in ordinary workspace runs (`not run` when CUDA/device/stream setup is unavailable); with `REXL3_REQUIRE_GPU=1`, any
//! unavailable device, context initialization failure or stream initialization failure fails the ignored GPU test instead of passing vacuously.
/// Flash-Next's full-attention shape: 24 query heads over 2 KV heads.
const SHAPE: gb_cuda::attention::AttnShape = gb_cuda::attention::AttnShape::Q24Kv2;
include!("qsa/cases.rs");
