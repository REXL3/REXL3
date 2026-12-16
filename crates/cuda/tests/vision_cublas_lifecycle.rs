//! The vision towers' CUDA sources, checked as text (no device needed). Three things must not drift silently: every
//! per-thread cuBLAS handle of `csrc/exl3_linear.cu` is owned by a destructor (the raw handles leaked before); the
//! bodies `glm_vision.cu` and `dsv4_vision.cu` share come from `csrc/vision_common.cuh`; and the same-named kernels
//! that do not share a body are marked as such in both files. The numerics are pinned by the GPU tests
//! (`tests/glm_vision.rs`, `tests/dsv4_vision.rs`); this file pins the structure those tests cannot see without a device.

const EXL3: &str = include_str!("../csrc/exl3_linear.cu");
const GLM: &str = include_str!("../csrc/glm_vision.cu");
const DSV4: &str = include_str!("../csrc/dsv4_vision.cu");
const COMMON: &str = include_str!("../csrc/vision_common.cuh");

/// The text of `struct <name> { ... };` in `src`.
fn struct_body<'a>(src: &'a str, name: &str) -> &'a str {
    let start = src.find(&format!("struct {name} {{")).unwrap_or_else(|| panic!("no `struct {name}` in exl3_linear.cu"));
    let rest = &src[start..];
    let end = rest.find("\n};").unwrap_or_else(|| panic!("`struct {name}` is not closed"));
    &rest[..end + 3]
}

#[test]
fn every_thread_local_cublas_handle_is_owned_by_a_destructor_that_destroys_it() {
    for raw in ["static thread_local cublasHandle_t", "static thread_local cublasLtHandle_t"] {
        assert!(!EXL3.contains(raw), "a raw thread-local handle with no destructor is back: `{raw}`");
    }
    assert!(EXL3.contains("static thread_local ThreadCublasHandle t;"), "cublas_handle() must own its handle");
    assert!(EXL3.contains("static thread_local ThreadCublasLtHandle t;"), "lt_handle() must own its handle");
    assert!(EXL3.contains("bool cuda_runtime_alive()"), "the destructors' runtime-liveness check is missing");
    for (strukt, destroy) in [("ThreadCublasHandle", "cublasDestroy(h)"), ("ThreadCublasLtHandle", "cublasLtDestroy(h)")] {
        let body = struct_body(EXL3, strukt);
        assert!(body.contains(&format!("~{strukt}()")), "{strukt} has no destructor");
        assert!(body.contains(destroy), "{strukt}'s destructor does not call {destroy}");
        assert!(body.contains("cuda_runtime_alive()"), "{strukt}'s destructor must check the runtime is still up");
    }
}

#[test]
fn the_identical_bias_adds_are_one_body_in_the_common_header_and_both_towers_call_it() {
    for (name, src) in [("glm_vision.cu", GLM), ("dsv4_vision.cu", DSV4)] {
        assert!(src.contains("#include \"vision_common.cuh\""), "{name} must include the shared header");
        assert!(
            src.contains("gb_vision_common::bias_add_f16(x, bias, n, total);"),
            "{name}: bias_add_f16_k must call the shared body"
        );
        assert!(
            src.contains("gb_vision_common::bias_add_f32(x, bias, n, total);"),
            "{name}: bias_add_f32_k must call the shared body"
        );
        assert!(src.contains("using gb_vision_common::h2f;"), "{name} must take h2f from the shared header");
        assert!(!src.contains("x[i] += h2f(bias[i % (size_t)n])"), "{name} keeps its own copy of the bias_add_f32 body");
        assert!(!src.contains("x[i] += h2f(bias[i % n])"), "{name} keeps its own copy of the bias_add_f32 body");
        assert!(!src.contains("x[i] = hadd(x[i], bias[i % n])"), "{name} keeps its own copy of the bias_add_f16 body");
        assert!(
            !src.contains("x[i] = f2h(h2f(x[i]) + h2f(bias[i % (size_t)n]))"),
            "{name} keeps its own copy of the bias_add_f16 body"
        );
    }
    assert!(COMMON.contains("__device__ __forceinline__ void bias_add_f16("), "the shared fp16 bias add is missing");
    assert!(COMMON.contains("__device__ __forceinline__ void bias_add_f32("), "the shared fp32 bias add is missing");
    // device functions only: a __global__ name in a new file is a new kernel for the onboarding rules (CONTRIBUTING §13)
    let code: String = COMMON.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
    assert!(!code.contains("__global__"), "vision_common.cuh must not define a kernel");
}

#[test]
fn the_kernels_that_differ_are_marked_in_both_files_and_are_not_in_the_header() {
    for (name, src) in [("glm_vision.cu", GLM), ("dsv4_vision.cu", DSV4)] {
        assert!(
            src.matches("NOT shared with").count() >= 2,
            "{name}: bf16_to_f16_k and splice_k must each carry the NOT-shared note"
        );
    }
    assert!(!COMMON.contains("void bf16_to_f16"), "bf16_to_f16 differs between the towers: no shared body");
    assert!(!COMMON.contains("void splice"), "splice differs between the towers: no shared body");
    // the two bf16_to_f16 overflow rules are both observable, so each file's rule is pinned as written
    assert!(GLM.contains("if (!isfinite(back)) atomicAdd(bad, 1);"), "glm's bf16_to_f16 counting rule changed");
    assert!(DSV4.contains("p[i] = __half_as_ushort(f2h(0.0f));"), "dsv4's bf16_to_f16 zeroing rule changed");
}

#[test]
fn the_kernel_entry_points_keep_their_names() {
    for kernel in ["bias_add_f16_k", "bias_add_f32_k", "bf16_to_f16_k", "splice_k"] {
        for (name, src) in [("glm_vision.cu", GLM), ("dsv4_vision.cu", DSV4)] {
            assert!(src.contains(&format!("__global__ void {kernel}(")), "{name} lost its {kernel} entry point");
        }
    }
}
