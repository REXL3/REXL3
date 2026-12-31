//! Compiles `csrc/*.cu` (the quantizer's own kernels) with nvcc into a static library and links it with cudart,
//! cuBLAS and cuSOLVER. cuSOLVER is linked here only: the serving binary does not depend on this crate.
//!
//! The CUDA rules follow gb-cuda's build script: `REXL3_NO_CUDA` (or no nvcc) gives a stub build with
//! `cfg(gb_quant_no_cuda)`, `REXL3_CUDA_ARCH` overrides the target (default `sm_121`), every file gets gb-cuda's base
//! nvcc flags, and a file can add its own on its first line: `// gb-nvcc: --fmad=false` (the core's kernels).
//! `exl3_trellis.cu` keeps the flags it had in gb-cuda, so it compiles to the same SASS.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

/// gb-cuda's way of handing a source to nvcc, so that these kernels too compile to the same bytes in every checkout.
#[allow(dead_code)]
#[path = "../cuda/kernel_build.rs"]
mod kernel_build;

/// The server's build script, for its commit stamp only: both programs of one build name the same commit.
#[allow(dead_code)]
#[path = "../server/build.rs"]
mod server_build;

/// gb-cuda's base flags (crates/cuda/build.rs); per-file additions come from the file's first line.
const NVCC_FLAGS: &[&str] = &["-c", "-O3", "--std=c++17", "-Xcompiler", "-fPIC", "-lineinfo", "-I", "csrc"];

/// The flags a source asks for on its first line (`// gb-nvcc: ...`).
fn extra_flags(src: &Path) -> Vec<String> {
    let text = fs::read_to_string(src).unwrap_or_default();
    match text.lines().next().and_then(|l| l.strip_prefix("// gb-nvcc:")) {
        Some(f) => f.split_whitespace().map(str::to_string).collect(),
        None => vec![],
    }
}

fn setting(name: &str) -> Option<String> {
    env::var(format!("REXL3_{name}")).ok().or_else(|| env::var(format!("GB_{name}")).ok())
}

/// The settings read through [`setting`]: each has a `REXL3_` and an old `GB_` spelling.
pub const SETTINGS: &[&str] = &["NO_CUDA", "CUDA_ARCH"];

/// The toolkit locations [`find_cuda`] reads.
pub const CUDA_ROOT_ENV: &[&str] = &["CUDA_HOME", "CUDA_PATH"];

/// Every environment variable this script reads to decide what it builds: Cargo reruns the script when one changes.
/// Both spellings of each setting are listed, so the kernels are recompiled when `GB_CUDA_ARCH` changes too.
pub fn rerun_env() -> Vec<String> {
    let mut vars: Vec<String> = SETTINGS.iter().flat_map(|v| [format!("REXL3_{v}"), format!("GB_{v}")]).collect();
    vars.extend(CUDA_ROOT_ENV.iter().map(|v| v.to_string()));
    vars
}

fn find_cuda() -> Option<PathBuf> {
    if setting("NO_CUDA").is_some() {
        return None;
    }
    if let Ok(h) = env::var("CUDA_HOME").or_else(|_| env::var("CUDA_PATH")) {
        let p = PathBuf::from(h);
        if p.join("bin/nvcc").exists() {
            return Some(p);
        }
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            if dir.join("nvcc").exists() {
                if let Some(root) = dir.parent() {
                    return Some(root.to_path_buf());
                }
            }
        }
    }
    ["/usr/local/cuda", "/usr/local/cuda-13.0", "/usr/local/cuda-13"]
        .iter()
        .map(PathBuf::from)
        .find(|p| p.join("bin/nvcc").exists())
}

/// Stamps the commit this build is made from into the binary as `REXL3_COMMIT`.
fn stamp_commit() {
    for v in ["REXL3_COMMIT", "REXL3_BUILD_COMMIT"] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    println!("cargo:rerun-if-changed=../server/build.rs");
    let crate_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let set = |name: &str| env::var(name).ok();
    let (commit, wrong_name) = (set("REXL3_COMMIT"), set("REXL3_BUILD_COMMIT"));
    let s = server_build::stamp::stamp(&crate_dir.join("../.."), &crate_dir, commit.as_deref(), wrong_name.as_deref());
    for f in &s.rerun {
        println!("cargo:rerun-if-changed={}", f.display());
    }
    println!("cargo:rustc-env=REXL3_COMMIT={}", s.commit);
}

fn main() {
    stamp_commit();
    println!("cargo::rustc-check-cfg=cfg(gb_quant_no_cuda)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=csrc");
    println!("cargo:rerun-if-changed=../cuda/kernel_build.rs");
    for v in rerun_env() {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let Some(cuda) = find_cuda() else {
        println!("cargo:rustc-cfg=gb_quant_no_cuda");
        return;
    };
    let arch = setting("CUDA_ARCH").unwrap_or_else(|| "sm_121".to_string());
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let nvcc = cuda.join("bin/nvcc");
    let mut sources: Vec<PathBuf> =
        fs::read_dir("csrc").map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
    sources.retain(|p| p.extension().is_some_and(|e| e == "cu"));
    sources.sort();
    let stage = kernel_build::stage_or_warn("quant", Path::new("csrc"));
    let cuda_bin = cuda.join("bin");
    let mut objects = Vec::new();
    for src in &sources {
        println!("cargo:rerun-if-changed={}", src.display());
        let obj = out.join(src.file_stem().unwrap()).with_extension("o");
        let extra = extra_flags(src);
        let file = src.file_name().expect("a kernel source has a file name").to_string_lossy();
        let ok = kernel_build::Compile {
            nvcc: &nvcc,
            cuda_bin: &cuda_bin,
            stage: stage.as_deref(),
            flags: NVCC_FLAGS,
            arch: &arch,
            extra: &extra,
            file: &file,
            object: &obj,
        }
        .run();
        assert!(ok, "nvcc failed on {}", src.display());
        objects.push(obj);
    }
    if !objects.is_empty() {
        let lib = out.join("libgbquantkernels.a");
        let _ = fs::remove_file(&lib);
        let status = Command::new("ar").arg("crs").arg(&lib).args(&objects).status().expect("run ar");
        assert!(status.success(), "ar failed");
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-lib=static=gbquantkernels");
    }
    link_cuda_libs(&cuda);
}

fn link_cuda_libs(cuda: &Path) {
    println!("cargo:rustc-link-search=native={}", cuda.join("lib64").display());
    for lib in ["cusolver", "cublas", "cublasLt", "cudart", "stdc++"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
}
