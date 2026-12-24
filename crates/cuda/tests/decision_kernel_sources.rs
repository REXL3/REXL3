//! The Nemotron Decision kernel SOURCES, run on the CPU and compared with their host twins.
//!
//! `csrc/decision_glue.cu`, `csrc/decision_rope.cu` and `csrc/decision_attn.cu` were written on a machine with no nvcc
//! and no GPU. This test is what could be done about that there: `tests/decision_emu/emulate.py` compiles the three
//! files, unchanged but for their launch statements, as host C++ against a small stand-in for the CUDA headers (one host
//! thread per CUDA thread, `__syncthreads` as a barrier, `__shared__` storage shared by a block, a real exchange for the
//! warp shuffle), runs every launcher on deterministic inputs and writes inputs and outputs to a tape. Here each output
//! is compared, **bit for bit**, with the host twin the model's CPU reference forward is built from
//! (`gb_cuda::decision_glue`, `decision_rope`, `decision_attn`).
//!
//! What a pass means: the kernels' index arithmetic, reduction orders, masking, online softmax and rounding do what the
//! twins do, including across block and tile boundaries, and no launch deadlocks or reads outside its buffers under
//! this execution model. What it does not mean: that nvcc accepts the files, or that a GB10 computes the same bits
//! (`tests/decision_kernels.rs` is that gate, on a device). On this machine even SwiGLU and attention are bit-equal,
//! because the emulated kernel and the twin call the same `expf`; on a device they differ in the last place.
//!
//! The kernel copies are compiled as C++17, the standard nvcc builds them with. The test needs a C++17 compiler and
//! python3, so it runs only when asked:
//!
//!     REXL3_DECISION_KERNEL_CHECK=1 cargo test -p gb-cuda --test decision_kernel_sources -- --nocapture
use gb_cuda::decision_glue::{self as glue, ActQuant};
use gb_cuda::{decision_attn as attn, decision_rope as rope};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const ENV: &str = "REXL3_DECISION_KERNEL_CHECK";

enum Data {
    F32(Vec<f32>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
}

struct Tape(BTreeMap<String, Data>);

impl Tape {
    fn read(path: &Path) -> Self {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mut at = 0usize;
        let mut out = BTreeMap::new();
        while at < bytes.len() {
            let mut take = |n: usize| -> &[u8] {
                let s = &bytes[at..at + n];
                at += n;
                s
            };
            let name_len = u32::from_le_bytes(take(4).try_into().unwrap()) as usize;
            let name = String::from_utf8(take(name_len).to_vec()).unwrap();
            let dtype = take(1)[0];
            let count = u64::from_le_bytes(take(8).try_into().unwrap()) as usize;
            let data = match dtype {
                0 => Data::F32(take(count * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
                1 => Data::U16(take(count * 2).chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect()),
                2 => Data::U32(take(count * 4).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()),
                3 => Data::I32(take(count * 4).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()),
                other => panic!("{name}: unknown dtype {other}"),
            };
            assert!(out.insert(name.clone(), data).is_none(), "{name} is on the tape twice");
        }
        Tape(out)
    }
    fn get(&self, name: &str) -> &Data {
        self.0.get(name).unwrap_or_else(|| panic!("the tape has no {name}"))
    }
    fn f32(&self, name: &str) -> &[f32] {
        match self.get(name) {
            Data::F32(v) => v,
            _ => panic!("{name} is not f32"),
        }
    }
    fn u16(&self, name: &str) -> &[u16] {
        match self.get(name) {
            Data::U16(v) => v,
            _ => panic!("{name} is not u16"),
        }
    }
    fn u32(&self, name: &str) -> &[u32] {
        match self.get(name) {
            Data::U32(v) => v,
            _ => panic!("{name} is not u32"),
        }
    }
    fn i32(&self, name: &str) -> &[i32] {
        match self.get(name) {
            Data::I32(v) => v,
            _ => panic!("{name} is not i32"),
        }
    }
    fn one(&self, name: &str) -> usize {
        self.u32(name)[0] as usize
    }
}

/// Bit equality of two fp32 slices, naming the first difference (a NaN equals a NaN of any payload).
fn same(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let equal = g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan());
        assert!(
            equal,
            "{what}: element {i} is {g:e} ({:#010x}) in the kernel and {w:e} ({:#010x}) in the twin",
            g.to_bits(),
            w.to_bits()
        );
    }
}

fn emulate() -> Option<Tape> {
    if std::env::var(ENV).as_deref() != Ok("1") {
        eprintln!("{ENV} is not 1: skipping (this test compiles the kernel sources with the system C++ compiler)");
        return None;
    }
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/decision_emu");
    let out = std::env::temp_dir().join(format!("rexl3-decision-kernel-check-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    let cxx = std::env::var("CXX").unwrap_or_else(|_| "c++".into());
    let status = std::process::Command::new("python3")
        .arg(here.join("emulate.py"))
        .arg("--out")
        .arg(&out)
        .arg("--cxx")
        .arg(cxx)
        .status()
        .expect("python3 runs the emulation build");
    assert!(status.success(), "the kernel sources did not compile and run as host C++");
    let tape = Tape::read(&out.join("tape.bin"));
    let _ = std::fs::remove_dir_all(&out);
    Some(tape)
}

#[test]
fn the_kernel_sources_compute_what_their_host_twins_compute() {
    let Some(t) = emulate() else { return };
    let mut checked = 0usize;

    // embedding gather
    let hidden = t.one("embed.hidden");
    let want = glue::embed_host(t.u16("embed.table"), t.u32("embed.ids"), hidden);
    same("embed", t.f32("embed.out"), &want);
    assert!(want[4 * hidden..5 * hidden].iter().all(|&v| v == 0.0), "the id past the table is a zero row");
    checked += 1;

    // RMSNorm at three widths
    for dim in [300usize, 4096, 64] {
        let p = format!("rmsnorm{dim}");
        assert_eq!(t.one(&format!("{p}.dim")), dim);
        let want = glue::rmsnorm_host(t.f32(&format!("{p}.x")), t.f32(&format!("{p}.w")), dim, 1e-5);
        same(&p, t.f32(&format!("{p}.out")), &want);
        checked += 1;
    }

    // the activation quantizer: the fp16 bits the kernel stored, in every mode and scale the driver ran
    let x = t.f32("quant.x");
    let cases = t.one("quant.cases");
    assert!(cases >= 11, "plain, five FP8 scales and five NVFP4 scales");
    for i in 0..cases {
        let scale = t.f32(&format!("quant{i}.scale"))[0];
        let how = match t.one(&format!("quant{i}.mode")) {
            0 => ActQuant::Plain,
            1 => ActQuant::Fp8 { input_scale: scale },
            _ => ActQuant::Nvfp4 { input_scale: scale },
        };
        let got = t.u16(&format!("quant{i}.y"));
        let want = glue::act_quant_host(x, how);
        assert_eq!(got.len(), want.len());
        for (j, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let nan = |h: u16| h & 0x7c00 == 0x7c00 && h & 0x03ff != 0;
            assert!(
                g == w || (nan(g) && nan(w)),
                "{how:?}: element {j} (x = {:e}) is {g:#06x} in the kernel and {w:#06x} in the twin",
                x[j]
            );
        }
        checked += 1;
    }

    // scale, axpy, SwiGLU, gather
    let mut scaled = t.f32("elem.y").to_vec();
    glue::scale_host(&mut scaled, 0.00317);
    same("scale", t.f32("elem.scaled"), &scaled);
    let mut sum = t.f32("elem.h").to_vec();
    glue::axpy_host(&mut sum, t.f32("elem.y"), 0.00317);
    same("axpy", t.f32("elem.sum"), &sum);
    let mut act = t.f32("elem.g").to_vec();
    glue::swiglu_host(&mut act, t.f32("elem.u"));
    same("swiglu", t.f32("elem.act"), &act);
    let width = t.one("gather.width");
    same("gather", t.f32("gather.out"), &glue::gather_host(t.f32("elem.y"), t.u32("gather.idx"), width));
    checked += 4;

    // RoPE: Q with its gains, K without
    let (positions, gains) = (t.i32("rope.positions"), t.f32("rope.gains"));
    let (cos, sin) = (t.f32("rope.cos"), t.f32("rope.sin"));
    let mut q = t.f32("rope.q_in").to_vec();
    rope::rope_host(&mut q, attn::Q_HEADS, attn::HEAD_DIM, positions, Some(gains), cos, sin).unwrap();
    same("rope q", t.f32("rope.q_out"), &q);
    let mut k = t.f32("rope.k_in").to_vec();
    rope::rope_host(&mut k, attn::KV_HEADS, attn::HEAD_DIM, positions, None, cos, sin).unwrap();
    same("rope k", t.f32("rope.k_out"), &k);
    assert_ne!(t.f32("rope.q_out"), t.f32("rope.q_in"), "the rotation did something");
    checked += 2;

    // attention: the accurate layout, the packed layout, one row, and a peaked score
    for name in ["attn_full", "attn_packed", "attn_one", "attn_peaked"] {
        let f = |s: &str| t.f32(&format!("{name}.{s}"));
        let (start, end) = (t.u32(&format!("{name}.start")), t.u32(&format!("{name}.end")));
        let shared = t.one(&format!("{name}.shared"));
        let want =
            attn::attention_host(f("q"), f("k"), f("v"), shared, start, end, attn::Q_HEADS, attn::KV_HEADS, attn::HEAD_DIM)
                .unwrap();
        same(name, f("out"), &want);
        assert!(f("out").iter().all(|v| v.is_finite()), "{name}: finite");
        checked += 1;
    }
    // the peaked read returns key 4's value for row 2, exactly
    let (v, out) = (t.f32("attn_peaked.v"), t.f32("attn_peaked.out"));
    for h in 0..attn::Q_HEADS {
        let kv = h / (attn::Q_HEADS / attn::KV_HEADS);
        let got = &out[2 * attn::Q_ROW_ELEMS + h * attn::HEAD_DIM..2 * attn::Q_ROW_ELEMS + (h + 1) * attn::HEAD_DIM];
        let want = &v[4 * attn::KV_ROW_ELEMS + kv * attn::HEAD_DIM..4 * attn::KV_ROW_ELEMS + (kv + 1) * attn::HEAD_DIM];
        same("the peaked row", got, want);
    }
    // the packed read's second question does not read its first: its rows equal a run with the first question's keys moved
    let (q, k, v) = (t.f32("attn_packed.q"), t.f32("attn_packed.k").to_vec(), t.f32("attn_packed.v").to_vec());
    let (mut k2, mut v2) = (k.clone(), v.clone());
    for x in k2[3 * attn::KV_ROW_ELEMS..5 * attn::KV_ROW_ELEMS]
        .iter_mut()
        .chain(v2[3 * attn::KV_ROW_ELEMS..5 * attn::KV_ROW_ELEMS].iter_mut())
    {
        *x = -*x + 0.5;
    }
    let (start, end) = (t.u32("attn_packed.start"), t.u32("attn_packed.end"));
    let moved = attn::attention_host(q, &k2, &v2, 3, start, end, attn::Q_HEADS, attn::KV_HEADS, attn::HEAD_DIM).unwrap();
    same("question 2 with question 1 moved", &moved[5 * attn::Q_ROW_ELEMS..], &t.f32("attn_packed.out")[5 * attn::Q_ROW_ELEMS..]);

    eprintln!("decision kernel sources: {checked} kernel runs equal their host twins bit for bit");
}
