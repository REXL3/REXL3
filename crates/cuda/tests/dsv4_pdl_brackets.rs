//! DeepSeek-V4.1's programmatic dependent launch (PDL) brackets (`csrc/pdl.cuh`, `csrc/dsv4_moe_group.cu`,
//! `csrc/fp8_linear.cu`, `csrc/dsv4_mtp_gpu.cu`).
//!
//! # What is pinned, and against what
//!
//! PDL only changes *when* a grid may start, never a bit: a kernel launched with the attribute must call `pdl_wait`
//! before its first read of a predecessor's output, and `pdl_trigger` after its own last store. Both are no-ops in a
//! kernel launched without the attribute, so bit 8 (`kDsv4`) is the only switch, and the output must be identical with
//! it on and off.
//!
//! The source guards run on a CPU-only box: they parse the translation units and assert the mask bits, the launch
//! discipline (the DSV4 kernels that take the attribute carry the in-kernel wait and are launched through the
//! wrapper) and that the draft chain, which has no wait site, is never given the attribute. The device test runs the
//! real fp8 small-M GEMMs — the single and paired decode forms at 1, 5 and 9 rows — twice with the mask at 0 and
//! twice at 15, and asserts every output is byte-identical; a second device test repeats those passes with the legacy
//! default stream kept busy and asserts nothing changes. The GEMMs run on a non-blocking stream, so the tests clear their
//! outputs on that stream and finish their uploads before launching: a `DevBuf::zeroed` clear or a pageable upload on the
//! legacy stream is not ordered before the GEMM. Both print `not run: no device` and return when there is no GPU.

use gb_cuda::exl3_linear::{pdl_bits, set_pdl_mask, Dtype};
use gb_cuda::fp8_linear::*;
use gb_cuda::{device_available, DevBuf, Stream};

const PDL_CUH: &str = include_str!("../csrc/pdl.cuh");
const MOE_GROUP_CU: &str = include_str!("../csrc/dsv4_moe_group.cu");
const FP8_LINEAR_CU: &str = include_str!("../csrc/fp8_linear.cu");
const MTP_GPU_CU: &str = include_str!("../csrc/dsv4_mtp_gpu.cu");

// ---------------------------------------------------------------------------------------------- source guards

/// The value of `name = N` in `pdl.cuh`'s bit enum.
fn bit(name: &str) -> i32 {
    let at = PDL_CUH.find(name).unwrap_or_else(|| panic!("pdl.cuh no longer declares {name}"));
    let tail = &PDL_CUH[at..];
    let eq = tail.find('=').expect("no initialiser");
    let digits: String = tail[eq + 1..].trim_start().chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().unwrap_or_else(|_| panic!("{name} has no integer initialiser: {}", &tail[..40.min(tail.len())]))
}

/// The family bits, and the union the mask is clamped to. A launch attribute selected by a bit the enum does not have
/// is never applied, and `mask()`'s `atoi(e) & kAll` would silently drop bit 8 if `kAll` were still 7.
#[test]
fn the_mask_names_every_family_and_dsv4_is_its_own_bit() {
    assert_eq!(bit("kExl3 = "), 1, "the EXL3 chain bit moved");
    assert_eq!(bit("kMhc = "), 2, "the mHC bit moved");
    assert_eq!(bit("kMoe = "), 4, "the routed MoE bit moved");
    assert_eq!(bit("kDsv4 = "), 8, "the DeepSeek-V4.1 bit moved");
    assert_eq!(bit("kAll = "), 1 | 2 | 4 | 8, "kAll is not the union of the family bits");
    assert_eq!(bit("kAll = "), pdl_bits::ALL, "pdl.cuh's kAll and the Rust mask disagree");
    assert_eq!(pdl_bits::DSV4, 1 << 3, "the Rust DSV4 bit moved");
    assert_eq!(pdl_bits::EXL3 | pdl_bits::MHC | pdl_bits::MOE | pdl_bits::DSV4, pdl_bits::ALL);
}

/// The body of a `__global__` definition, up to the next one (so a wait in the following kernel cannot satisfy this).
fn kernel_body(src: &'static str, name: &str) -> &'static str {
    let at = src.find(&format!(" {}(", name)).unwrap_or_else(|| panic!("{name} is gone from its translation unit"));
    let head = src[..at].rfind("__global__ void").expect("no definition head");
    let rest = &src[head + 1..];
    let end = rest.find("__global__ void ").unwrap_or(rest.len());
    &rest[..end]
}

/// `pdl_wait` in the header is what makes the attribute safe, so every DSV4 kernel the chain hands the attribute must
/// call it before its first read of a predecessor's output, and trigger after its own last store.
#[test]
fn every_dsv4_kernel_launched_with_the_attribute_waits_first() {
    for kernel in ["scatter_k", "group_fast_k", "gather_rot_in_w13_k"] {
        let body = kernel_body(MOE_GROUP_CU, kernel);
        assert!(
            body.contains("gbp_pdl::pdl_wait()"),
            "{kernel} takes the PDL attribute but has no pdl_wait before its first read"
        );
        assert!(
            body.contains("gbp_pdl::pdl_trigger()"),
            "{kernel} lets its successor start without a pdl_trigger after its last store"
        );
    }
}

/// The DSV4 launches that carry the attribute go through the wrapper: a raw `<<<>>>` silently drops it, so the mask
/// would read as on while nothing changed.
#[test]
fn the_dsv4_decode_launches_go_through_the_pdl_wrapper() {
    for call in ["scatter_k", "group_fast_k", "gather_rot_in_w13_k"] {
        assert!(!MOE_GROUP_CU.contains(&format!("{}<<<", call)), "a raw launch is back in dsv4_moe_group.cu: {call}<<<");
        assert!(
            MOE_GROUP_CU.contains(&format!("gbp_pdl::launch_pdl(pdl_dsv4(), {}", call)),
            "{call} is no longer launched through gbp_pdl::launch_pdl"
        );
    }
    assert!(
        FP8_LINEAR_CU.contains("gbp_pdl::launch_pdl(pdl_fp8(), fp8_gemm_sk_kernel<"),
        "the single small-M GEMM lost its PDL launch"
    );
    assert!(
        FP8_LINEAR_CU.contains("gbp_pdl::launch_pdl(pdl_fp8(), fp8_gemm_pair_sk_kernel<"),
        "the paired small-M GEMM lost its PDL launch"
    );
    for line in FP8_LINEAR_CU.lines() {
        if line.contains("fp8_gemm_sk_kernel<") || line.contains("fp8_gemm_pair_sk_kernel<") {
            assert!(!line.contains("<<<"), "a raw fp8 small-M launch is back: {line}");
        }
    }
    // The wait guards the first load of the K chunk and the trigger follows the last output store.
    let cta = FP8_LINEAR_CU.find("__device__ __forceinline__ void fp8_gemm_sk_cta").expect("fp8_gemm_sk_cta is gone");
    let wait = FP8_LINEAR_CU[cta..].find("gbp_pdl::pdl_wait();").expect("no pdl_wait in fp8_gemm_sk_cta");
    let trigger = FP8_LINEAR_CU[cta..].find("gbp_pdl::pdl_trigger();").expect("no pdl_trigger in fp8_gemm_sk_cta");
    assert!(wait < trigger, "fp8_gemm_sk_cta triggers before it waits");
}

/// The draft chain has no `pdl_wait` site, so giving it the attribute would let a kernel read a predecessor's output
/// before it is written. `pdl_mtp()` must therefore stay false, with the launch sites wrapped so enabling it later is
/// one line plus the waits.
#[test]
fn the_draft_chain_stays_off_the_attribute() {
    let at = MTP_GPU_CU.find("inline bool pdl_mtp()").expect("pdl_mtp is gone");
    let line = MTP_GPU_CU[at..].lines().next().unwrap();
    assert!(line.contains("false"), "the draft chain now takes the PDL attribute without an in-kernel wait: {line}");
    assert!(!MTP_GPU_CU.contains("pdl_wait()"), "a draft kernel waits, so pdl_mtp() can be enabled");
    assert!(
        MTP_GPU_CU.matches("gbp_pdl::launch_pdl(pdl_mtp()").count() >= 20,
        "the draft chain's wrapped launches are disappearing"
    );
}

// ---------------------------------------------------------------------------------------------- device parity

/// xorshift64*, so the data is the same everywhere and needs no dependency.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    /// A finite positive half in `[0.25, 2)`.
    fn half(&mut self) -> u16 {
        0x3400 + (self.next_u64() % 0x0C00) as u16
    }
    /// A finite E4M3 bit pattern (the 0x7F NaN encoding excluded).
    fn e4m3(&mut self) -> u8 {
        (self.next_u64() % 0x7F) as u8
    }
    /// An E8M0 exponent near 2^0, so a scaled product stays inside half's range.
    fn e8m0(&mut self) -> u8 {
        110 + (self.next_u64() % 8) as u8
    }
}

/// One fp8 layer's weights and activations, built once and reused for every mask.
struct Case {
    x: DevBuf,
    w1: Fp8Weights,
}

fn build(rows: usize, n: usize, k: usize, seed: u64) -> Case {
    const TILE: usize = 32;
    let mut rng = Rng(seed);
    let x16: Vec<u16> = (0..rows * k).map(|_| rng.half()).collect();
    let w: Vec<u8> = (0..n * k).map(|_| rng.e4m3()).collect();
    let s: Vec<u8> = (0..(n / TILE) * (k / TILE)).map(|_| rng.e8m0()).collect();
    let case = Case { x: DevBuf::from_slice(&x16).unwrap(), w1: Fp8Weights::new(n, k, &w, &s).unwrap() };
    // The uploads are pageable `cudaMemcpy`s on the legacy default stream, which can return before the DMA lands, and the
    // GEMMs run on a non-blocking stream that does not wait for that stream: finish them before any launch.
    gb_cuda::rt::device_sync().unwrap();
    case
}

/// An output buffer cleared on `st` itself. `DevBuf::zeroed` clears on the legacy default stream, which `st` (non-blocking)
/// does not wait for, so its `cudaMemset` could land after the GEMM's stores and zero them.
fn output(bytes: usize, st: &Stream) -> DevBuf {
    let mut y = DevBuf::alloc(bytes).unwrap();
    y.memset_async(0, st).unwrap();
    y
}

/// The two device tests flip the process-wide PDL mask, so they run one at a time.
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// With `busy` > 0, a `cudaMemset` of that many bytes queued on the legacy default stream just before each output is
/// made, alive until the output is read back: anything else left on that stream then lands well after the GEMM.
fn legacy_busy(busy: usize) -> Option<DevBuf> {
    (busy > 0).then(|| DevBuf::zeroed(busy).unwrap())
}

/// The real decode shapes (wo and wkv single, wq_a+wkv and shared w1+w3 pairs) at the row counts a 9-row speculative
/// verify window runs, once per mask in 0 / 15 / 0 / 15. Every output is read back after `st` drains.
fn passes(st: &Stream, busy: usize) -> Vec<Vec<Vec<u16>>> {
    // (n, k, seed): wkv then wo, the two single-projection decode GEMMs.
    let singles = [(512usize, 2304usize, 1u64), (5120, 8192, 2)];
    // (n1, n2, k, seed): wq_a+wkv then the shared w1+w3 pair.
    let pairs = [(1280usize, 512usize, 512usize, 3u64), (2304, 2304, 5120, 4)];

    let mut results: Vec<Vec<Vec<u16>>> = Vec::new();
    for &mask in &[0, pdl_bits::ALL, 0, pdl_bits::ALL] {
        set_pdl_mask(mask).unwrap();
        let mut run: Vec<Vec<u16>> = Vec::new();
        for &(n, k, seed) in singles.iter() {
            let c = build(9, n, k, seed);
            for m in [1usize, 5, 9] {
                let _busy = legacy_busy(busy);
                let mut y = output(m * n * 2, st);
                c.w1.forward(&c.x, &mut y, m, Dtype::F16, st).unwrap();
                st.sync().unwrap();
                run.push(y.to_vec::<u16>().unwrap());
            }
        }
        for &(n1, n2, k, seed) in &pairs {
            let a = build(9, n1, k, seed);
            let b = build(9, n2, k, seed + 100);
            let _busy = legacy_busy(busy);
            let mut y1 = output(9 * n1 * 2, st);
            let mut y2 = output(9 * n2 * 2, st);
            Fp8Weights::forward_pair(&a.w1, &mut y1, &b.w1, &mut y2, &a.x, 9, Dtype::F16, st).unwrap();
            st.sync().unwrap();
            run.push(y1.to_vec::<u16>().unwrap());
            run.push(y2.to_vec::<u16>().unwrap());
        }
        results.push(run);
    }
    set_pdl_mask(0).unwrap();
    results
}

/// The mask at 0 and at 15 must produce the same bytes, and a second pass at the same mask must reproduce the first
/// exactly (a replay may not drift either).
fn assert_parity(results: &[Vec<Vec<u16>>]) {
    for (i, (off, on)) in results[0].iter().zip(&results[1]).enumerate() {
        assert_eq!(off, on, "case {i}: the PDL attribute changed the fp8 bits");
    }
    for (i, (a, b)) in results[0].iter().zip(&results[2]).enumerate() {
        assert_eq!(a, b, "case {i}: two mask-0 runs differ");
    }
    for (i, (a, b)) in results[1].iter().zip(&results[3]).enumerate() {
        assert_eq!(a, b, "case {i}: two mask-15 runs differ");
    }
}

#[test]
fn dsv41_fp8_decode_is_bit_identical_with_the_pdl_mask_on_and_off() {
    if !device_available() {
        eprintln!("not run: no device");
        return;
    }
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let st = Stream::new_nonblocking().unwrap();
    let results = passes(&st, 0);
    assert_parity(&results);
    let cases: usize = results[0].len();
    let values: usize = results[0].iter().map(|r| r.len()).sum();
    println!("{cases} fp8 outputs ({values} halves) bit-identical over the mask 0 / 15 / 0 / 15 passes");
}

/// The same passes with the legacy default stream kept busy (a large clear queued on it before each output), so anything
/// else on it lands after the GEMM: the GEMMs' non-blocking stream does not wait for it, so the test's buffers must be
/// ordered on that stream for the outputs to match a pass made with the legacy stream quiet. Before they were, a late
/// `cudaMemset` zeroed part of an output, which the parity test above saw only intermittently, under load.
#[test]
fn dsv41_fp8_decode_outputs_hold_with_the_legacy_stream_busy() {
    if !device_available() {
        eprintln!("not run: no device");
        return;
    }
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let st = Stream::new_nonblocking().unwrap();
    let quiet = passes(&st, 0);
    assert_parity(&quiet);
    let busy = passes(&st, 256 << 20);
    for (p, (q, b)) in quiet.iter().zip(&busy).enumerate() {
        for (i, (q, b)) in q.iter().zip(b).enumerate() {
            let diff = q.iter().zip(b).filter(|(x, y)| x != y).count();
            assert!(diff == 0, "pass {p} case {i}: {diff} of {} halves changed with the legacy default stream busy", q.len());
        }
    }
    println!("{} passes x {} fp8 outputs unchanged with the legacy default stream busy", busy.len(), busy[0].len());
}
