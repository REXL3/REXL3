//! The Nemotron MoE launchers refuse argument sets under which their kernels would write past a caller's buffer, before
//! anything is launched.
//!
//! The router's top-k (22) and expert count (512) are compile-time constants of `csrc/nemotron_moe.cu`, and its kernels take
//! rows in fixed chunks, so no row count overruns a shared array. What a caller can get wrong is the capacity it states for
//! two buffers the kernels index by counts they compute on the device:
//!
//! * the per-expert pair lists, `[512][cap]`: an expert is picked by a row at most once, so its list can reach `rows` entries.
//!   `gb_nm2_select` and `gb_nm_bucket` refuse a `cap` below that (as `gb_nmp_bucket`, the prefill launcher, already did);
//! * the tickets of the routed projection, `npass` a (group, column block): a group of up to `lcap` rows runs in passes of 8.
//!   `gb_nm2_gemm4` and `gb_nm2_gemmk` refuse fewer than `ceil(lcap / 8)` passes.
//!
//! Every call here expects `cudaErrorInvalidValue` (1). The launchers check before they touch the stream or any pointer, so
//! the tests need no device: the pointers are host addresses that are never read. Run them with `CUDA_VISIBLE_DEVICES=""` to be
//! sure of it: a launcher that let one of these through would then fail with another code instead of launching.
#![cfg(not(gb_no_cuda))]

// the launchers are declared below as they are exported; this links the crate's kernel library into the test
extern crate gb_cuda;

use core::ffi::c_void;
use core::ptr::{null, null_mut};

const INVALID: i32 = 1; // cudaErrorInvalidValue
const TOPK: i32 = 22;

type Gemm = unsafe extern "C" fn(
    *const c_void,
    i32,
    i32,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    i32,
    i32,
    *const c_void,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
    i32,
    *mut c_void,
    i32,
    *const c_void,
    *mut c_void,
    i32,
    *mut c_void,
) -> i32;

extern "C" {
    fn gb_nm_bucket(pick: *const c_void, p: i32, cap: i32, cnt: *mut c_void, lists: *mut c_void, s: *mut c_void) -> i32;
    fn gb_nm2_select(
        logits: *const c_void,
        bias: *const c_void,
        scale: f32,
        pick: *mut c_void,
        wts: *mut c_void,
        rows: i32,
        cap: i32,
        cnt: *mut c_void,
        lists: *mut c_void,
        active: *mut c_void,
        nact: *mut c_void,
        ctr: *mut c_void,
        s: *mut c_void,
    ) -> i32;
    fn gb_nm2_gemm4(
        src: *const c_void,
        div: i32,
        ksrc: i32,
        lists: *const c_void,
        cnt: *const c_void,
        active: *const c_void,
        nact: *const c_void,
        fixed: i32,
        lcap: i32,
        tab: *const c_void,
        zgroups: i32,
        k: i32,
        n: i32,
        sl: i32,
        partial: *mut c_void,
        cap: i32,
        out: *mut c_void,
        relu2: i32,
        add: *const c_void,
        tickets: *mut c_void,
        npass: i32,
        s: *mut c_void,
    ) -> i32;
    fn gb_nm2_gemmk(
        src: *const c_void,
        div: i32,
        ksrc: i32,
        lists: *const c_void,
        cnt: *const c_void,
        active: *const c_void,
        nact: *const c_void,
        fixed: i32,
        lcap: i32,
        tab: *const c_void,
        zgroups: i32,
        k: i32,
        n: i32,
        sl: i32,
        partial: *mut c_void,
        cap: i32,
        out: *mut c_void,
        relu2: i32,
        add: *const c_void,
        tickets: *mut c_void,
        npass: i32,
        s: *mut c_void,
    ) -> i32;
}

/// A host address that stands for "this argument is present". Nothing reads it: the call is refused first.
fn present(slot: &mut [u64; 4]) -> *mut c_void {
    slot.as_mut_ptr().cast()
}

/// (rows, cap) with fewer list entries an expert than rows: the engine's own calls pass `cap = rows`.
const SHORT_LISTS: [(i32, i32); 5] = [(2, 1), (64, 63), (64, 1), (128, 64), (512, 511)];

#[test]
fn the_select_launcher_refuses_lists_shorter_than_the_rows() {
    let mut b = [0u64; 4];
    let p = present(&mut b);
    for (rows, cap) in SHORT_LISTS {
        let rc = unsafe { gb_nm2_select(p, p, 1.0, p, p, rows, cap, p, p, p, p, p, null_mut()) };
        assert_eq!(rc, INVALID, "gb_nm2_select: {rows} rows with lists of {cap}");
    }
}

#[test]
fn the_bucket_launcher_refuses_lists_shorter_than_the_rows() {
    let mut b = [0u64; 4];
    let p = present(&mut b);
    for (rows, cap) in SHORT_LISTS {
        let rc = unsafe { gb_nm_bucket(p, rows * TOPK, cap, p, p, null_mut()) };
        assert_eq!(rc, INVALID, "gb_nm_bucket: {rows} rows ({} pairs) with lists of {cap}", rows * TOPK);
    }
    // a pair count that is not a whole number of rows still needs room for the last, partial row
    let rc = unsafe { gb_nm_bucket(p, 64 * TOPK + 1, 64, p, p, null_mut()) };
    assert_eq!(rc, INVALID, "gb_nm_bucket: 64 rows and one pair with lists of 64");
}

/// A routed projection call (lists present) with every other argument valid: K = 128, N = 128, one slice.
fn routed(f: Gemm, lcap: i32, npass: i32) -> i32 {
    let mut b = [0u64; 4];
    let p = present(&mut b);
    unsafe { f(p, 1, 128, p, p, null(), null(), 0, lcap, p, 512, 128, 128, 1, p, lcap, p, 0, null(), p, npass, null_mut()) }
}

#[test]
fn the_routed_projection_launchers_refuse_fewer_ticket_passes_than_the_longest_list_needs() {
    let entries: [(&str, Gemm); 2] = [("gb_nm2_gemm4", gb_nm2_gemm4), ("gb_nm2_gemmk", gb_nm2_gemmk)];
    // (rows of the longest list, passes of 8 rows stated): one pass short each
    for (lcap, npass) in [(9, 1), (64, 7), (65, 8), (128, 15), (512, 1)] {
        assert!(npass * 8 < lcap);
        for (name, f) in entries {
            assert_eq!(routed(f, lcap, npass), INVALID, "{name}: lists of {lcap} rows with {npass} passes of 8");
        }
    }
}
