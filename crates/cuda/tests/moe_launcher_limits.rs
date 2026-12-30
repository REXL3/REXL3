//! The MoE and top-k launchers refuse the shapes their kernels cannot hold, before anything is launched.
//!
//! Every call here hands a launcher a shape past a fixed limit of its kernels and expects `cudaErrorInvalidValue` (1). The
//! launchers check the shape before they touch the stream or any pointer, so these tests need no device and no device memory:
//! the pointers are host addresses that are never read. Run them with `CUDA_VISIBLE_DEVICES=""` to be sure of it: a launcher
//! that let one of these shapes through would then fail with another code instead of launching.
//!
//! * `gb_ling_fmoe_forward`: the Ling route kernels keep one entry a (row, pick) in shared arrays of `ROUTE_EMAX = 768` entries
//!   with no spill route, so `rows * (top_k + 1)` (the shared expert is the extra entry) is at most 768. The fmoe launchers
//!   (`gb_fmoe_forward` and its variants) spill a route past 768 to the workspace instead, so they are not refused on size;
//!   `fmoe_route_spill.rs` runs those shapes on the device. They still refuse a missing workspace and an empty router (below).
//! * `gb_fmoep_forward`, `gb_ling_fmoep_forward_with_epilogue`: the prefill route kernels score 16 experts a lane, 512 a
//!   token (the grouped one 8 groups of 64), so at most 512 routed experts.
//! * `gb_ling_topk_f16`: 64 int32 counters at the head of the workspace, one a row, so at most 64 rows.
//!
//! The accepted side of the decode limit (768 entries exactly, compared with a host router) is in `fmoe_router_topk16.rs`.
#![cfg(not(gb_no_cuda))]

// the launchers are declared below as they are exported; this links the crate's kernel library into the test
extern crate gb_cuda;

use core::ffi::c_void;
use core::ptr::{null, null_mut};

const INVALID: i32 = 1; // cudaErrorInvalidValue
const H: i32 = 256;
const I: i32 = 128;
const KC: i32 = 2;

type Decode = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    i32,
    *const c_void,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const i32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
    *mut c_void,
    *const f32,
    i32,
    i32,
    f32,
    f32,
    f32,
) -> i32;

type DecodePairs = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    i32,
    *const c_void,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const u64,
    *const i32,
    *const i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
    *mut c_void,
    f32,
    f32,
) -> i32;

extern "C" {
    fn gb_fmoe_forward(
        x: *const c_void,
        logits: *const c_void,
        logits_f32: i32,
        shared_gate: *const c_void,
        g_t: *const u64,
        g_su: *const u64,
        g_sv: *const u64,
        u_t: *const u64,
        u_su: *const u64,
        u_sv: *const u64,
        d_t: *const u64,
        d_su: *const u64,
        d_sv: *const u64,
        ktab: *const i32,
        out: *mut c_void,
        t: i32,
        ne: i32,
        top_k: i32,
        h: i32,
        i: i32,
        kc: i32,
        max_tokens: i32,
        ws: *mut c_void,
        stream: *mut c_void,
        expert_bias: *const f32,
        n_group: i32,
        topk_group: i32,
        routed_limit: f32,
        shared_limit: f32,
        routed_scaling: f32,
    ) -> i32;
    fn gb_fmoe_forward_row_staged(
        x: *const c_void,
        logits: *const c_void,
        logits_f32: i32,
        shared_gate: *const c_void,
        g_t: *const u64,
        g_su: *const u64,
        g_sv: *const u64,
        u_t: *const u64,
        u_su: *const u64,
        u_sv: *const u64,
        d_t: *const u64,
        d_su: *const u64,
        d_sv: *const u64,
        ktab: *const i32,
        out: *mut c_void,
        t: i32,
        ne: i32,
        top_k: i32,
        h: i32,
        i: i32,
        kc: i32,
        max_tokens: i32,
        ws: *mut c_void,
        stream: *mut c_void,
        expert_bias: *const f32,
        n_group: i32,
        topk_group: i32,
        routed_limit: f32,
        shared_limit: f32,
        routed_scaling: f32,
    ) -> i32;
    fn gb_ling_fmoe_forward(
        x: *const c_void,
        logits: *const c_void,
        logits_f32: i32,
        shared_gate: *const c_void,
        g_t: *const u64,
        g_su: *const u64,
        g_sv: *const u64,
        u_t: *const u64,
        u_su: *const u64,
        u_sv: *const u64,
        d_t: *const u64,
        d_su: *const u64,
        d_sv: *const u64,
        ktab: *const i32,
        out: *mut c_void,
        t: i32,
        ne: i32,
        top_k: i32,
        h: i32,
        i: i32,
        kc: i32,
        max_tokens: i32,
        ws: *mut c_void,
        stream: *mut c_void,
        expert_bias: *const f32,
        n_group: i32,
        topk_group: i32,
        routed_limit: f32,
        shared_limit: f32,
        routed_scaling: f32,
        post_silu: i32,
    ) -> i32;
    fn gb_fmoe_forward_pairs(
        x: *const c_void,
        logits: *const c_void,
        logits_f32: i32,
        shared_gate: *const c_void,
        g_t: *const u64,
        g_su: *const u64,
        g_sv: *const u64,
        u_t: *const u64,
        u_su: *const u64,
        u_sv: *const u64,
        d_t: *const u64,
        d_su: *const u64,
        d_sv: *const u64,
        ktab: *const i32,
        own: *const i32,
        t: i32,
        ne: i32,
        top_k: i32,
        h: i32,
        i: i32,
        kc: i32,
        max_tokens: i32,
        ws: *mut c_void,
        stream: *mut c_void,
        routed_limit: f32,
        shared_limit: f32,
    ) -> i32;
    fn gb_fmoe_forward_pairs_unfilled(
        x: *const c_void,
        logits: *const c_void,
        logits_f32: i32,
        shared_gate: *const c_void,
        g_t: *const u64,
        g_su: *const u64,
        g_sv: *const u64,
        u_t: *const u64,
        u_su: *const u64,
        u_sv: *const u64,
        d_t: *const u64,
        d_su: *const u64,
        d_sv: *const u64,
        ktab: *const i32,
        own: *const i32,
        t: i32,
        ne: i32,
        top_k: i32,
        h: i32,
        i: i32,
        kc: i32,
        max_tokens: i32,
        ws: *mut c_void,
        stream: *mut c_void,
        routed_limit: f32,
        shared_limit: f32,
    ) -> i32;
    fn gb_fmoep_forward(
        x: *const c_void,
        logits: *const c_void,
        logits_f32: i32,
        shared_gate: *const c_void,
        g_t: *const u64,
        g_su: *const u64,
        g_sv: *const u64,
        u_t: *const u64,
        u_su: *const u64,
        u_sv: *const u64,
        d_t: *const u64,
        d_su: *const u64,
        d_sv: *const u64,
        ktab: *const i32,
        out: *mut c_void,
        t: i32,
        ne: i32,
        top_k: i32,
        h: i32,
        i: i32,
        max_tokens: i32,
        ws: *mut c_void,
        stream: *mut c_void,
        expert_bias: *const f32,
        n_group: i32,
        topk_group: i32,
        routed_limit: f32,
        shared_limit: f32,
        routed_scaling: f32,
    ) -> i32;
    fn gb_ling_fmoep_forward_with_epilogue(
        x: *const c_void,
        logits: *const c_void,
        logits_f32: i32,
        shared_gate: *const c_void,
        g_t: *const u64,
        g_su: *const u64,
        g_sv: *const u64,
        u_t: *const u64,
        u_su: *const u64,
        u_sv: *const u64,
        d_t: *const u64,
        d_su: *const u64,
        d_sv: *const u64,
        ktab: *const i32,
        out: *mut c_void,
        t: i32,
        ne: i32,
        top_k: i32,
        h: i32,
        i: i32,
        max_tokens: i32,
        ws: *mut c_void,
        stream: *mut c_void,
        expert_bias: *const f32,
        n_group: i32,
        topk_group: i32,
        routed_limit: f32,
        shared_limit: f32,
        routed_scaling: f32,
        post_silu: i32,
        hidden: *const c_void,
        norm_w: *const f32,
        norm_out: *mut c_void,
        eps: f32,
        next_suh: *const c_void,
        next_xh: *mut c_void,
    ) -> i32;
    fn gb_ling_topk_f16_workspace_bytes(rows: i32, valid: i32, count: i32) -> usize;
    fn gb_ling_topk_f16(
        logits: *const c_void,
        rows: i32,
        stride: i32,
        valid: i32,
        count: i32,
        ids: *mut c_void,
        vals: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: *mut c_void,
    ) -> i32;
}

/// A host address that stands for "this argument is present". Nothing reads it: the shape is refused first.
fn present(slot: &mut [u64; 4]) -> *mut c_void {
    slot.as_mut_ptr().cast()
}

/// (rows, top_k) past 768 entries with the shared expert, each inside the per-argument limits (rows <= 64, top_k <= 16).
const PAST_ROUTE_CAPACITY: [(i32, i32); 4] = [(60, 12), (46, 16), (64, 12), (64, 16)];

/// One decode launch of `t` rows over `ne` routed experts at `top_k`, with `ws` as the workspace argument and `more` after the shared ones.
macro_rules! decode_launch {
    ($f:expr, $t:expr, $ne:expr, $top_k:expr, $ws:expr $(, $more:expr)*) => {{
        let mut gate = [0u64; 4];
        let p = null::<u64>();
        unsafe {
            $f(
                    null(),
                    null(),
                    0,
                    present(&mut gate),
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    p,
                    null(),
                    null_mut(),
                    $t,
                    $ne,
                    $top_k,
                    H,
                    I,
                    KC,
                    64,
                    $ws,
                    null_mut(),
                    null(),
                    0,
                    0,
                    0.0,
                    0.0,
                    1.0,
                $($more,)*
            )
        }
    }};
}

fn decode_shape(f: Decode, t: i32, ne: i32, top_k: i32, ws: *mut c_void) -> i32 {
    decode_launch!(f, t, ne, top_k, ws)
}

/// The Ling launcher, without the SiLU of Ling-3.2-Air's blocks.
fn ling_decode_shape(t: i32, ne: i32, top_k: i32, ws: *mut c_void) -> i32 {
    decode_launch!(gb_ling_fmoe_forward, t, ne, top_k, ws, 0)
}

/// One pairs decode launch (`own` present) of `t` rows over `ne` routed experts at `top_k`, with `ws` as the workspace argument.
fn decode_pairs_shape(f: DecodePairs, t: i32, ne: i32, top_k: i32, ws: *mut c_void) -> i32 {
    let (mut gate, mut own) = ([0u64; 4], [0u64; 4]);
    let p = null::<u64>();
    unsafe {
        f(
            null(),
            null(),
            0,
            present(&mut gate),
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            null(),
            present(&mut own).cast(),
            t,
            ne,
            top_k,
            H,
            I,
            KC,
            64,
            ws,
            null_mut(),
            0.0,
            0.0,
        )
    }
}

#[test]
fn the_ling_decode_launcher_refuses_more_route_entries_than_its_shared_arrays_hold() {
    // the fmoe launchers spill these routes (fmoe_route_spill.rs); the Ling route kernels have no spill route and keep the refusal
    let mut ws = [0u64; 4];
    for (t, top_k) in PAST_ROUTE_CAPACITY {
        assert!(t * (top_k + 1) > 768 && t <= 64 && top_k <= 16);
        assert_eq!(
            ling_decode_shape(t, 64, top_k, present(&mut ws)),
            INVALID,
            "gb_ling_fmoe_forward: {t} rows at top-{top_k} is {} route entries",
            t * (top_k + 1)
        );
    }
}

/// The fmoe launchers refuse a call with no workspace, no routed experts or no top-k before anything is launched. These
/// checks stay now that a route past 768 entries spills; the spilled shapes themselves run on the device in fmoe_route_spill.rs.
#[test]
fn the_fmoe_launchers_refuse_a_missing_workspace_and_an_empty_router_before_launch() {
    let mut ws = [0u64; 4];
    let ws_host = present(&mut ws);
    let decode: [(&str, Decode); 2] =
        [("gb_fmoe_forward", gb_fmoe_forward), ("gb_fmoe_forward_row_staged", gb_fmoe_forward_row_staged)];
    for (name, f) in decode {
        assert_eq!(decode_shape(f, 64, 64, 16, null_mut()), INVALID, "{name}: no workspace");
        assert_eq!(decode_shape(f, 8, 0, 8, ws_host), INVALID, "{name}: no routed experts");
        assert_eq!(decode_shape(f, 8, 64, 0, ws_host), INVALID, "{name}: top-k 0");
    }
    let pairs: [(&str, DecodePairs); 2] =
        [("gb_fmoe_forward_pairs", gb_fmoe_forward_pairs), ("gb_fmoe_forward_pairs_unfilled", gb_fmoe_forward_pairs_unfilled)];
    for (name, f) in pairs {
        assert_eq!(decode_pairs_shape(f, 64, 64, 16, null_mut()), INVALID, "{name}: no workspace");
        assert_eq!(decode_pairs_shape(f, 8, 0, 8, ws_host), INVALID, "{name}: no routed experts");
        assert_eq!(decode_pairs_shape(f, 8, 64, 0, ws_host), INVALID, "{name}: top-k 0");
    }
}

/// `expert_bias` present with `n_group` groups of 64 selects the group-limited router; null with 0 groups the plain one.
fn prefill_plain(ne: i32) -> i32 {
    let mut gate = [0u64; 4];
    let p = null::<u64>();
    unsafe {
        gb_fmoep_forward(
            null(),
            null(),
            0,
            present(&mut gate),
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            null(),
            null_mut(),
            1,
            ne,
            8,
            H,
            I,
            1,
            null_mut(),
            null_mut(),
            null(),
            0,
            0,
            0.0,
            0.0,
            1.0,
        )
    }
}

fn prefill_grouped(ne: i32, n_group: i32) -> i32 {
    let (mut gate, mut bias) = ([0u64; 4], [0u64; 4]);
    let p = null::<u64>();
    unsafe {
        gb_fmoep_forward(
            null(),
            null(),
            0,
            present(&mut gate),
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            null(),
            null_mut(),
            1,
            ne,
            8,
            H,
            I,
            1,
            null_mut(),
            null_mut(),
            present(&mut bias).cast(),
            n_group,
            4,
            0.0,
            0.0,
            1.0,
        )
    }
}

fn ling_prefill(ne: i32, n_group: i32) -> i32 {
    let (mut gate, mut bias) = ([0u64; 4], [0u64; 4]);
    let p = null::<u64>();
    let expert_bias: *const f32 = if n_group > 0 { present(&mut bias).cast() } else { null() };
    let topk_group = if n_group > 0 { 4 } else { 0 };
    unsafe {
        gb_ling_fmoep_forward_with_epilogue(
            null(),
            null(),
            0,
            present(&mut gate),
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            null(),
            null_mut(),
            1,
            ne,
            8,
            H,
            I,
            1,
            null_mut(),
            null_mut(),
            expert_bias,
            n_group,
            topk_group,
            0.0,
            0.0,
            1.0,
            0,
            null(),
            null(),
            null_mut(),
            0.0,
            null(),
            null_mut(),
        )
    }
}

#[test]
fn the_prefill_launchers_refuse_more_experts_than_the_route_kernels_score() {
    // 9 to 15 groups of 64, and the old limit itself (1,023 routed experts and the shared one)
    for ne in [576, 640, 960, 1023] {
        assert_eq!(prefill_plain(ne), INVALID, "gb_fmoep_forward, plain router, {ne} experts");
        assert_eq!(ling_prefill(ne, 0), INVALID, "gb_ling_fmoep_forward_with_epilogue, plain router, {ne} experts");
    }
    for n_group in [9, 10, 15] {
        let ne = 64 * n_group;
        assert_eq!(prefill_grouped(ne, n_group), INVALID, "gb_fmoep_forward, {n_group} groups of 64");
        assert_eq!(ling_prefill(ne, n_group), INVALID, "gb_ling_fmoep_forward_with_epilogue, {n_group} groups of 64");
    }
}

#[test]
fn the_fused_top_k_refuses_more_rows_than_it_has_counters() {
    let (valid, count) = (4096, 8);
    let at_limit = unsafe { gb_ling_topk_f16_workspace_bytes(64, valid, count) };
    assert!(at_limit > 256, "64 rows are supported: {at_limit} bytes");
    for rows in [65, 128, 4096] {
        assert_eq!(unsafe { gb_ling_topk_f16_workspace_bytes(rows, valid, count) }, 0, "{rows} rows have no workspace size");
        // every argument present, aligned and large enough for the stage-1 pools of this many rows: only `rows` is wrong
        let mut buf = vec![0u128; 4];
        let ptr: *mut c_void = buf.as_mut_ptr().cast();
        let rc = unsafe { gb_ling_topk_f16(ptr, rows, valid, valid, count, ptr, ptr, ptr, usize::MAX, null_mut()) };
        assert_eq!(rc, INVALID, "gb_ling_topk_f16 at {rows} rows");
    }
}
