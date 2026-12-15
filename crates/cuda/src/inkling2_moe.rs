//! Inkling-2-Mini routed MoE for decode-sized row counts (`rows` <= 8), GPU-indexed: the expert ids and router weights are read from
//! device memory, so a decode step issues its MoE with no host round trip (kernels in `csrc/inkling2_moe.cu`).
//!
//! [`Tables`] is one layer's device pointer tables (built once at load from the layer's EXL3 experts): per expert id the u64
//! device addresses of gate / up / down trellis, input sign (`suh`) and output sign (`svh`), plus `ktab` i32 `[experts][3]` =
//! K2 (twice the bits) of gate, up, down. Mixed widths are per expert, so any mix of the 11 EXL3 widths runs in one launch.
//!
//! [`prefill`] is the grouped path for any row count (the model takes it above 8 rows): each expert's rows share every trellis-tile
//! decode, and every row's output is bit-equal to [`decode`] of that row alone (the plan runs on the device; no host round trip).
//! It needs every expert's gate and up at one width ([`Tables::grouped`]).
//!
//! [`decode`] launches stage A (gate, up, softcapped SwiGLU), stage B (down) and the ordered combine on the given stream and
//! returns without synchronising. Shapes are fixed at hidden 2304, intermediate 1152, top-8 (the Inkling-2-Mini MoE); any
//! other shape is `CudaError(-22)` (`cudaErrorInvalidValue`), and buffers too small for the launch are `CudaError(1)`.
#![allow(clippy::too_many_arguments)]

use crate::rt::{CudaError, DevBuf, Stream};
use core::ffi::c_void;

/// Hidden width the kernels are instantiated for.
pub const HIDDEN: usize = 2304;
/// Expert intermediate width the kernels are instantiated for.
pub const INTER: usize = 1152;
/// Experts per token.
pub const TOPK: usize = 8;

const INVALID: CudaError = CudaError(-22);

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_inkling2_moe_stage_a(
            x: *const c_void,
            sel: *const c_void,
            g_t: *const c_void,
            g_su: *const c_void,
            g_sv: *const c_void,
            u_t: *const c_void,
            u_su: *const c_void,
            u_sv: *const c_void,
            ktab: *const c_void,
            num_experts: i32,
            act_ws: *mut c_void,
            hidden: i32,
            inter: i32,
            top_k: i32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_moe_stage_b(
            act_ws: *const c_void,
            sel: *const c_void,
            d_t: *const c_void,
            d_su: *const c_void,
            d_sv: *const c_void,
            ktab: *const c_void,
            num_experts: i32,
            down_ws: *mut c_void,
            rw: *const c_void,
            out: *mut c_void,
            hidden: i32,
            inter: i32,
            top_k: i32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_moe_decode(
            x: *const c_void,
            sel: *const c_void,
            rw: *const c_void,
            g_t: *const c_void,
            g_su: *const c_void,
            g_sv: *const c_void,
            u_t: *const c_void,
            u_su: *const c_void,
            u_sv: *const c_void,
            d_t: *const c_void,
            d_su: *const c_void,
            d_sv: *const c_void,
            ktab: *const c_void,
            num_experts: i32,
            act_ws: *mut c_void,
            down_ws: *mut c_void,
            out: *mut c_void,
            hidden: i32,
            inter: i32,
            top_k: i32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_moe_prefill(
            x: *const c_void,
            sel: *const c_void,
            rw: *const c_void,
            g_t: *const c_void,
            g_su: *const c_void,
            g_sv: *const c_void,
            u_t: *const c_void,
            u_su: *const c_void,
            u_sv: *const c_void,
            d_t: *const c_void,
            d_su: *const c_void,
            d_sv: *const c_void,
            ktab: *const c_void,
            num_experts: i32,
            widths_gu: u32,
            widths_d: u32,
            ws: *mut c_void,
            ws_bytes: i64,
            out: *mut c_void,
            hidden: i32,
            inter: i32,
            top_k: i32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// The K2 widths (twice the bits) both paths decode: 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7 and 8 bits.
pub const K2_WIDTHS: [u32; 11] = [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16];

/// One layer's device pointer tables: `ptrs` = nine u64 arrays of `experts` entries, in the order gate (trellis, su, sv), up
/// (trellis, su, sv), down (trellis, su, sv); `ktab` = i32 `[experts * 3]` (K2 of gate, up, down).
#[derive(Debug)]
pub struct Tables {
    ptrs: DevBuf,
    ktab: DevBuf,
    experts: usize,
    /// Bit K2 set: some expert's gate / up has that width.
    widths_gu: u32,
    /// Bit K2 set: some expert's down has that width.
    widths_d: u32,
    /// Every expert's gate and up share one K2, and every K2 is one of [`K2_WIDTHS`]: [`prefill`] takes these tables.
    grouped: bool,
}

impl Tables {
    /// Uploads the tables. `ptrs` is `[9][experts]` u64 device addresses (row-major, the order above); `ktab` is `[experts][3]`.
    /// The buffers the addresses point into must outlive every [`decode`] call.
    pub fn from_host(ptrs: &[u64], ktab: &[i32], experts: usize) -> Result<Self, CudaError> {
        if experts == 0 || ptrs.len() != 9 * experts || ktab.len() != 3 * experts {
            return Err(INVALID);
        }
        let known = |k: i32| k > 0 && K2_WIDTHS.contains(&(k as u32));
        let (mut widths_gu, mut widths_d, mut grouped) = (0u32, 0u32, true);
        for e in ktab.chunks_exact(3) {
            grouped &= e[0] == e[1] && known(e[0]) && known(e[2]);
            if known(e[0]) {
                widths_gu |= 1 << e[0];
            }
            if known(e[1]) {
                widths_gu |= 1 << e[1];
            }
            if known(e[2]) {
                widths_d |= 1 << e[2];
            }
        }
        Ok(Self { ptrs: DevBuf::from_slice(ptrs)?, ktab: DevBuf::from_slice(ktab)?, experts, widths_gu, widths_d, grouped })
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Whether [`prefill`] takes these tables (gate and up of every expert at one width, every width a built one).
    pub fn grouped(&self) -> bool {
        self.grouped
    }

    /// (gate/up, down) width masks: bit K2 set = some expert has that width.
    pub fn width_masks(&self) -> (u32, u32) {
        (self.widths_gu, self.widths_d)
    }
}

fn need(b: &DevBuf, bytes: usize, what: &str) -> Result<(), CudaError> {
    if b.bytes() < bytes {
        eprintln!("inkling2_moe {what}: buffer of {} bytes, the launch touches {bytes}", b.bytes());
        return Err(CudaError(1));
    }
    Ok(())
}

/// Scratch sizes for `rows` rows: (activation bytes, down-output bytes).
pub const fn scratch_bytes(rows: usize) -> (usize, usize) {
    (rows * TOPK * INTER * 2, rows * TOPK * HIDDEN * 2)
}

impl Tables {
    fn p(&self, k: usize) -> *const c_void {
        self.ptrs.ptr_at(k * self.experts * 8) as *const c_void
    }
}

/// Stage A only: gate and up matvecs and the softcapped SwiGLU into `act_ws`. Launch only.
pub fn stage_a(x: &DevBuf, sel: &DevBuf, t: &Tables, act_ws: &mut DevBuf, rows: usize, st: &Stream) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    if rows > 128 {
        return Err(INVALID);
    }
    need(x, rows * HIDDEN * 2, "x")?;
    need(sel, rows * TOPK * 4, "sel")?;
    need(act_ws, scratch_bytes(rows).0, "act")?;
    let rc = unsafe {
        ffi::gb_inkling2_moe_stage_a(
            x.ptr(),
            sel.ptr(),
            t.p(0),
            t.p(1),
            t.p(2),
            t.p(3),
            t.p(4),
            t.p(5),
            t.ktab.ptr(),
            t.experts as i32,
            act_ws.ptr(),
            HIDDEN as i32,
            INTER as i32,
            TOPK as i32,
            rows as i32,
            st.raw(),
        )
    };
    CudaError::check(rc)
}

/// Stage B only: the down matvec into `down_ws`, then the ordered combine into `out`. Launch only.
pub fn stage_b(
    act_ws: &DevBuf,
    sel: &DevBuf,
    rw: &DevBuf,
    t: &Tables,
    down_ws: &mut DevBuf,
    out: &mut DevBuf,
    rows: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    if rows > 128 {
        return Err(INVALID);
    }
    let (act_b, down_b) = scratch_bytes(rows);
    need(act_ws, act_b, "act")?;
    need(down_ws, down_b, "down")?;
    need(sel, rows * TOPK * 4, "sel")?;
    need(rw, rows * TOPK * 4, "rw")?;
    need(out, rows * HIDDEN * 2, "out")?;
    let rc = unsafe {
        ffi::gb_inkling2_moe_stage_b(
            act_ws.ptr(),
            sel.ptr(),
            t.p(6),
            t.p(7),
            t.p(8),
            t.ktab.ptr(),
            t.experts as i32,
            down_ws.ptr(),
            rw.ptr(),
            out.ptr(),
            HIDDEN as i32,
            INTER as i32,
            TOPK as i32,
            rows as i32,
            st.raw(),
        )
    };
    CudaError::check(rc)
}

/// One routed-MoE decode step for `rows` rows. `x` bf16 `[rows, HIDDEN]` (the normalised MLP input), `sel` i32 `[rows, TOPK]`
/// (router indices), `rw` f32 `[rows, TOPK]` (router weights), `out` bf16 `[rows, HIDDEN]`. `act_ws` / `down_ws` hold
/// [`scratch_bytes`]`(rows)`. Launches only; no host transfer, no synchronisation.
pub fn decode(
    x: &DevBuf,
    sel: &DevBuf,
    rw: &DevBuf,
    t: &Tables,
    act_ws: &mut DevBuf,
    down_ws: &mut DevBuf,
    out: &mut DevBuf,
    rows: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    if rows > 128 {
        return Err(INVALID);
    }
    let (act_b, down_b) = scratch_bytes(rows);
    need(x, rows * HIDDEN * 2, "x")?;
    need(sel, rows * TOPK * 4, "sel")?;
    need(rw, rows * TOPK * 4, "rw")?;
    need(act_ws, act_b, "act")?;
    need(down_ws, down_b, "down")?;
    need(out, rows * HIDDEN * 2, "out")?;
    let p = |k: usize| -> *const c_void { t.ptrs.ptr_at(k * t.experts * 8) as *const c_void };
    let rc = unsafe {
        ffi::gb_inkling2_moe_decode(
            x.ptr(),
            sel.ptr(),
            rw.ptr(),
            p(0),
            p(1),
            p(2),
            p(3),
            p(4),
            p(5),
            p(6),
            p(7),
            p(8),
            t.ktab.ptr(),
            t.experts as i32,
            act_ws.ptr(),
            down_ws.ptr(),
            out.ptr(),
            HIDDEN as i32,
            INTER as i32,
            TOPK as i32,
            rows as i32,
            st.raw(),
        )
    };
    CudaError::check(rc)
}

/// Workspace bytes [`prefill`] needs for `rows` rows over `experts` experts (the layout of `ikp_layout` in csrc/inkling2_moe.cu: the
/// plan, the gate/up and down A fragments of the padded sorted rows, and the per-pair down slots, each part 256-byte aligned).
pub const fn prefill_ws_bytes(rows: usize, experts: usize) -> usize {
    const fn al(b: usize) -> usize {
        b.div_ceil(256) * 256
    }
    if rows == 0 || experts == 0 {
        return 0;
    }
    let p = rows * TOPK;
    let m = if experts < p { experts } else { p };
    let padded = (p + 15 * m + 15) / 16 * 16;
    let cap_one = m;
    let cap_many = padded / 16 / 4 + m + 1;
    let b = p.div_ceil(256);
    al(padded * 4)
        + al(p * 4)
        + al((cap_one + cap_many) * 16)
        + al(16)
        + al(b * experts * 4)
        + al(experts * 4)
        + 2 * al(padded * HIDDEN * 2)
        + al(padded * INTER * 2)
        + al(p * HIDDEN * 2)
}

/// The grouped routed MoE for `rows` rows (any count; the model takes it above 8): every row's bf16 output equals [`decode`] of
/// that row alone, bit for bit. Arguments as [`decode`], plus `ws` of [`prefill_ws_bytes`]`(rows, t.experts())` bytes. The tables
/// must be [`Tables::grouped`]. Launches only; no host transfer, no synchronisation.
pub fn prefill(
    x: &DevBuf,
    sel: &DevBuf,
    rw: &DevBuf,
    t: &Tables,
    ws: &mut DevBuf,
    out: &mut DevBuf,
    rows: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    if !t.grouped {
        return Err(INVALID);
    }
    need(x, rows * HIDDEN * 2, "x")?;
    need(sel, rows * TOPK * 4, "sel")?;
    need(rw, rows * TOPK * 4, "rw")?;
    need(ws, prefill_ws_bytes(rows, t.experts), "prefill workspace")?;
    need(out, rows * HIDDEN * 2, "out")?;
    let rc = unsafe {
        ffi::gb_inkling2_moe_prefill(
            x.ptr(),
            sel.ptr(),
            rw.ptr(),
            t.p(0),
            t.p(1),
            t.p(2),
            t.p(3),
            t.p(4),
            t.p(5),
            t.p(6),
            t.p(7),
            t.p(8),
            t.ktab.ptr(),
            t.experts as i32,
            t.widths_gu,
            t.widths_d,
            ws.ptr(),
            ws.bytes() as i64,
            out.ptr(),
            HIDDEN as i32,
            INTER as i32,
            TOPK as i32,
            rows as i32,
            st.raw(),
        )
    };
    CudaError::check(rc)
}
