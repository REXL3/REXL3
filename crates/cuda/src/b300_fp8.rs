//! Blackwell (`sm_10x` / B300) native FP8 E4M3 dense and routed-MoE engine.
//!
//! Repacks EXL3 trellises on GPU at model load into single-copy row-major `W_f8 [N, K]` (E4M3) + per-row FP32 scale
//! `s_w [N]`. One weight copy serves both:
//! - Decode (`rows <= 64`): K128 full-cacheline `cp.async.cg` -> SMEM -> `mma.sync.m16n8k32.f32.e4m3.e4m3.f32`,
//!   shape-only split-K plan -> 0-ULP bit-exact row invariance across `rows = 1..=64`.
//! - Prefill (`rows > 64`): `cublasLt` FP8 `SCALAR_32F` (`CUDA_R_16BF` output, `ws = 0`, `tcgen05`) + fused epilogues.
//!
//! Guarded strictly to discrete `sm_10x` (B200/B300) with sufficient VRAM; GB10 (`sm_121`) never activates this path.

use crate::exl3_linear::{Dtype, Exl3Weights};
use crate::moe::{ExpertRegion, MoeDims, MoeScratch};
use crate::moe_prefill::PrefillScratch;
use crate::rt::{compute_capability, device_is_integrated, mem_info, CudaError, DevBuf, Stream};
use std::sync::OnceLock;

#[allow(non_snake_case)]
mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_b300_fp8_repack_ws_bytes(k: i32, n: i32) -> usize;
        pub fn gb_b300_fp8_repack_exl3(
            trellis: *const c_void,
            suh: *const c_void,
            svh: *const c_void,
            w_fp8_out: *mut c_void,
            s_w_out: *mut c_void,
            k: i32,
            n: i32,
            bits: i32,
            codebook: i32,
            ws: *mut c_void,
            ws_bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_b300_fp8_linear(
            x: *const c_void,
            x_dtype: i32,
            w_fp8: *const c_void,
            s_w: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            y_dtype: i32,
            m: i32,
            k: i32,
            n: i32,
            ws: *mut c_void,
            ws_bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_b300_fp8_gate_up_swiglu(
            x: *const c_void,
            x_dtype: i32,
            wg: *const c_void,
            sg: *const c_void,
            wu: *const c_void,
            su: *const c_void,
            y_f16: *mut c_void,
            m: i32,
            k: i32,
            n: i32,
            limit: f32,
            ws: *mut c_void,
            ws_bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_b300_fp8_moe_decode(
            x: *const c_void,
            x_dtype: i32,
            pick: *const c_void,
            wts: *const c_void,
            wts_is_f32: i32,
            wg: *const c_void,
            sg: *const c_void,
            wu: *const c_void,
            su: *const c_void,
            wd: *const c_void,
            sd: *const c_void,
            shared: *const c_void,
            y_f32: *mut c_void,
            uids: *mut c_void,
            ucount: *mut c_void,
            mcount: *mut c_void,
            members: *mut c_void,
            z_ws: *mut c_void,
            z_bytes: usize,
            rows: i32,
            topk: i32,
            k: i32,
            n: i32,
            e: i32,
            limit: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_b300_fp8_moe_prefill(
            x: *const c_void,
            x_dtype: i32,
            toff: *const c_void,
            cnt: *const c_void,
            spair: *const c_void,
            wg: *const c_void,
            sg: *const c_void,
            wu: *const c_void,
            su: *const c_void,
            wd: *const c_void,
            sd: *const c_void,
            xs_g_ws: *mut c_void,
            xs_g_bytes: usize,
            xs_u_ws: *mut c_void,
            xs_u_bytes: usize,
            xd_ws: *mut c_void,
            xd_bytes: usize,
            y_pairs: *mut c_void,
            rows: i32,
            topk: i32,
            k: i32,
            n: i32,
            e: i32,
            limit: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_b300_fp8_repack_exl3_slice(
            trellis: *const c_void,
            suh: *const c_void,
            svh: *const c_void,
            w_fp8_out: *mut c_void,
            s_w_out: *mut c_void,
            k_full: i32,
            n_full: i32,
            n0: i32,
            n_local: i32,
            k0: i32,
            k_local: i32,
            bits: i32,
            codebook: i32,
            ws: *mut c_void,
            ws_bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_b300_fp8_moe_decode_range(
            x: *const c_void,
            x_dtype: i32,
            pick: *const c_void,
            wts: *const c_void,
            wts_is_f32: i32,
            wg: *const c_void,
            sg: *const c_void,
            wu: *const c_void,
            su: *const c_void,
            wd: *const c_void,
            sd: *const c_void,
            shared: *const c_void,
            y_f32: *mut c_void,
            uids: *mut c_void,
            ucount: *mut c_void,
            mcount: *mut c_void,
            members: *mut c_void,
            z_ws: *mut c_void,
            z_bytes: usize,
            rows: i32,
            topk: i32,
            k: i32,
            n: i32,
            e_lo: i32,
            e_local: i32,
            limit: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_b300_fp8_moe_prefill_range(
            x: *const c_void,
            x_dtype: i32,
            toff: *const c_void,
            cnt: *const c_void,
            spair: *const c_void,
            wg: *const c_void,
            sg: *const c_void,
            wu: *const c_void,
            su: *const c_void,
            wd: *const c_void,
            sd: *const c_void,
            xs_g_ws: *mut c_void,
            xs_g_bytes: usize,
            xs_u_ws: *mut c_void,
            xs_u_bytes: usize,
            xd_ws: *mut c_void,
            xd_bytes: usize,
            y_pairs: *mut c_void,
            rows: i32,
            topk: i32,
            k: i32,
            n: i32,
            e_lo: i32,
            e_local: i32,
            limit: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_b300_fp8_moe_prefill_combine_range(
            y_pairs: *const c_void,
            pick: *const c_void,
            wts_f32: *const c_void,
            shared: *const c_void,
            y_out: *mut c_void,
            rows: i32,
            topk: i32,
            k: i32,
            e_lo: i32,
            e_local: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_b300_fp8_prewarm(stream: *mut c_void) -> i32;
    }
}

fn codebook_code(cb: gb_exl3::Codebook) -> i32 {
    match cb {
        gb_exl3::Codebook::Inst3 => 0,
        gb_exl3::Codebook::Mcg => 1,
        gb_exl3::Codebook::Mul1 => 2,
    }
}

/// Whether this device is a discrete Blackwell datacenter GPU (`sm_100` / `sm_103`).
pub fn is_discrete_sm10x() -> bool {
    !device_is_integrated() && matches!(compute_capability(), Some((10, 0 | 3)))
}

/// Minimum GPU VRAM (210 GiB) to auto-enable full-model FP8 repacking for Hy4.1-Flash (~146 GiB FP8 + 60 GiB Engram).
const AUTO_MIN_VRAM_BYTES: usize = 210usize << 30;

/// Whether the B300 Blackwell native FP8 engine is enabled (`REXL3_B300_FP8=auto|1|0`).
/// Defaults to `auto`: enabled on discrete `sm_10x` with >= 210 GiB VRAM (B300 275 GiB), disabled on GB10 and smaller GPUs.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !is_discrete_sm10x() {
            return false;
        }
        match std::env::var("REXL3_B300_FP8").ok().as_deref().map(str::trim) {
            Some("0" | "false" | "off" | "no" | "FALSE" | "OFF" | "NO") => false,
            Some("1" | "true" | "on" | "yes" | "TRUE" | "ON" | "YES") => true,
            _ => mem_info().is_ok_and(|(_, total)| total >= AUTO_MIN_VRAM_BYTES),
        }
    })
}

/// Single-copy row-major FP8 E4M3 dense linear layer (`w [N, K]` bytes + per-row FP32 `s [N]`).
#[derive(Debug)]
pub struct B300Fp8Linear {
    pub w: DevBuf,
    pub s: DevBuf,
    pub k: usize,
    pub n: usize,
}

impl B300Fp8Linear {
    pub fn supported(w: &Exl3Weights) -> bool {
        w.bias.is_none() && w.k2 % 2 == 0 && w.k > 0 && w.n > 0 && w.k % 128 == 0 && w.n % 64 == 0
    }

    pub fn repack_ws_bytes(k: usize, n: usize) -> usize {
        unsafe { ffi::gb_b300_fp8_repack_ws_bytes(k as i32, n as i32) }
    }

    /// Repack an EXL3 weight matrix on GPU into permanent row-major FP8 `[N, K]` + per-row FP32 scale `[N]`.
    pub fn from_exl3(src: &Exl3Weights, ws: &mut DevBuf, st: &Stream) -> Result<Self, CudaError> {
        if !Self::supported(src) {
            return Err(CudaError::invalid());
        }
        let w = DevBuf::alloc(src.k * src.n)?;
        let s = DevBuf::alloc(src.n * 4)?;
        let rc = unsafe {
            ffi::gb_b300_fp8_repack_exl3(
                src.trellis.ptr(),
                src.suh.ptr(),
                src.svh.ptr(),
                w.ptr(),
                s.ptr(),
                src.k as i32,
                src.n as i32,
                src.bits as i32,
                codebook_code(src.codebook),
                ws.ptr(),
                ws.bytes(),
                st.raw(),
            )
        };
        CudaError::check(rc)?;
        Ok(Self { w, s, k: src.k, n: src.n })
    }

    /// Repack a contiguous `[n0..n0+n_local, k0..k0+k_local]` slice of an EXL3 matrix into FP8 E4M3.
    #[allow(clippy::too_many_arguments)]
    pub fn from_exl3_slice(
        src: &Exl3Weights,
        n0: usize,
        n_local: usize,
        k0: usize,
        k_local: usize,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<Self, CudaError> {
        if !Self::supported(src)
            || n0 + n_local > src.n
            || k0 + k_local > src.k
            || n_local == 0
            || k_local == 0
            || n_local % 64 != 0
            || k_local % 128 != 0
        {
            return Err(CudaError::invalid());
        }
        let w = DevBuf::alloc(k_local * n_local)?;
        let s = DevBuf::alloc(n_local * 4)?;
        let rc = unsafe {
            ffi::gb_b300_fp8_repack_exl3_slice(
                src.trellis.ptr(),
                src.suh.ptr(),
                src.svh.ptr(),
                w.ptr(),
                s.ptr(),
                src.k as i32,
                src.n as i32,
                n0 as i32,
                n_local as i32,
                k0 as i32,
                k_local as i32,
                src.bits as i32,
                codebook_code(src.codebook),
                ws.ptr(),
                ws.bytes(),
                st.raw(),
            )
        };
        CudaError::check(rc)?;
        Ok(Self { w, s, k: k_local, n: n_local })
    }

    pub fn forward(
        &self,
        x: &DevBuf,
        x_dt: Dtype,
        y: &mut DevBuf,
        y_dt: Dtype,
        rows: usize,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let rc = unsafe {
            ffi::gb_b300_fp8_linear(
                x.ptr(),
                x_dt as i32,
                self.w.ptr(),
                self.s.ptr(),
                core::ptr::null(),
                y.ptr(),
                y_dt as i32,
                rows as i32,
                self.k as i32,
                self.n as i32,
                ws.ptr(),
                ws.bytes(),
                st.raw(),
            )
        };
        CudaError::check(rc)
    }
}

/// Fused FP8 gate + up + SwiGLU(limit) -> FP16 `[rows, N]`.
pub fn gate_up_swiglu(
    gate: &B300Fp8Linear,
    up: &B300Fp8Linear,
    x: &DevBuf,
    x_dt: Dtype,
    y_f16: &mut DevBuf,
    rows: usize,
    limit: f32,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if gate.k != up.k || gate.n != up.n {
        return Err(CudaError::invalid());
    }
    let rc = unsafe {
        ffi::gb_b300_fp8_gate_up_swiglu(
            x.ptr(),
            x_dt as i32,
            gate.w.ptr(),
            gate.s.ptr(),
            up.w.ptr(),
            up.s.ptr(),
            y_f16.ptr(),
            rows as i32,
            gate.k as i32,
            gate.n as i32,
            limit,
            ws.ptr(),
            ws.bytes(),
            st.raw(),
        )
    };
    CudaError::check(rc)
}

/// Contiguous row-major FP8 E4M3 routed MoE expert bank (`[E, N, K]` gate/up + `[E, K, N]` down + per-row FP32 scales).
#[derive(Debug)]
pub struct B300Fp8Moe {
    pub wg: DevBuf,
    pub sg: DevBuf,
    pub wu: DevBuf,
    pub su: DevBuf,
    pub wd: DevBuf,
    pub sd: DevBuf,
    pub dims: MoeDims,
    pub e_lo: usize,
    pub e_local: usize,
}

impl B300Fp8Moe {
    /// Repack a contiguous uniform-width EXL3 expert region on GPU into permanent FP8 expert tensors (full `[0..E)`).
    /// Caller may drop `region` immediately after `st.sync()`.
    pub fn from_exl3_region(
        region: &DevBuf,
        lay: &ExpertRegion,
        dims: MoeDims,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<Self, CudaError> {
        Self::from_exl3_region_range(region, lay, dims, 0, dims.experts, ws, st)
    }

    /// Repack ALL `dims.experts` from an EXL3 `ExpertRegion` into TP-sharded native FP8 along `inter`:
    /// `gate` and `up` are N-sliced to `[i0 .. i0 + i_local]` (`[i_local, hidden]`),
    /// `down` is K-sliced to `[i0 .. i0 + i_local]` (`[hidden, i_local]`).
    /// Gives 100% deterministic load balance across TP ranks with zero router skew and identical VRAM to EP.
    pub fn from_exl3_region_tp(
        region: &DevBuf,
        lay: &ExpertRegion,
        dims: MoeDims,
        i0: usize,
        i_local: usize,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<Self, CudaError> {
        let (e_tot, k, n_full) = (dims.experts, dims.hidden, dims.inter);
        if k % 128 != 0 || n_full % 128 != 0 || i_local == 0 || i_local % 128 != 0 || i0 + i_local > n_full {
            return Err(CudaError::invalid());
        }
        let need = B300Fp8Linear::repack_ws_bytes(k, n_full).max(B300Fp8Linear::repack_ws_bytes(n_full, k));
        if ws.bytes() < need {
            return Err(CudaError::invalid());
        }
        let mat_bytes = k * i_local;
        let wg = DevBuf::alloc(e_tot * mat_bytes)?;
        let sg = DevBuf::alloc(e_tot * i_local * 4)?;
        let wu = DevBuf::alloc(e_tot * mat_bytes)?;
        let su = DevBuf::alloc(e_tot * i_local * 4)?;
        let wd = DevBuf::alloc(e_tot * mat_bytes)?;
        let sd = DevBuf::alloc(e_tot * k * 4)?;
        let cb = codebook_code(lay.codebook);
        for e in 0..e_tot {
            // Gate [i_local, K] sliced along N
            let rc = unsafe {
                ffi::gb_b300_fp8_repack_exl3_slice(
                    region.ptr_at(lay.gate.trellis + e * lay.gate.trellis_stride),
                    region.ptr_at(lay.gate.suh + e * k * 2),
                    region.ptr_at(lay.gate.svh + e * n_full * 2),
                    wg.ptr_at(e * mat_bytes),
                    sg.ptr_at(e * i_local * 4),
                    k as i32,
                    n_full as i32,
                    i0 as i32,
                    i_local as i32,
                    0,
                    k as i32,
                    lay.bits_gu as i32,
                    cb,
                    ws.ptr(),
                    ws.bytes(),
                    st.raw(),
                )
            };
            CudaError::check(rc)?;
            // Up [i_local, K] sliced along N
            let rc = unsafe {
                ffi::gb_b300_fp8_repack_exl3_slice(
                    region.ptr_at(lay.up.trellis + e * lay.up.trellis_stride),
                    region.ptr_at(lay.up.suh + e * k * 2),
                    region.ptr_at(lay.up.svh + e * n_full * 2),
                    wu.ptr_at(e * mat_bytes),
                    su.ptr_at(e * i_local * 4),
                    k as i32,
                    n_full as i32,
                    i0 as i32,
                    i_local as i32,
                    0,
                    k as i32,
                    lay.bits_gu as i32,
                    cb,
                    ws.ptr(),
                    ws.bytes(),
                    st.raw(),
                )
            };
            CudaError::check(rc)?;
            // Down [K, i_local] sliced along K
            let rc = unsafe {
                ffi::gb_b300_fp8_repack_exl3_slice(
                    region.ptr_at(lay.down.trellis + e * lay.down.trellis_stride),
                    region.ptr_at(lay.down.suh + e * n_full * 2),
                    region.ptr_at(lay.down.svh + e * k * 2),
                    wd.ptr_at(e * mat_bytes),
                    sd.ptr_at(e * k * 4),
                    n_full as i32,
                    k as i32,
                    0,
                    k as i32,
                    i0 as i32,
                    i_local as i32,
                    lay.bits_d as i32,
                    cb,
                    ws.ptr(),
                    ws.bytes(),
                    st.raw(),
                )
            };
            CudaError::check(rc)?;
        }
        let dims_local = MoeDims { inter: i_local, ..dims };
        Ok(Self { wg, sg, wu, su, wd, sd, dims: dims_local, e_lo: 0, e_local: e_tot })
    }

    /// Repack a contiguous EP-sharded uniform-width EXL3 expert region holding global experts `[e_lo..e_lo+e_local)`.
    pub fn from_exl3_region_range(
        region: &DevBuf,
        lay: &ExpertRegion,
        dims: MoeDims,
        e_lo: usize,
        e_local: usize,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<Self, CudaError> {
        let (e_cnt, k, n) = (e_local, dims.hidden, dims.inter);
        if k % 128 != 0 || n % 64 != 0 || n % 128 != 0 || k % 64 != 0 {
            return Err(CudaError::invalid());
        }
        let need = B300Fp8Linear::repack_ws_bytes(k, n).max(B300Fp8Linear::repack_ws_bytes(n, k));
        if ws.bytes() < need {
            return Err(CudaError::invalid());
        }
        let mat_bytes = k * n;
        let wg = DevBuf::alloc(e_cnt * mat_bytes)?;
        let sg = DevBuf::alloc(e_cnt * n * 4)?;
        let wu = DevBuf::alloc(e_cnt * mat_bytes)?;
        let su = DevBuf::alloc(e_cnt * n * 4)?;
        let wd = DevBuf::alloc(e_cnt * mat_bytes)?;
        let sd = DevBuf::alloc(e_cnt * k * 4)?;
        let cb = codebook_code(lay.codebook);
        for e in 0..e_cnt {
            // Gate [N, K]
            let rc = unsafe {
                ffi::gb_b300_fp8_repack_exl3(
                    region.ptr_at(lay.gate.trellis + e * lay.gate.trellis_stride),
                    region.ptr_at(lay.gate.suh + e * k * 2),
                    region.ptr_at(lay.gate.svh + e * n * 2),
                    wg.ptr_at(e * mat_bytes),
                    sg.ptr_at(e * n * 4),
                    k as i32,
                    n as i32,
                    lay.bits_gu as i32,
                    cb,
                    ws.ptr(),
                    ws.bytes(),
                    st.raw(),
                )
            };
            CudaError::check(rc)?;
            // Up [N, K]
            let rc = unsafe {
                ffi::gb_b300_fp8_repack_exl3(
                    region.ptr_at(lay.up.trellis + e * lay.up.trellis_stride),
                    region.ptr_at(lay.up.suh + e * k * 2),
                    region.ptr_at(lay.up.svh + e * n * 2),
                    wu.ptr_at(e * mat_bytes),
                    su.ptr_at(e * n * 4),
                    k as i32,
                    n as i32,
                    lay.bits_gu as i32,
                    cb,
                    ws.ptr(),
                    ws.bytes(),
                    st.raw(),
                )
            };
            CudaError::check(rc)?;
            // Down [K, N]
            let rc = unsafe {
                ffi::gb_b300_fp8_repack_exl3(
                    region.ptr_at(lay.down.trellis + e * lay.down.trellis_stride),
                    region.ptr_at(lay.down.suh + e * n * 2),
                    region.ptr_at(lay.down.svh + e * k * 2),
                    wd.ptr_at(e * mat_bytes),
                    sd.ptr_at(e * k * 4),
                    n as i32,
                    k as i32,
                    lay.bits_d as i32,
                    cb,
                    ws.ptr(),
                    ws.bytes(),
                    st.raw(),
                )
            };
            CudaError::check(rc)?;
        }
        Ok(Self { wg, sg, wu, su, wd, sd, dims, e_lo, e_local })
    }

    /// Routed FP8 MoE decode (`rows <= 64`, 0-ULP row-invariant across `rows = 1..=64`) using f32 router weights.
    #[allow(clippy::too_many_arguments)]
    pub fn run_decode_f32_wts(
        &self,
        x: &DevBuf,
        x_dt: Dtype,
        rows: usize,
        shared: Option<&DevBuf>,
        y_f32: &mut DevBuf,
        wts_f32: &DevBuf,
        ms: &mut MoeScratch,
        z_ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let rc = unsafe {
            ffi::gb_b300_fp8_moe_decode_range(
                x.ptr(),
                x_dt as i32,
                ms.pick.ptr(),
                wts_f32.ptr(),
                1,
                self.wg.ptr(),
                self.sg.ptr(),
                self.wu.ptr(),
                self.su.ptr(),
                self.wd.ptr(),
                self.sd.ptr(),
                shared.map_or(core::ptr::null(), |b| b.ptr() as *const core::ffi::c_void),
                y_f32.ptr(),
                ms.uids.ptr(),
                ms.ucount.ptr(),
                ms.mcount.ptr(),
                ms.members.ptr(),
                z_ws.ptr(),
                z_ws.bytes(),
                rows as i32,
                self.dims.topk as i32,
                self.dims.hidden as i32,
                self.dims.inter as i32,
                self.e_lo as i32,
                self.e_local as i32,
                self.dims.limit,
                st.raw(),
            )
        };
        CudaError::check(rc)
    }

    /// Routed FP8 MoE prefill (`rows > 64`) via `cublasLt` strided-batched FP8 `SCALAR_32F` (`tcgen05`, `ws = 0`).
    pub fn run_prefill_f32_wts(
        &self,
        x: &DevBuf,
        x_dt: Dtype,
        rows: usize,
        shared: Option<&DevBuf>,
        y_f32: &mut DevBuf,
        ps: &mut PrefillScratch,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let rc = unsafe {
            crate::moe_prefill::ffi::gb_moe_pf_plan_parallel(
                ps.pick.ptr(),
                ps.spair.ptr(),
                ps.items.ptr(),
                ps.nitems.ptr(),
                ps.plan_hist.ptr(),
                ps.plan_toff.ptr(),
                ps.plan_cnt.ptr(),
                ps.plan_cls.ptr(),
                rows as i32,
                self.dims.topk as i32,
                self.dims.experts as i32,
                ps.cap as i32,
                st.raw(),
            )
        };
        CudaError::check(rc)?;
        let rc = unsafe {
            ffi::gb_b300_fp8_moe_prefill_range(
                x.ptr(),
                x_dt as i32,
                ps.plan_toff.ptr(),
                ps.plan_cnt.ptr(),
                ps.spair.ptr(),
                self.wg.ptr(),
                self.sg.ptr(),
                self.wu.ptr(),
                self.su.ptr(),
                self.wd.ptr(),
                self.sd.ptr(),
                ps.xs_g.ptr(),
                ps.xs_g.bytes(),
                ps.xs_u.ptr(),
                ps.xs_u.bytes(),
                ps.xd.ptr(),
                ps.xd.bytes(),
                ps.y_pairs.ptr(),
                rows as i32,
                self.dims.topk as i32,
                self.dims.hidden as i32,
                self.dims.inter as i32,
                self.e_lo as i32,
                self.e_local as i32,
                self.dims.limit,
                st.raw(),
            )
        };
        CudaError::check(rc)?;
        let rc = if self.e_lo == 0 && self.e_local == self.dims.experts {
            unsafe {
                crate::moe_prefill::ffi::gb_moe_pf_combine_f32(
                    ps.y_pairs.ptr(),
                    ps.pick.ptr(),
                    ps.wts_f32.ptr(),
                    shared.map_or(core::ptr::null(), |b| b.ptr() as *const core::ffi::c_void),
                    y_f32.ptr(),
                    rows as i32,
                    self.dims.topk as i32,
                    self.dims.hidden as i32,
                    self.dims.experts as i32,
                    st.raw(),
                )
            }
        } else {
            unsafe {
                ffi::gb_b300_fp8_moe_prefill_combine_range(
                    ps.y_pairs.ptr(),
                    ps.pick.ptr(),
                    ps.wts_f32.ptr(),
                    shared.map_or(core::ptr::null(), |b| b.ptr() as *const core::ffi::c_void),
                    y_f32.ptr(),
                    rows as i32,
                    self.dims.topk as i32,
                    self.dims.hidden as i32,
                    self.e_lo as i32,
                    self.e_local as i32,
                    st.raw(),
                )
            }
        };
        CudaError::check(rc)
    }
}

/// Prewarm FP8 CUDA modules and `cublasLt` heuristic caches on `st` so CUDA graph capture never triggers lazy init.
pub fn prewarm(st: &Stream) -> Result<(), CudaError> {
    let rc = unsafe { ffi::gb_b300_fp8_prewarm(st.raw()) };
    CudaError::check(rc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b300_fp8_prewarm_and_smoke() {
        if !is_discrete_sm10x() {
            return;
        }
        let st = Stream::new().unwrap();
        prewarm(&st).unwrap();
        st.sync().unwrap();
    }
}
