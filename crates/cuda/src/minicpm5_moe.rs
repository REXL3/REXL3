//! MiniCPM5-MoE's routed 160-expert MoE plus its ungated additive shared expert.
//!
//! Decode (`rows <= 64`) is the grouped EXL3 mma kernel of `csrc/minicpm5_moe.cu`: it consumes the router's pre-routed
//! `pick i32` and fp32 `wts` directly, groups up to eight rows per expert deterministically, computes unclamped
//! `silu(gate(x)) * up(x)`, runs down, and combines slots in strict slot order with `acc = fmaf(w, y, acc)` in fp32. The
//! shared expert is separate Exl3 linear work and is added once, ungated, after the routed slots.
//!
//! Prefill (`rows > 64`) reuses [`MoeExperts::run_prefill_f32_wts`], which already has fp32 routing weights, mixed-width
//! bands, unclamped SwiGLU (`limit <= 0`) and an additive fp32 shared input. [`ExpertLayer`] keeps one canonical copy of
//! every expert projection on device: the decode tables point at those buffers, and the prefill bank's pointer tables do too
//! (only its small stacked scale copies are extra).

use core::ffi::c_void;

use crate::exl3_linear::{Dtype, Exl3Weights};
use crate::fn_moe::{ktab_k2, ExpertTables};
use crate::moe::{MoeDims, MoeExperts, SharedExpert, SharedScratch};
use crate::moe_prefill::{PrefillScratch, SharedScratchBig};
use crate::rt::{CudaError, DevBuf, Stream};
use gb_exl3::Codebook;

pub const HIDDEN: usize = 2048;
pub const INTER: usize = 512;
pub const EXPERTS: usize = 160;
pub const TOP_K: usize = 16;
pub const ROUTE_SCALE: f32 = 3.66;
pub const MAX_DECODE_ROWS: usize = 64;
pub const MAX_PREFILL_ROWS: usize = crate::moe_prefill::MAX_ROWS;
/// The gate/up K-chunk count at H = 2048 (16 blocks of 128): the same count FrostMoE's MiniCPM-shape sweep selected.
pub const KC: usize = 4;

/// MiniCPM5's MoE shape: unclamped SwiGLU (`limit = 0`), fp32 routing weights, top 16 of 160.
pub const DIMS: MoeDims = MoeDims { hidden: HIDDEN, inter: INTER, experts: EXPERTS, topk: TOP_K, scale: ROUTE_SCALE, limit: 0.0 };

const INVALID: CudaError = CudaError(1);

fn need(b: &DevBuf, bytes: usize, what: &str) -> Result<(), CudaError> {
    if b.bytes() < bytes {
        eprintln!("{what}: buffer of {} bytes, the launch touches {bytes}", b.bytes());
        return Err(INVALID);
    }
    Ok(())
}

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_m5_moe_workspace_bytes(max_tokens: i32, topk: i32, h: i32, i: i32, kc: i32) -> usize;
        pub fn gb_m5_moe_decode(
            x: *const c_void,
            pick: *const c_void,
            wts: *const c_void,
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
            shared: *const c_void,
            out: *mut c_void,
            out_bf16: i32,
            t: i32,
            ne: i32,
            topk: i32,
            h: i32,
            i: i32,
            kc: i32,
            max_tokens: i32,
            ws: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// Element type of the combined decode output. Prefill is fp32-only (the prefill pipeline's combine writes fp32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutDtype {
    F32,
    BF16,
}

impl OutDtype {
    pub const fn size(self) -> usize {
        match self {
            OutDtype::F32 => 4,
            OutDtype::BF16 => 2,
        }
    }
    const fn code(self) -> i32 {
        match self {
            OutDtype::F32 => 0,
            OutDtype::BF16 => 1,
        }
    }
}

/// The three EXL3 projections of one routed expert. The weights are owned here, once; both decode and prefill reference them.
pub struct RoutedExpert {
    pub gate: Exl3Weights,
    pub up: Exl3Weights,
    pub down: Exl3Weights,
}

fn parts3(w: &Exl3Weights) -> Result<[*const c_void; 3], CudaError> {
    let b = w.buffers();
    if b.len() == 3 && b[0].0 == "trellis" && b[1].0 == "suh" && b[2].0 == "svh" {
        Ok([b[0].1.ptr(), b[1].1.ptr(), b[2].1.ptr()])
    } else {
        // MoE experts have no bias in MiniCPM5, and the grouped kernel has no bias input.
        Err(INVALID)
    }
}

/// One MoE layer's routed experts, the global pointer tables decode reads, and the prefill bank over the same device weights.
pub struct ExpertLayer {
    pub dims: MoeDims,
    pub experts: Vec<RoutedExpert>,
    pub prefill: MoeExperts,
    pub g_t: DevBuf,
    pub g_su: DevBuf,
    pub g_sv: DevBuf,
    pub u_t: DevBuf,
    pub u_su: DevBuf,
    pub u_sv: DevBuf,
    pub d_t: DevBuf,
    pub d_su: DevBuf,
    pub d_sv: DevBuf,
    pub ktab: DevBuf,
}

impl ExpertLayer {
    /// Build the layer from canonical resident weights. Every projection must be a bias-free `mul1` EXL3 linear of whole-bit
    /// width `1..=8`; gate and up of an expert share one width, down may differ. Mixed widths across experts are supported.
    pub fn new(experts: Vec<RoutedExpert>, dims: MoeDims) -> Result<Self, CudaError> {
        if experts.len() != dims.experts
            || dims.experts == 0
            || dims.experts > 512
            || dims.topk == 0
            || dims.topk > 16
            || dims.hidden % 128 != 0
            || dims.inter % 128 != 0
        {
            return Err(INVALID);
        }
        for e in &experts {
            let (g, u, d) = (&e.gate, &e.up, &e.down);
            let ok = g.k == dims.hidden
                && g.n == dims.inter
                && u.k == dims.hidden
                && u.n == dims.inter
                && d.k == dims.inter
                && d.n == dims.hidden
                && g.bits == u.bits
                && (1..=8).contains(&g.bits)
                && (1..=8).contains(&d.bits)
                && g.k2 % 2 == 0
                && u.k2 % 2 == 0
                && d.k2 % 2 == 0
                && g.codebook == Codebook::Mul1
                && u.codebook == Codebook::Mul1
                && d.codebook == Codebook::Mul1;
            if !ok {
                return Err(INVALID);
            }
            parts3(g)?;
            parts3(u)?;
            parts3(d)?;
        }
        let gate: Vec<&Exl3Weights> = experts.iter().map(|e| &e.gate).collect();
        let up: Vec<&Exl3Weights> = experts.iter().map(|e| &e.up).collect();
        let down: Vec<&Exl3Weights> = experts.iter().map(|e| &e.down).collect();
        let prefill = MoeExperts::from_exl3(&gate, &up, &down, dims)?;

        let mut gt = Vec::with_capacity(dims.experts);
        let mut gsu = Vec::with_capacity(dims.experts);
        let mut gsv = Vec::with_capacity(dims.experts);
        let mut ut = Vec::with_capacity(dims.experts);
        let mut usu = Vec::with_capacity(dims.experts);
        let mut usv = Vec::with_capacity(dims.experts);
        let mut dt = Vec::with_capacity(dims.experts);
        let mut dsu = Vec::with_capacity(dims.experts);
        let mut dsv = Vec::with_capacity(dims.experts);
        let mut kt = Vec::with_capacity(dims.experts * 3);
        for e in &experts {
            let [g0, g1, g2] = parts3(&e.gate)?;
            let [u0, u1, u2] = parts3(&e.up)?;
            let [d0, d1, d2] = parts3(&e.down)?;
            gt.push(g0 as u64);
            gsu.push(g1 as u64);
            gsv.push(g2 as u64);
            ut.push(u0 as u64);
            usu.push(u1 as u64);
            usv.push(u2 as u64);
            dt.push(d0 as u64);
            dsu.push(d1 as u64);
            dsv.push(d2 as u64);
            kt.push(ktab_k2(e.gate.bits));
            kt.push(ktab_k2(e.up.bits));
            kt.push(ktab_k2(e.down.bits));
        }
        Ok(Self {
            dims,
            experts,
            prefill,
            g_t: DevBuf::from_slice(&gt)?,
            g_su: DevBuf::from_slice(&gsu)?,
            g_sv: DevBuf::from_slice(&gsv)?,
            u_t: DevBuf::from_slice(&ut)?,
            u_su: DevBuf::from_slice(&usu)?,
            u_sv: DevBuf::from_slice(&usv)?,
            d_t: DevBuf::from_slice(&dt)?,
            d_su: DevBuf::from_slice(&dsu)?,
            d_sv: DevBuf::from_slice(&dsv)?,
            ktab: DevBuf::from_slice(&kt)?,
        })
    }

    pub fn tables(&self) -> ExpertTables<'_> {
        ExpertTables {
            g_t: &self.g_t,
            g_su: &self.g_su,
            g_sv: &self.g_sv,
            u_t: &self.u_t,
            u_su: &self.u_su,
            u_sv: &self.u_sv,
            d_t: &self.d_t,
            d_su: &self.d_su,
            d_sv: &self.d_sv,
            ktab: &self.ktab,
        }
    }

    /// True when every projection of every expert has the same whole-bit width (the uniform-layer fast case).
    pub fn uniform_bits(&self) -> Option<usize> {
        let first = self.experts.first()?;
        let bits = first.gate.bits;
        (bits == first.down.bits && self.experts.iter().all(|e| e.gate.bits == bits && e.up.bits == bits && e.down.bits == bits))
            .then_some(bits)
    }

    /// Device bytes this layer adds around its canonical expert weights: the decode pointer/bit tables plus the prefill
    /// bank's pointer tables, band-local expert remaps and stacked scale copies. The canonical trellis/scale payloads are
    /// owned by `experts` and are not counted here.
    pub fn auxiliary_bytes(&self) -> usize {
        let decode = self.g_t.bytes()
            + self.g_su.bytes()
            + self.g_sv.bytes()
            + self.u_t.bytes()
            + self.u_su.bytes()
            + self.u_sv.bytes()
            + self.d_t.bytes()
            + self.d_su.bytes()
            + self.d_sv.bytes()
            + self.ktab.bytes();
        let band_bytes = |b: &crate::moe::MoeBand| {
            b.local_of.bytes()
                + b.gate_ptrs.bytes()
                + b.up_ptrs.bytes()
                + b.down_ptrs.bytes()
                + b.suh_g.bytes()
                + b.suh_u.bytes()
                + b.svh_g.bytes()
                + b.svh_u.bytes()
                + b.suh_d.bytes()
                + b.svh_d.bytes()
        };
        let prefill = if self.prefill.bands.len() == 1 {
            // Uniform layers keep the owning buffers in the legacy top-level fields; the band holds views of them.
            self.prefill.bands[0].local_of.bytes()
                + self.prefill.gate_ptrs.bytes()
                + self.prefill.up_ptrs.bytes()
                + self.prefill.down_ptrs.bytes()
                + self.prefill.suh_g.bytes()
                + self.prefill.suh_u.bytes()
                + self.prefill.svh_g.bytes()
                + self.prefill.svh_u.bytes()
                + self.prefill.suh_d.bytes()
                + self.prefill.svh_d.bytes()
        } else {
            // Mixed-width bands own their tables and stacks; the legacy top-level fields are only views of band 0.
            self.prefill.bands.iter().map(band_bytes).sum()
        };
        decode + prefill
    }
}

/// The three canonical linears inside a shared expert. They are crate-private fields so no family can mutate them by
/// mistake; MiniCPM5's loader needs them only for closed-world accounting and boot shape gates.
pub fn shared_expert_linears(shared: &SharedExpert) -> (&Exl3Weights, &Exl3Weights, &Exl3Weights) {
    (&shared.gate, &shared.up, &shared.down)
}

fn al256(v: usize) -> usize {
    (v + 255) & !255
}

/// Host mirror of the decode workspace layout. Kept pure Rust so scratch sizing is also meaningful in a stub build.
pub fn decode_workspace_bytes_for(max_rows: usize, topk: usize, hidden: usize, inter: usize, kc: usize) -> usize {
    if max_rows == 0 || topk == 0 || hidden % 128 != 0 || inter % 128 != 0 || kc == 0 || (hidden / 128) % kc != 0 {
        return 0;
    }
    let emax = max_rows * topk;
    let route = (4 + 6 * emax) * 4;
    al256(route)
        + al256(emax * 2 * kc * inter * 4)
        + al256(emax * inter * 2)
        + al256(emax * (inter / 128) * hidden * 4)
        + al256(emax * hidden * 4)
        + al256(emax * (inter / 128) * 4)
        + al256(emax * (hidden / 128) * 4)
        + al256((hidden / 128) * 4)
}

/// Decode-window scratch. The workspace is zeroed once at allocation, as the completion-counter contract requires.
pub struct DecodeScratch {
    pub max_rows: usize,
    pub kc: usize,
    pub ws: DevBuf,
    pub shared: SharedScratch,
    /// The ungated shared expert's fp32 output of the current call.
    pub shared_out: DevBuf,
}

impl DecodeScratch {
    pub fn new(dims: &MoeDims, max_rows: usize, shared_expert: &SharedExpert, kc: usize) -> Result<Self, CudaError> {
        if max_rows == 0
            || max_rows > MAX_DECODE_ROWS
            || shared_expert.hidden != dims.hidden
            || shared_expert.inter != dims.inter
            || kc == 0
            || (dims.hidden / 128) % kc != 0
        {
            return Err(INVALID);
        }
        let bytes = decode_workspace_bytes_for(max_rows, dims.topk, dims.hidden, dims.inter, kc);
        if bytes == 0 {
            return Err(INVALID);
        }
        Ok(Self {
            max_rows,
            kc,
            ws: DevBuf::zeroed(bytes)?,
            shared: SharedScratch::new(shared_expert, max_rows)?,
            shared_out: DevBuf::zeroed(max_rows * dims.hidden * 4)?,
        })
    }

    pub fn bytes(&self) -> usize {
        self.ws.bytes() + self.shared.bytes() + self.shared_out.bytes()
    }

    pub fn bytes_for(dims: &MoeDims, max_rows: usize, kc: usize) -> Result<usize, CudaError> {
        if max_rows == 0 || max_rows > MAX_DECODE_ROWS || kc == 0 {
            return Err(INVALID);
        }
        Ok(decode_workspace_bytes_for(max_rows, dims.topk, dims.hidden, dims.inter, kc)
            + SharedScratch::bytes_for(dims.hidden, dims.inter, max_rows)
            + max_rows * dims.hidden * 4)
    }
}

/// Prefill scratch: the grouped prefill pipeline plus the row-invariant big shared-expert scratch.
pub struct MoePrefillScratch {
    pub max_rows: usize,
    pub experts: PrefillScratch,
    pub shared: SharedScratchBig,
    /// The ungated shared expert's fp32 output of the current call.
    pub shared_out: DevBuf,
}

impl MoePrefillScratch {
    pub fn new(dims: &MoeDims, max_rows: usize, shared_expert: &SharedExpert) -> Result<Self, CudaError> {
        if max_rows == 0
            || max_rows > MAX_PREFILL_ROWS
            || shared_expert.hidden != dims.hidden
            || shared_expert.inter != dims.inter
        {
            return Err(INVALID);
        }
        let mut experts = PrefillScratch::new(dims, max_rows)?;
        experts.use_parallel_plan(true);
        Ok(Self {
            max_rows,
            experts,
            shared: SharedScratchBig::new(shared_expert, max_rows)?,
            shared_out: DevBuf::zeroed(max_rows * dims.hidden * 4)?,
        })
    }

    pub fn bytes(&self) -> usize {
        self.experts.bytes() + self.shared.bytes() + self.shared_out.bytes()
    }

    pub fn bytes_for(dims: &MoeDims, max_rows: usize) -> Result<usize, CudaError> {
        if max_rows == 0 || max_rows > MAX_PREFILL_ROWS {
            return Err(INVALID);
        }
        Ok(PrefillScratch::bytes_for(dims, max_rows)?
            + SharedScratchBig::bytes_for(dims.hidden, dims.inter, max_rows)
            + max_rows * dims.hidden * 4)
    }
}

/// The CUDA-side workspace size, checked against the pure-Rust layout mirror by the GPU tests.
pub fn workspace_bytes(max_rows: usize, topk: usize, hidden: usize, inter: usize, kc: usize) -> usize {
    unsafe { ffi::gb_m5_moe_workspace_bytes(max_rows as i32, topk as i32, hidden as i32, inter as i32, kc as i32) }
}

/// Decode the routed experts only (1..=64 rows), combine with fp32 weights and an optional fp32 shared-expert output.
/// `x` is bf16 `[rows, hidden]`; `pick` i32 and `wts` fp32 are `[rows * topk]` in slot order. Asynchronous on `st`.
#[allow(clippy::too_many_arguments)]
pub fn decode_routed(
    layer: &ExpertLayer,
    x: &DevBuf,
    rows: usize,
    pick: &DevBuf,
    wts: &DevBuf,
    shared: Option<&DevBuf>,
    out: &mut DevBuf,
    out_dtype: OutDtype,
    s: &mut DecodeScratch,
    st: &Stream,
) -> Result<(), CudaError> {
    let sp = if let Some(sh) = shared {
        need(sh, rows * layer.dims.hidden * 4, "m5 moe decode shared")?;
        sh.ptr() as *const c_void
    } else {
        core::ptr::null()
    };
    decode_routed_ptr(layer, x, rows, pick, wts, sp, out, out_dtype, s, st)
}

#[allow(clippy::too_many_arguments)]
fn decode_routed_ptr(
    layer: &ExpertLayer,
    x: &DevBuf,
    rows: usize,
    pick: &DevBuf,
    wts: &DevBuf,
    shared: *const c_void,
    out: &mut DevBuf,
    out_dtype: OutDtype,
    s: &mut DecodeScratch,
    st: &Stream,
) -> Result<(), CudaError> {
    let d = layer.dims;
    if rows == 0 || rows > MAX_DECODE_ROWS || rows > s.max_rows || s.kc == 0 || (d.hidden / 128) % s.kc != 0 {
        return Err(INVALID);
    }
    let p = rows * d.topk;
    need(x, rows * d.hidden * 2, "m5 moe decode x")?;
    need(pick, p * 4, "m5 moe decode pick")?;
    need(wts, p * 4, "m5 moe decode wts")?;
    need(out, rows * d.hidden * out_dtype.size(), "m5 moe decode out")?;
    need(&s.ws, decode_workspace_bytes_for(s.max_rows, d.topk, d.hidden, d.inter, s.kc), "m5 moe decode workspace")?;
    let [gt, gsu, gsv, ut, usu, usv, dt, dsu, dsv] = layer.tables().ptrs();
    unsafe {
        CudaError::check(ffi::gb_m5_moe_decode(
            x.ptr(),
            pick.ptr(),
            wts.ptr(),
            gt,
            gsu,
            gsv,
            ut,
            usu,
            usv,
            dt,
            dsu,
            dsv,
            layer.ktab.ptr() as *const i32,
            shared,
            out.ptr(),
            out_dtype.code(),
            rows as i32,
            d.experts as i32,
            d.topk as i32,
            d.hidden as i32,
            d.inter as i32,
            s.kc as i32,
            s.max_rows as i32,
            s.ws.ptr(),
            st.raw(),
        ))
    }
}

/// Decode a complete MiniCPM5 MoE layer: the ungated shared expert first into scratch, then the pre-routed experts and
/// strict-fp32 slot combine. `x` is bf16. Asynchronous on `st`.
#[allow(clippy::too_many_arguments)]
pub fn decode(
    layer: &ExpertLayer,
    shared_expert: Option<&SharedExpert>,
    x: &DevBuf,
    rows: usize,
    pick: &DevBuf,
    wts: &DevBuf,
    out: &mut DevBuf,
    out_dtype: OutDtype,
    s: &mut DecodeScratch,
    st: &Stream,
) -> Result<(), CudaError> {
    let d = layer.dims;
    if rows == 0 || rows > s.max_rows {
        return Err(INVALID);
    }
    let shared_ptr = if let Some(sh) = shared_expert {
        if sh.hidden != d.hidden || sh.inter != d.inter || sh.limit > 0.0 {
            return Err(INVALID);
        }
        sh.forward(x, Dtype::BF16, rows, &mut s.shared_out, &mut s.shared, st)?;
        s.shared_out.ptr() as *const c_void
    } else {
        core::ptr::null()
    };
    decode_routed_ptr(layer, x, rows, pick, wts, shared_ptr, out, out_dtype, s, st)
}

/// Run the grouped prefill through the ring-fed single-expert slices when this bank and scratch support them. The ring
/// path keeps the per-item kernels' arithmetic order; every unsupported shape keeps the previous generic schedule.
#[allow(clippy::too_many_arguments)]
fn run_prefill_bank(
    bank: &MoeExperts,
    x: &DevBuf,
    x_dtype: Dtype,
    rows: usize,
    shared: Option<&DevBuf>,
    out: &mut DevBuf,
    s: &mut PrefillScratch,
    st: &Stream,
) -> Result<(), CudaError> {
    if bank.ring_prefill(s) {
        bank.run_prefill_ring_f32_wts(x, x_dtype, rows, shared, out, s, st)
    } else {
        bank.run_prefill_f32_wts(x, x_dtype, rows, shared, out, s, st)
    }
}

/// Prefill the routed experts through the existing row-invariant grouped prefill path. `pick` i32 and `wts` fp32 are
/// copied into the prefill scratch in stream order; `shared` is fp32 `[rows, hidden]` when present. Output is fp32.
#[allow(clippy::too_many_arguments)]
pub fn prefill_routed(
    layer: &ExpertLayer,
    x: &DevBuf,
    x_dtype: Dtype,
    rows: usize,
    pick: &DevBuf,
    wts: &DevBuf,
    shared: Option<&DevBuf>,
    out: &mut DevBuf,
    s: &mut MoePrefillScratch,
    st: &Stream,
) -> Result<(), CudaError> {
    let d = layer.dims;
    if rows == 0 || rows > s.max_rows || !s.experts.fits(&d) {
        return Err(INVALID);
    }
    let p = rows * d.topk;
    need(x, rows * d.hidden * x_dtype.size(), "m5 moe prefill x")?;
    need(pick, p * 4, "m5 moe prefill pick")?;
    need(wts, p * 4, "m5 moe prefill wts")?;
    need(out, rows * d.hidden * 4, "m5 moe prefill out")?;
    if let Some(sh) = shared {
        need(sh, rows * d.hidden * 4, "m5 moe prefill shared")?;
    }
    s.experts.pick.copy_range_from(0, pick, 0, p * 4, st)?;
    s.experts.wts_f32.copy_range_from(0, wts, 0, p * 4, st)?;
    run_prefill_bank(&layer.prefill, x, x_dtype, rows, shared, out, &mut s.experts, st)
}

/// Prefill a complete MiniCPM5 MoE layer, including the ungated shared expert. Output is fp32. Row-invariant for every
/// chunking of the same rows because both the expert prefill and `SharedExpert::forward_big` are row-invariant.
#[allow(clippy::too_many_arguments)]
pub fn prefill(
    layer: &ExpertLayer,
    shared_expert: Option<&SharedExpert>,
    x: &DevBuf,
    x_dtype: Dtype,
    rows: usize,
    pick: &DevBuf,
    wts: &DevBuf,
    out: &mut DevBuf,
    s: &mut MoePrefillScratch,
    st: &Stream,
) -> Result<(), CudaError> {
    let d = layer.dims;
    if rows == 0 || rows > s.max_rows {
        return Err(INVALID);
    }
    if let Some(sh) = shared_expert {
        if sh.hidden != d.hidden || sh.inter != d.inter || sh.limit > 0.0 {
            return Err(INVALID);
        }
        sh.forward_big(x, x_dtype, rows, &mut s.shared_out, &mut s.shared, st)?;
        s.experts.pick.copy_range_from(0, pick, 0, rows * d.topk * 4, st)?;
        s.experts.wts_f32.copy_range_from(0, wts, 0, rows * d.topk * 4, st)?;
        run_prefill_bank(&layer.prefill, x, x_dtype, rows, Some(&s.shared_out), out, &mut s.experts, st)
    } else {
        prefill_routed(layer, x, x_dtype, rows, pick, wts, None, out, s, st)
    }
}

/// Dispatch used by the serial forward: grouped decode for `rows <= 64`, prefill above that. Output is fp32.
#[allow(clippy::too_many_arguments)]
pub fn forward(
    layer: &ExpertLayer,
    shared_expert: Option<&SharedExpert>,
    x: &DevBuf,
    x_dtype: Dtype,
    rows: usize,
    pick: &DevBuf,
    wts: &DevBuf,
    out: &mut DevBuf,
    decode_scratch: &mut DecodeScratch,
    prefill_scratch: &mut MoePrefillScratch,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows <= MAX_DECODE_ROWS {
        decode(layer, shared_expert, x, rows, pick, wts, out, OutDtype::F32, decode_scratch, st)
    } else {
        prefill(layer, shared_expert, x, x_dtype, rows, pick, wts, out, prefill_scratch, st)
    }
}

/// Host mirror of the fp32 combine, used by stub tests and as a small exact reference. `y` here is in ordinary
/// `[row * topk + slot]` pair order (unlike the grouped device workspace); arithmetic is in the same slot order as the
/// kernel, invalid picks are dropped, and the shared row is copied when every valid routed weight is zero.
#[allow(clippy::too_many_arguments)]
pub fn combine_host(
    y: &[f32],
    pick: &[i32],
    wts: &[f32],
    shared: Option<&[f32]>,
    rows: usize,
    topk: usize,
    hidden: usize,
    experts: usize,
) -> Vec<f32> {
    assert_eq!(y.len(), rows * topk * hidden);
    assert_eq!(pick.len(), rows * topk);
    assert_eq!(wts.len(), rows * topk);
    if let Some(sh) = shared {
        assert_eq!(sh.len(), rows * hidden);
    }
    let mut out = vec![0.0f32; rows * hidden];
    for row in 0..rows {
        for col in 0..hidden {
            let mut acc = 0.0f32;
            let mut nonzero = false;
            for slot in 0..topk {
                let p = row * topk + slot;
                let e = pick[p];
                if e < 0 || e as usize >= experts {
                    continue;
                }
                let w = wts[p];
                acc = w.mul_add(y[p * hidden + col], acc);
                nonzero |= w != 0.0;
            }
            out[row * hidden + col] = match shared {
                Some(sh) if !nonzero => sh[row * hidden + col],
                Some(sh) => acc + sh[row * hidden + col],
                None => acc,
            };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minicpm5_moe_dims_are_the_model_shape() {
        assert_eq!((DIMS.hidden, DIMS.inter, DIMS.experts, DIMS.topk), (2048, 512, 160, 16));
        assert_eq!(DIMS.scale, 3.66);
        assert_eq!(DIMS.limit, 0.0);
        assert_eq!((MAX_DECODE_ROWS, MAX_PREFILL_ROWS, KC), (64, 4096, 4));
    }

    #[test]
    fn minicpm5_moe_decode_workspace_layout_is_the_cuda_formula() {
        // 64 rows x top-16 is the full 1,024-entry capacity. The aligned pieces are the layout in minicpm5_moe.cu.
        let got = decode_workspace_bytes_for(64, 16, 2048, 512, 4);
        let emax = 64 * 16;
        let want = al256((4 + 6 * emax) * 4)
            + al256(emax * 2 * 4 * 512 * 4)
            + al256(emax * 512 * 2)
            + al256(emax * 4 * 2048 * 4)
            + al256(emax * 2048 * 4)
            + al256(emax * 4 * 4)
            + al256(emax * 16 * 4)
            + al256(16 * 4);
        assert_eq!(got, want);
        assert!(got > 50 * 1024 * 1024, "the fp32 split partials dominate the decode workspace: {got}");
        assert_eq!(decode_workspace_bytes_for(0, 16, 2048, 512, 4), 0);
    }

    #[test]
    fn minicpm5_moe_combine_host_slot_order_invalid_picks_and_shared_boundary() {
        let rows = 1;
        let topk = 3;
        let hidden = 2;
        let experts = 8;
        let y = vec![
            1.0, 2.0, // slot 0
            10.0, 20.0, // slot 1
            100.0, 200.0, // slot 2
        ];
        let pick = vec![2, -1, 5];
        let wts = vec![0.5, 1.0, 0.25];
        let got = combine_host(&y, &pick, &wts, None, rows, topk, hidden, experts);
        assert_eq!(got, vec![25.5, 51.0]);
        let shared = vec![-0.0, 7.0];
        let got = combine_host(&y, &pick, &wts, Some(&shared), rows, topk, hidden, experts);
        assert_eq!(got, vec![25.5, 58.0]);
        // Every valid routed weight zero: the shared row is copied bit-for-bit, including signed zero.
        let zero_w = vec![0.0, 0.0, 0.0];
        let got = combine_host(&y, &pick, &zero_w, Some(&shared), rows, topk, hidden, experts);
        assert_eq!(got[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(got[1].to_bits(), 7.0f32.to_bits());
    }

    #[test]
    fn minicpm5_moe_combine_host_accumulates_in_strict_slot_order() {
        let big = 1.0e20f32;
        let small = 1.0f32;
        let y = vec![big, small, -big];
        let pick = vec![0, 1, 2];
        let wts = vec![1.0, 1.0, 1.0];
        let got = combine_host(&y, &pick, &wts, None, 1, 3, 1, 4);
        assert_eq!(got, vec![0.0], "strict left-to-right fmaf chain loses the middle small term");
    }

    #[test]
    fn minicpm5_moe_output_dtype_sizes() {
        assert_eq!(OutDtype::F32.size(), 4);
        assert_eq!(OutDtype::BF16.size(), 2);
    }
}
