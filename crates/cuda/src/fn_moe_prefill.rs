//! Qwen3.8-Flash-Next prefill: the routed experts of [`crate::moe_prefill`] with the two grouped GEMMs replaced by ring-fed,
//! column-owning kernels (`csrc/fn_moe_prefill.cu`): one launch each over slices of up to 16 tiles of one expert, a cp.async ring
//! streaming the A rows and the raw trellis tiles, every warp decoding only its own column tiles. The sums keep the per-item kernels'
//! K order (per K split of the decode plan four chains added in order, the splits added in order), so the output equals [`MoeExperts::run_prefill_f32_wts`] bit for bit
//! (`tests/fn_moe_prefill.rs` on synthetic layers; on the pack, the family's
//! `real_pack_ring_fed_expert_gemms_equal_the_per_item_launches_on_every_layer`). The plan and the combine are the grouped path's
//! launches; the rotation is `csrc/glm_p2_moe.cu`'s (the same values, stored row-major).
//!
//! One node only: a rank of a group keeps the per-item launches (`crate::moe_owned`), as does any bank this does not take
//! ([`MoeExperts::ring_prefill`] is false: mixed widths, a codebook other than Mul1, the single-block plan).
//!
//! Single-chain BM = 128 path (`chain` != 0): for Hy4.1's routed experts (hidden and expert width both 1536, chunks of at
//! least 9 rows) the kernels run one continuous K chain per output (`MT = 8`, `ST = 2`, `TPW = 2`: one accumulator only, no
//! `tot`/`spl`, no local-memory spills) over slices of up to 16 tiles (two 8-tile groups, weights L2-hot). Every row's K chain
//! is the same ascending order whatever the chunk width, so outputs stay row- and chunk-invariant. Other shapes keep the exact
//! split/fold kernels that reproduce [`MoeExperts::run_prefill_f32_wts`] bit for bit.

use crate::exl3_linear::Dtype;
use crate::moe::MoeExperts;
use crate::moe_prefill::{ffi as pf, item_cap, padded_rows, PrefillScratch};
use crate::rt::{CudaError, DevBuf, Stream};
use core::ffi::c_void;

#[allow(non_snake_case)]
mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_fn_pf_supported(
            hidden: i32,
            inter: i32,
            bits_gu: i32,
            bits_d: i32,
            codebook: i32,
            sk_gu: i32,
            wk_gu: i32,
            sk_d: i32,
            wk_d: i32,
        ) -> i32;
        // csrc/glm_p2_moe.cu's rotation: rot_in's values, stored row-major
        pub fn gb_glm_p2m_rotate(
            x: *const c_void,
            x_dtype: i32,
            pick: *const c_void,
            spair: *const c_void,
            nitems: *const c_void,
            suh0: *const c_void,
            suh1: *const c_void,
            a0: *mut c_void,
            a1: *mut c_void,
            rows: i32,
            topk: i32,
            k: i32,
            e: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_fn_pf_slice_entries(sorted_rows: i64, e: i32, chain: i32) -> i64;
        pub fn gb_fn_pf_slices(
            toff: *const c_void,
            cnt: *const c_void,
            slices: *mut c_void,
            e: i32,
            chain: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_fn_pf_gateup(
            a0: *const c_void,
            a1: *const c_void,
            tg: *const c_void,
            tu: *const c_void,
            slices: *const c_void,
            svh_g: *const c_void,
            svh_u: *const c_void,
            suh_d: *const c_void,
            ad: *mut c_void,
            k: i32,
            n: i32,
            bits: i32,
            codebook: i32,
            sk: i32,
            wk: i32,
            e: i32,
            sorted_rows: i64,
            limit: f32,
            chain: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_fn_pf_down(
            ad: *const c_void,
            td: *const c_void,
            slices: *const c_void,
            svh_d: *const c_void,
            spair: *const c_void,
            y: *mut c_void,
            k: i32,
            n: i32,
            bits: i32,
            codebook: i32,
            sk: i32,
            wk: i32,
            e: i32,
            sorted_rows: i64,
            chain: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_b300_moe_pf_tcgen05(
            x: *const c_void,
            x_dtype: i32,
            toff: *const c_void,
            cnt: *const c_void,
            spair: *const c_void,
            tg: *const c_void,
            tu: *const c_void,
            td: *const c_void,
            suh_g: *const c_void,
            suh_u: *const c_void,
            svh_g: *const c_void,
            svh_u: *const c_void,
            suh_d: *const c_void,
            svh_d: *const c_void,
            xs_g_ws: *mut c_void,
            xs_g_bytes: usize,
            xs_u_ws: *mut c_void,
            xs_u_bytes: usize,
            xd_ws: *mut c_void,
            xd_bytes: usize,
            y: *mut c_void,
            rows: i32,
            topk: i32,
            k: i32,
            n: i32,
            bits_gu: i32,
            bits_d: i32,
            codebook: i32,
            e: i32,
            limit: f32,
            stream: *mut c_void,
        ) -> i32;
    }
}

const INVALID: CudaError = CudaError(1);

fn check(rc: i32) -> Result<(), CudaError> {
    CudaError::check(rc)
}

fn codebook_code(cb: gb_exl3::Codebook) -> i32 {
    match cb {
        gb_exl3::Codebook::Inst3 => 0,
        gb_exl3::Codebook::Mcg => 1,
        gb_exl3::Codebook::Mul1 => 2,
    }
}

impl MoeExperts {
    /// Whether [`MoeExperts::run_prefill_ring_f32_wts`] takes this bank with scratch `s`: every expert held, gate and up fused,
    /// every width band (one for a uniform layer, one per (bits_gu, bits_d, codebook) triple for a mixed-width layer) at a
    /// width (2 to 8 bits), codebook (Mul1) and decode plan (four warps at each of up to 8 K splits) the ring-fed kernels
    /// reproduce, and the parallel plan (whose per-expert offsets and counts the slice list is built from).
    pub fn ring_prefill(&self, s: &PrefillScratch) -> bool {
        let d = self.dims;
        if !self.holds_every_expert() || !self.fused_gate_up() || !s.parallel_plan() || self.bands.is_empty() {
            return false;
        }
        self.bands.iter().all(|b| {
            let n = b.members.len();
            if n == 0 || n > d.experts {
                return false;
            }
            // the slice list lives in the plan's item buffer; each band's plan uses its own expert count n. The legacy
            // capacity is the larger of the two slice caps, so it bounds the single-chain list as well (it is checked with
            // chain = 0; the run picks the chain flag per chunk and never needs more entries than this).
            let entries =
                unsafe { ffi::gb_fn_pf_slice_entries(padded_rows(s.max_rows * d.topk, n) as i64, n as i32, 0) } as usize;
            entries * 16 <= s.items.bytes()
                && unsafe {
                    ffi::gb_fn_pf_supported(
                        d.hidden as i32,
                        d.inter as i32,
                        b.bits_gu as i32,
                        b.bits_d as i32,
                        codebook_code(b.codebook),
                        b.plan_gu.0 as i32,
                        b.plan_gu.1 as i32,
                        b.plan_d.0 as i32,
                        b.plan_d.1 as i32,
                    ) == 1
                }
        })
    }

    /// [`MoeExperts::run_prefill_f32_wts`] with the two grouped GEMMs ring-fed: the same plan and combine launches around them,
    /// the same bits in `out` and `s.y_pairs`. Refused (`INVALID`) unless [`MoeExperts::ring_prefill`]. Uses the scratch's own
    /// buffers at their sizes (`xs_g`, `xs_u`, `xd` hold row-major rows; `items` the slice list), so it adds no memory.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill_ring_f32_wts(
        &self,
        x: &DevBuf,
        x_dtype: Dtype,
        rows: usize,
        shared: Option<&DevBuf>,
        out: &mut DevBuf,
        s: &mut PrefillScratch,
        st: &Stream,
    ) -> Result<(), CudaError> {
        self.run_prefill_ring_f32_wts_marked(x, x_dtype, rows, shared, out, s, st, &mut |_| Ok(()))
    }

    /// [`MoeExperts::run_prefill_ring_f32_wts`] calling `mark(stage)` after each launch (profiling).
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill_ring_f32_wts_marked(
        &self,
        x: &DevBuf,
        x_dtype: Dtype,
        rows: usize,
        shared: Option<&DevBuf>,
        out: &mut DevBuf,
        s: &mut PrefillScratch,
        st: &Stream,
        mark: &mut dyn FnMut(&'static str) -> Result<(), CudaError>,
    ) -> Result<(), CudaError> {
        let d = self.dims;
        if rows == 0
            || !self.ring_prefill(s)
            || rows > s.max_rows
            || !s.fits(&d)
            || x.bytes() < rows * d.hidden * x_dtype.size()
            || out.bytes() < rows * d.hidden * 4
            || shared.is_some_and(|b| b.bytes() < rows * d.hidden * 4)
            || s.wts_f32.bytes() < rows * d.topk * 4
        {
            return Err(INVALID);
        }
        let (hidden, inter, experts, topk) = (d.hidden as i32, d.inter as i32, d.experts as i32, d.topk as i32);
        // Single-chain path for Hy4.1's routed experts (1536 -> 1536 both GEMMs): one continuous K chain per output, 16-tile
        // slices (two 8-tile groups), no `tot`/`spl`. From 9 rows up so every chunk tail uses the same chain (chunk-invariant);
        // decode/verify (rows <= 8) keeps the exact split/fold kernels.
        let chain = i32::from(d.hidden == 1536 && d.inter == 1536 && rows >= 9);
        if self.bands.len() > 1 {
            // Mixed widths: each band runs the unchanged ring-fed kernels on its own local picks, tables and stacks, just
            // as `run_prefill_f32_wts` loops its bands. One band at a time, end to end: the per-band plan/rotate buffers
            // are reused because a band's down runs before the next band's gateup overwrites them; the final combine
            // (global picks, slot order) reads the global y_pairs slots, disjoint per band.
            let p = rows * d.topk;
            return unsafe {
                for b in &self.bands {
                    let n = b.members.len();
                    let (sk_gu, wk_gu) = b.plan_gu;
                    let (sk_d, wk_d) = b.plan_d;
                    let cb = codebook_code(b.codebook);
                    let row_cap = item_cap(p, n);
                    let sorted = padded_rows(p, n) as i64;
                    check(crate::moe_owned::ffi::gb_moe_own_remap(
                        s.pick.ptr(),
                        b.local_of.ptr(),
                        s.pick_local.ptr(),
                        core::ptr::null_mut(),
                        p as i32,
                        hidden,
                        experts,
                        st.raw(),
                    ))?;
                    let pl = s.pick_local.ptr();
                    s.run_plan_cap(pl, rows, n as i32, row_cap, st)?;
                    mark("plan")?;
                    check(ffi::gb_glm_p2m_rotate(
                        x.ptr(),
                        x_dtype as i32,
                        pl,
                        s.spair.ptr(),
                        s.nitems.ptr(),
                        b.suh_g.ptr(),
                        b.suh_u.ptr(),
                        s.xs_g.ptr(),
                        s.xs_u.ptr(),
                        rows as i32,
                        topk,
                        hidden,
                        n as i32,
                        st.raw(),
                    ))?;
                    mark("rot_in")?;
                    check(ffi::gb_fn_pf_slices(s.plan_toff.ptr(), s.plan_cnt.ptr(), s.items.ptr(), n as i32, chain, st.raw()))?;
                    check(ffi::gb_fn_pf_gateup(
                        s.xs_g.ptr(),
                        s.xs_u.ptr(),
                        b.gate_ptrs.ptr(),
                        b.up_ptrs.ptr(),
                        s.items.ptr(),
                        b.svh_g.ptr(),
                        b.svh_u.ptr(),
                        b.suh_d.ptr(),
                        s.xd.ptr(),
                        hidden,
                        inter,
                        b.bits_gu as i32,
                        cb,
                        sk_gu as i32,
                        wk_gu as i32,
                        n as i32,
                        sorted,
                        d.limit,
                        chain,
                        st.raw(),
                    ))?;
                    mark("gate_up")?;
                    check(ffi::gb_fn_pf_down(
                        s.xd.ptr(),
                        b.down_ptrs.ptr(),
                        s.items.ptr(),
                        b.svh_d.ptr(),
                        s.spair.ptr(),
                        s.y_pairs.ptr(),
                        inter,
                        hidden,
                        b.bits_d as i32,
                        cb,
                        sk_d as i32,
                        wk_d as i32,
                        n as i32,
                        sorted,
                        chain,
                        st.raw(),
                    ))?;
                    mark("down")?;
                }
                check(pf::gb_moe_pf_combine_f32(
                    s.y_pairs.ptr(),
                    s.pick.ptr(),
                    s.wts_f32.ptr() as *const c_void,
                    shared.map_or(core::ptr::null(), |b| b.ptr() as *const c_void),
                    out.ptr(),
                    rows as i32,
                    topk,
                    hidden,
                    experts,
                    st.raw(),
                ))?;
                mark("combine")
            };
        }
        let (sk_gu, wk_gu) = self.plan_gu;
        let (sk_d, wk_d) = self.plan_d;
        let cb = codebook_code(self.codebook);
        let sorted = padded_rows(rows * d.topk, d.experts) as i64;
        unsafe {
            s.run_plan(s.pick.ptr(), rows, experts, st)?;
            mark("plan")?;
            // B300 (sm_10x) fast path for large prefill chunks (rows >= 2500): coalesced 5-bit EXL3 unpack + fused rot_in
            // + cublasLt strided-batched tcgen05 (algo 66, F32 out). Reuses xs_g/xs_u/xd with zero extra VRAM.
            if rows * d.topk >= 180 * d.experts
                && hidden == 1536
                && inter == 1536
                && self.bits_gu == 5
                && self.bits_d == 5
                && cb == 2
            {
                let rc = ffi::gb_b300_moe_pf_tcgen05(
                    x.ptr(),
                    x_dtype as i32,
                    s.plan_toff.ptr(),
                    s.plan_cnt.ptr(),
                    s.spair.ptr(),
                    self.gate_ptrs.ptr(),
                    self.up_ptrs.ptr(),
                    self.down_ptrs.ptr(),
                    self.suh_g.ptr(),
                    self.suh_u.ptr(),
                    self.svh_g.ptr(),
                    self.svh_u.ptr(),
                    self.suh_d.ptr(),
                    self.svh_d.ptr(),
                    s.xs_g.ptr(),
                    s.xs_g.bytes(),
                    s.xs_u.ptr(),
                    s.xs_u.bytes(),
                    s.xd.ptr(),
                    s.xd.bytes(),
                    s.y_pairs.ptr(),
                    rows as i32,
                    topk,
                    hidden,
                    inter,
                    self.bits_gu as i32,
                    self.bits_d as i32,
                    cb,
                    experts,
                    d.limit,
                    st.raw(),
                );
                if rc == 0 {
                    mark("gate_up")?;
                    mark("down")?;
                    check(pf::gb_moe_pf_combine_f32(
                        s.y_pairs.ptr(),
                        s.pick.ptr(),
                        s.wts_f32.ptr() as *const c_void,
                        shared.map_or(core::ptr::null(), |b| b.ptr() as *const c_void),
                        out.ptr(),
                        rows as i32,
                        topk,
                        hidden,
                        experts,
                        st.raw(),
                    ))?;
                    return mark("combine");
                } else if rc > 0 {
                    check(rc)?;
                }
            }
            check(ffi::gb_glm_p2m_rotate(
                x.ptr(),
                x_dtype as i32,
                s.pick.ptr(),
                s.spair.ptr(),
                s.nitems.ptr(),
                self.suh_g.ptr(),
                self.suh_u.ptr(),
                s.xs_g.ptr(),
                s.xs_u.ptr(),
                rows as i32,
                topk,
                hidden,
                experts,
                st.raw(),
            ))?;
            mark("rot_in")?;
            // the plan's work items are not used here: their buffer takes the slice list
            check(ffi::gb_fn_pf_slices(s.plan_toff.ptr(), s.plan_cnt.ptr(), s.items.ptr(), experts, chain, st.raw()))?;
            check(ffi::gb_fn_pf_gateup(
                s.xs_g.ptr(),
                s.xs_u.ptr(),
                self.gate_ptrs.ptr(),
                self.up_ptrs.ptr(),
                s.items.ptr(),
                self.svh_g.ptr(),
                self.svh_u.ptr(),
                self.suh_d.ptr(),
                s.xd.ptr(),
                hidden,
                inter,
                self.bits_gu as i32,
                cb,
                sk_gu as i32,
                wk_gu as i32,
                experts,
                sorted,
                d.limit,
                chain,
                st.raw(),
            ))?;
            mark("gate_up")?;
            check(ffi::gb_fn_pf_down(
                s.xd.ptr(),
                self.down_ptrs.ptr(),
                s.items.ptr(),
                self.svh_d.ptr(),
                s.spair.ptr(),
                s.y_pairs.ptr(),
                inter,
                hidden,
                self.bits_d as i32,
                cb,
                sk_d as i32,
                wk_d as i32,
                experts,
                sorted,
                chain,
                st.raw(),
            ))?;
            mark("down")?;
            check(pf::gb_moe_pf_combine_f32(
                s.y_pairs.ptr(),
                s.pick.ptr(),
                s.wts_f32.ptr() as *const c_void,
                shared.map_or(core::ptr::null(), |b| b.ptr() as *const c_void),
                out.ptr(),
                rows as i32,
                topk,
                hidden,
                experts,
                st.raw(),
            ))?;
            mark("combine")
        }
    }
}
