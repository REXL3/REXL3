//! NemoChonk's routed experts: `y = w2 . fp8(relu2c(w1 . z))` for every (row, slot) pair of a latent MoE layer, both linears EXL3.
//!
//! The engine's grouped expert path does the work (`csrc/moe_prefill.cu`, written for GLM-5.3-Flash: plan, input rotation, grouped
//! tensor-core GEMMs that decode an expert's weights once for all its rows). This model needs one more kernel there, the first
//! linear with its activation in the output stage (`up_act_kernel`, [`ffi::gb_moe_pf_up_act`]): the clamped squared ReLU and the
//! FP8 rounding of `csrc/nmc_act.cuh` are applied where the linear's sums are still in registers, then the second linear's input
//! rotation, so the 4,096-wide intermediate is never written as fp32.
//!
//! **One arithmetic for every row count.** Decode (one row, or a verify window) and prefill run the same kernels' arithmetic, so a
//! row's bits do not depend on the rows beside it by construction of the grouped kernels (each row's sums are its own chains whatever
//! the grouping: `csrc/exl3_grouped.cuh`), which `tests/nmc_moe.rs` checks at every row count.
//!
//! **The plan above 64 rows.** A call of more than [`PARALLEL_PLAN_ROWS`] rows (a prompt call) plans with the shared parallel planner
//! (`gb_moe_pf_plan_parallel`: the same sorted order and items as `gb_moe_pf_plan`, counted over many blocks), where the
//! single-block plan scans every pick once per expert (about 1.3 ms of a 2,048-row layer call on a GB10). Decode, verify windows
//! and the graphs keep the single-block plan and its one launch. `tests/nmc_moe.rs` checks the two plans' outputs bit for bit.
//!
//! **The launches are as large as the call.** The plan sorts the pairs into items (one expert, up to four 16-row tiles) of three
//! classes, each with room for what this call's pairs can fill ([`item_cap`]), whatever row count the scratch was made for. A launch
//! starts its blocks for every slot of a class, and a block without an item still costs time: with the slots of a 128-row scratch,
//! one row of a 256-expert share spent about a third of its expert time in launches that had no item.
//!
//! **What is stored between the linears.** The activation's output is rounded to the FP8 grid, scaled by the second linear's
//! input scale, rotated, and stored as fp16 (the path's contract for a second linear's input). `tests/nmc_moe.rs` checks the
//! fused kernel bit for bit against the same steps as separate launches (the first linear to fp32, [`crate::nmc_ffn::act`],
//! the rotation).
//!
//! `y` is fp32 `[rows * topk][latent]` at the pair index, the layout [`crate::nmc_ffn::combine_norm`] reads. Every pick must
//! name an expert: the `y` of a pick outside `[0, experts)` is not written.

//!
//! **A rank's share of the experts.** [`Experts::new_owned`] holds the weights of some of the layer's experts and takes the same
//! global picks: the picks are remapped to its own experts (`csrc/moe_owned.cu`), the kernels above run unchanged on them, and every
//! pair of an expert it does not hold gets `-0.0`. `x + -0.0 == x` for every x, so the fp32 sum of the ranks' `y` buffers is the
//! whole layer's `y` bit for bit (docs/CLUSTER_FAMILY_PORTING.md 3.5); the combine ([`crate::nmc_ffn::combine_norm_for`]) follows it.

use crate::exl3_linear::{Dtype, Exl3Weights};
use crate::moe::default_plan;
use crate::moe_owned::{ffi as own_ffi, ExpertOwnership, OwnedMap};
use crate::moe_prefill::{ffi as pf, item_cap, padded_rows};
use crate::rt::{CudaError, DevBuf, Stream};

const INVALID: CudaError = CudaError(1);
/// The most rows one call takes (the plan kernel's bound).
pub const MAX_ROWS: usize = crate::moe_prefill::MAX_ROWS;
/// Calls of more rows than this plan with the parallel planner.
pub const PARALLEL_PLAN_ROWS: usize = 64;
/// Picks a block of the shared parallel planner counts (`csrc/moe_prefill.cu` `kPlanChunk`).
const PLAN_CHUNK: usize = crate::moe_prefill::PLAN_CHUNK;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_moe_pf_up_act(
            xs: *const c_void,
            tp: *const c_void,
            items: *const c_void,
            nitems: *const c_void,
            svh_u: *const c_void,
            suh_d: *const c_void,
            xd: *mut c_void,
            k: i32,
            n: i32,
            bits: i32,
            codebook: i32,
            sk: i32,
            wk: i32,
            cap: i32,
            clamp: f32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// Which planner a call runs (both give the same plan).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Plan {
    /// `gb_moe_pf_plan`: one block, one launch
    Single,
    /// `gb_moe_pf_plan_parallel`: many blocks, four launches
    Parallel,
}

fn codebook_code(cb: gb_exl3::Codebook) -> i32 {
    match cb {
        gb_exl3::Codebook::Inst3 => 0,
        gb_exl3::Codebook::Mcg => 1,
        gb_exl3::Codebook::Mul1 => 2,
    }
}

/// One projection of every expert of a layer, as the grouped kernels read it.
struct Proj {
    /// device addresses of the experts' trellises, u64 `[experts]`
    ptrs: DevBuf,
    /// fp16 `[experts][k]`
    suh: DevBuf,
    /// fp16 `[experts][n]`
    svh: DevBuf,
    bits: usize,
    codebook: i32,
    /// (K splits, warps a split) of `gb_moe_default_plan`
    plan: (usize, usize),
}

impl Proj {
    fn new(ws: &[&Exl3Weights], k: usize, n: usize, copies: &Stream) -> Result<Self, CudaError> {
        let w0 = ws[0];
        if ws
            .iter()
            .any(|w| w.k != k || w.n != n || w.k2 != w0.k2 || w.k2 % 2 != 0 || w.codebook != w0.codebook || w.bias.is_some())
            || !(1..=8).contains(&w0.bits)
            || k % 128 != 0
            || n % 128 != 0
        {
            return Err(INVALID);
        }
        let ptrs: Vec<u64> = ws.iter().map(|w| w.trellis.ptr() as u64).collect();
        let stack = |suh: bool| -> Result<DevBuf, CudaError> {
            let each = if suh { k } else { n } * 2;
            let mut out = DevBuf::zeroed(ws.len() * each)?;
            for (i, w) in ws.iter().enumerate() {
                out.copy_from_at(i * each, if suh { &w.suh } else { &w.svh }, 0, each, copies)?;
            }
            Ok(out)
        };
        Ok(Self {
            ptrs: DevBuf::from_slice(&ptrs)?,
            suh: stack(true)?,
            svh: stack(false)?,
            bits: w0.bits,
            codebook: codebook_code(w0.codebook),
            plan: default_plan(k, n, w0.bits, 1)?,
        })
    }
}

/// The routed experts of one layer. The trellises stay in the [`Exl3Weights`] they came from, which must outlive this.
pub struct Experts {
    /// the experts held here (the layer's, or a rank's share: [`Experts::ownership`])
    pub experts: usize,
    pub topk: usize,
    /// the experts' input and output width
    pub latent: usize,
    /// the width between the two linears
    pub hidden: usize,
    /// the activation's clamp `c` in `max(c * tanh(x / c), 0)^2`
    pub clamp: f32,
    w1: Proj,
    w2: Proj,
    /// `None`: every expert of the layer, picks taken as they are
    owned: Option<OwnedMap>,
}

impl Experts {
    /// `w1[e]`: latent -> hidden, `w2[e]`: hidden -> latent. Every `w1` at one width and codebook, every `w2` at one width and
    /// codebook (the two may differ); integer widths 1 to 8; no bias.
    pub fn new(w1: &[&Exl3Weights], w2: &[&Exl3Weights], topk: usize, clamp: f32) -> Result<Self, CudaError> {
        let e = w1.len();
        if e == 0 || e > 1024 || w2.len() != e || topk == 0 || topk > 16 || clamp.is_nan() || clamp <= 0.0 {
            return Err(INVALID);
        }
        let (latent, hidden) = (w1[0].k, w1[0].n);
        let copies = Stream::new()?;
        let (a, b) = (Proj::new(w1, latent, hidden, &copies)?, Proj::new(w2, hidden, latent, &copies)?);
        copies.sync()?;
        Ok(Self { experts: e, topk, latent, hidden, clamp, w1: a, w2: b, owned: None })
    }

    /// The device bytes [`Experts::new`] allocates beside the weights it is given: a projection's trellis addresses, and its
    /// experts' sign vectors side by side, which the loader's copies stay besides.
    pub fn bytes_for(experts: usize, latent: usize, hidden: usize) -> usize {
        2 * experts * (8 + (latent + hidden) * 2)
    }

    /// The device bytes this bank holds beside its weights ([`Experts::bytes_for`]), without a rank's map of its experts.
    pub fn own_bytes(&self) -> usize {
        [&self.w1, &self.w2].iter().map(|p| p.ptrs.bytes() + p.suh.bytes() + p.svh.bytes()).sum()
    }

    /// The experts `own` names, of a layer of `own.experts`: `w1[l]` and `w2[l]` are those of global expert `own.owned()[l]`.
    /// [`Experts::run`] then takes the layer's global picks and writes the whole pair buffer: this rank's pairs, and `-0.0` in the
    /// others. Refuses an ownership of no experts or of another count than the weights'.
    pub fn new_owned(
        w1: &[&Exl3Weights],
        w2: &[&Exl3Weights],
        topk: usize,
        clamp: f32,
        own: ExpertOwnership,
    ) -> Result<Self, CudaError> {
        if own.local() != w1.len() || own.experts > 1024 {
            return Err(INVALID);
        }
        let local_of = DevBuf::from_slice(&own.local_of())?;
        Ok(Self { owned: Some(OwnedMap { own, local_of }), ..Self::new(w1, w2, topk, clamp)? })
    }

    /// The share this holds, when it was built with [`Experts::new_owned`].
    pub fn ownership(&self) -> Option<&ExpertOwnership> {
        self.owned.as_ref().map(|m| &m.own)
    }

    /// `(bits of w1, bits of w2)`.
    pub fn bits(&self) -> (usize, usize) {
        (self.w1.bits, self.w2.bits)
    }

    /// `z`: `[rows][latent]` of `z_dtype`; `pick`: i32 `[rows][topk]`; `y`: fp32 `[rows * topk][latent]`. Asynchronous on `st`.
    /// More than [`PARALLEL_PLAN_ROWS`] rows plan with the parallel planner; the bits are those of [`Experts::run_single_plan`].
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        z: &DevBuf,
        z_dtype: Dtype,
        pick: &DevBuf,
        rows: usize,
        y: &mut DevBuf,
        s: &mut Scratch,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let plan = if rows > PARALLEL_PLAN_ROWS { Plan::Parallel } else { Plan::Single };
        self.launch(z, z_dtype, pick, rows, y, s, st, plan)
    }

    /// [`Experts::run`] with the single-block plan at every row count (the launches a call of at most [`PARALLEL_PLAN_ROWS`] rows makes),
    /// for the tests and the benches.
    #[allow(clippy::too_many_arguments)]
    pub fn run_single_plan(
        &self,
        z: &DevBuf,
        z_dtype: Dtype,
        pick: &DevBuf,
        rows: usize,
        y: &mut DevBuf,
        s: &mut Scratch,
        st: &Stream,
    ) -> Result<(), CudaError> {
        self.launch(z, z_dtype, pick, rows, y, s, st, Plan::Single)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        z: &DevBuf,
        z_dtype: Dtype,
        pick: &DevBuf,
        rows: usize,
        y: &mut DevBuf,
        s: &mut Scratch,
        st: &Stream,
        plan: Plan,
    ) -> Result<(), CudaError> {
        let p = rows * self.topk;
        if rows == 0
            || rows > s.max_rows
            || !s.fits(self)
            || z.bytes() < rows * self.latent * z_dtype.size()
            || pick.bytes() < p * 4
            || y.bytes() < p * self.latent * 4
        {
            return Err(INVALID);
        }
        // the item slots this call can fill, not the scratch's: a launch starts blocks for every slot, used or not
        let (e, topk, cap) = (self.experts as i32, self.topk as i32, item_cap(p, self.experts) as i32);
        let (k, n) = (self.latent as i32, self.hidden as i32);
        let pick = match (&self.owned, &s.pick_local) {
            (Some(m), Some(local)) => {
                CudaError::check(unsafe {
                    own_ffi::gb_moe_own_remap(
                        pick.ptr(),
                        m.local_of.ptr(),
                        local.ptr(),
                        y.ptr(),
                        p as i32,
                        k,
                        m.own.experts as i32,
                        st.raw(),
                    )
                })?;
                local
            }
            (None, _) => pick,
            (Some(_), None) => return Err(INVALID),
        };
        unsafe {
            match plan {
                Plan::Single => CudaError::check(pf::gb_moe_pf_plan(
                    pick.ptr(),
                    s.spair.ptr(),
                    s.items.ptr(),
                    s.nitems.ptr(),
                    rows as i32,
                    topk,
                    e,
                    cap,
                    st.raw(),
                ))?,
                Plan::Parallel => CudaError::check(pf::gb_moe_pf_plan_parallel(
                    pick.ptr(),
                    s.spair.ptr(),
                    s.items.ptr(),
                    s.nitems.ptr(),
                    s.hist.ptr(),
                    s.toff.ptr(),
                    s.cnt.ptr(),
                    s.cls.ptr(),
                    rows as i32,
                    topk,
                    e,
                    cap,
                    st.raw(),
                ))?,
            }
            // one matrix: the rotation's two slots are given the same scale and the same output
            CudaError::check(pf::gb_moe_pf_rot_in(
                z.ptr(),
                z_dtype as i32,
                pick.ptr(),
                s.spair.ptr(),
                s.nitems.ptr(),
                self.w1.suh.ptr(),
                self.w1.suh.ptr(),
                s.xs.ptr(),
                s.xs.ptr(),
                rows as i32,
                topk,
                k,
                e,
                st.raw(),
            ))?;
            CudaError::check(ffi::gb_moe_pf_up_act(
                s.xs.ptr(),
                self.w1.ptrs.ptr(),
                s.items.ptr(),
                s.nitems.ptr(),
                self.w1.svh.ptr(),
                self.w2.suh.ptr(),
                s.xd.ptr(),
                k,
                n,
                self.w1.bits as i32,
                self.w1.codebook,
                self.w1.plan.0 as i32,
                self.w1.plan.1 as i32,
                cap,
                self.clamp,
                st.raw(),
            ))?;
            CudaError::check(pf::gb_moe_pf_down(
                s.xd.ptr(),
                self.w2.ptrs.ptr(),
                s.items.ptr(),
                s.nitems.ptr(),
                self.w2.svh.ptr(),
                s.spair.ptr(),
                y.ptr(),
                n,
                k,
                self.w2.bits as i32,
                self.w2.codebook,
                self.w2.plan.0 as i32,
                self.w2.plan.1 as i32,
                cap,
                st.raw(),
            ))
        }
    }

    /// The same result as [`Experts::run`] by separate launches, for the tests: the first linear to fp32, the activation as
    /// [`crate::nmc_ffn::act`] applies it, the rotation, the second linear. `u` is fp32 and `a` bf16, both
    /// `[rows * topk][hidden]`; `zp` is `z` with a row repeated for each of its slots, `[rows * topk][latent]`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_unfused(
        &self,
        zp: &DevBuf,
        z_dtype: Dtype,
        pick: &DevBuf,
        rows: usize,
        u: &mut DevBuf,
        a: &mut DevBuf,
        y: &mut DevBuf,
        s: &mut Scratch,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let p = rows * self.topk;
        if rows == 0
            || self.owned.is_some()
            || rows > s.max_rows
            || !s.fits(self)
            || zp.bytes() < p * self.latent * z_dtype.size()
            || pick.bytes() < p * 4
            || u.bytes() < p * self.hidden * 4
            || a.bytes() < p * self.hidden * 2
            || y.bytes() < p * self.latent * 4
        {
            return Err(INVALID);
        }
        // every pair is a row of one slot: the plan depends on the picks only, so the sorted order is `run`'s
        let (e, cap, pi) = (self.experts as i32, s.cap as i32, p as i32);
        let (k, n) = (self.latent as i32, self.hidden as i32);
        let rot = |x: &DevBuf, dt: Dtype, w: &Proj, width: i32, out: &DevBuf, s: &Scratch| unsafe {
            CudaError::check(pf::gb_moe_pf_rot_in(
                x.ptr(),
                dt as i32,
                pick.ptr(),
                s.spair.ptr(),
                s.nitems.ptr(),
                w.suh.ptr(),
                w.suh.ptr(),
                out.ptr(),
                out.ptr(),
                pi,
                1,
                width,
                e,
                st.raw(),
            ))
        };
        let lin = |x: &DevBuf, w: &Proj, kk: i32, nn: i32, out: &DevBuf, s: &Scratch| unsafe {
            CudaError::check(pf::gb_moe_pf_down(
                x.ptr(),
                w.ptrs.ptr(),
                s.items.ptr(),
                s.nitems.ptr(),
                w.svh.ptr(),
                s.spair.ptr(),
                out.ptr(),
                kk,
                nn,
                w.bits as i32,
                w.codebook,
                w.plan.0 as i32,
                w.plan.1 as i32,
                cap,
                st.raw(),
            ))
        };
        unsafe {
            CudaError::check(pf::gb_moe_pf_plan(
                pick.ptr(),
                s.spair.ptr(),
                s.items.ptr(),
                s.nitems.ptr(),
                pi,
                1,
                e,
                cap,
                st.raw(),
            ))?;
        }
        rot(zp, z_dtype, &self.w1, k, &s.xs, s)?;
        lin(&s.xs, &self.w1, k, n, u, s)?;
        crate::nmc_ffn::act(st, u, crate::nmc_ffn::ActIn::F32, a, p, self.hidden, crate::nmc_ffn::ActMode::expert(self.clamp))?;
        rot(a, Dtype::BF16, &self.w2, n, &s.xd, s)?;
        lin(&s.xd, &self.w2, n, k, y, s)
    }
}

/// Scratch of [`Experts::run`] for up to `max_rows` rows of one layer shape. Its contents on entry never matter.
pub struct Scratch {
    max_rows: usize,
    /// item slots a class at `max_rows` rows (a call uses the first ones, as many as its own rows can fill)
    cap: usize,
    shape: (usize, usize, usize, usize),
    spair: DevBuf,
    items: DevBuf,
    nitems: DevBuf,
    xs: DevBuf,
    xd: DevBuf,
    /// the parallel planner's workspaces: block histograms `[ceil(pairs / PLAN_CHUNK) * experts]`, tile offsets, pair counts and
    /// class offsets `[experts]`, `[experts]`, `[3 * experts]`
    hist: DevBuf,
    toff: DevBuf,
    cnt: DevBuf,
    cls: DevBuf,
    /// a rank's local picks `[max_rows * topk]` i32, for [`Experts::new_owned`]
    pick_local: Option<DevBuf>,
}

impl Scratch {
    /// Bytes [`Scratch::new`] allocates.
    pub fn bytes_for(experts: usize, topk: usize, latent: usize, hidden: usize, max_rows: usize) -> usize {
        let p = max_rows * topk;
        let s = padded_rows(p, experts);
        s * 4 + 3 * item_cap(p, experts) * 16 + 16 + s * latent * 2 + s * hidden * 2 + Self::plan_bytes(experts, p)
    }

    /// Bytes [`Scratch::new`] allocates for a rank's share of `local` experts ([`Experts::new_owned`]).
    pub fn bytes_for_owned(local: usize, topk: usize, latent: usize, hidden: usize, max_rows: usize) -> usize {
        Self::bytes_for(local, topk, latent, hidden, max_rows) + max_rows * topk * 4
    }

    /// The parallel planner's workspaces for `p` pairs.
    fn plan_bytes(experts: usize, p: usize) -> usize {
        (p.div_ceil(PLAN_CHUNK) * experts + 5 * experts) * 4
    }

    pub fn new(x: &Experts, max_rows: usize) -> Result<Self, CudaError> {
        if max_rows == 0 || max_rows > MAX_ROWS {
            return Err(INVALID);
        }
        let p = max_rows * x.topk;
        let (cap, s) = (item_cap(p, x.experts), padded_rows(p, x.experts));
        Ok(Self {
            max_rows,
            cap,
            shape: (x.experts, x.topk, x.latent, x.hidden),
            spair: DevBuf::zeroed(s * 4)?,
            items: DevBuf::zeroed(3 * cap * 16)?,
            nitems: DevBuf::zeroed(16)?,
            xs: DevBuf::zeroed(s * x.latent * 2)?,
            xd: DevBuf::zeroed(s * x.hidden * 2)?,
            hist: DevBuf::zeroed(p.div_ceil(PLAN_CHUNK) * x.experts * 4)?,
            toff: DevBuf::zeroed(x.experts * 4)?,
            cnt: DevBuf::zeroed(x.experts * 4)?,
            cls: DevBuf::zeroed(3 * x.experts * 4)?,
            pick_local: x.owned.is_some().then(|| DevBuf::zeroed(p * 4)).transpose()?,
        })
    }

    /// Items of the last plan (after a sync): one item is up to four 16-row tiles of one expert's rows, and each item
    /// reads that expert's two matrices once. The measure of a call's weight traffic.
    pub fn items(&self) -> Result<usize, CudaError> {
        let n: Vec<i32> = self.nitems.to_vec()?;
        Ok(n[..3].iter().map(|x| *x as usize).sum())
    }

    fn fits(&self, x: &Experts) -> bool {
        self.shape == (x.experts, x.topk, x.latent, x.hidden)
    }
}
