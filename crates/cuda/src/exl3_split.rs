//! Exact tensor-parallel cuts of an EXL3 layer (lane E, GLM Phase 2, plan items 4-6: `csrc/exl3_linear.cu` "The tensor-parallel splits").
//!
//! A K x N layer's decode kernel reduces each output column over K in a fixed tree that depends only on the layer's plan `(sk, wk)` =
//! `plan_for(K, N)`: `sk` K splits of `K / 16 / sk` tile rows, each split the warp-order sum of `wk` warps over their k ranges, the splits
//! added in split order by `rot_out` before the output Hadamard (which works per 128-column block). Two cuts keep that tree, so they give
//! the parent's bits:
//!
//! * **S1, a column strip** (whole 128-column blocks): run with the PARENT's plan, every kept column is reduced exactly as in the parent,
//!   at any strip width (the plain `select_strips` keeps the bits only when the strip's own shape gives the same plan, `N >= 64` strips).
//!   [`Exl3Weights::forward_strip`] / [`Exl3Weights::forward_big_strip`] read the parent's trellis in place (the row stride is the parent's
//!   N); [`Exl3Weights::select_strips_planned`] copies the strips and keeps the parent's plan ([`PlannedExl3`]).
//! * **S2, a K range of whole splits** `[s0, s1)` of the parent's plan: the trellis rows of those splits are contiguous, so the kernel runs
//!   on them with the plan `(s1 - s0, wk)` and the input columns of the range; its partials are the parent's partials `s0 .. s1 - 1`
//!   ([`Exl3Weights::forward_split_partials`], also when the range is one split). Partials of every range gathered into `[sk][m][N]` and
//!   finished by [`Exl3Weights::finish_partials`] (`rot_out` over `sk`, in split order) are the parent's output. A rank that owns the heads
//!   of one K range (GLM's KDA / MLA `o_proj`: 32 heads a rank = 4 of the 8 splits) computes only its own partials from its own heads.
//!
//! The big (prefill) path ([`Exl3Weights::forward_big`]) adds the splits inside one block in the same order; its strip view takes the
//! same plan. Tests: `crates/cuda/tests/exl3_split.rs` (every GLM shape: strips == the full layer's columns, split partials + finish ==
//! the full forward, on the decode path at 1-128 rows and on the big path up to 2,048 rows).
//!
//! The strip ranges are plain `[lo, hi)` ranges of 128-column strips, the same unit a column-split GEMM of another arithmetic contract
//! takes (lane P's P2 prefill GEMMs can take the same ranges later).

use crate::exl3_linear::{decode_plan, strip_trellis_plan, strip_vector_plan, Dtype, Exl3Weights};
use crate::rt::{CudaError, DevBuf, Stream};

/// `(sk, wk)`: K splits and warps a block of the decode kernel.
pub type Plan = (usize, usize);

#[cfg(not(gb_no_cuda))]
mod ffi {
    use core::ffi::c_void;
    extern "C" {
        pub fn gb_exl3_linear_ex_workspace_bytes(m: i32, k: i32, n: i32, sk: i32, partials: i32) -> usize;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_exl3_linear_ex(
            x: *const c_void,
            x_dtype: i32,
            trellis: *const c_void,
            stride_n: i32,
            suh: *const c_void,
            svh: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            y_dtype: i32,
            m: i32,
            k: i32,
            n: i32,
            bits: i32,
            codebook: i32,
            sk: i32,
            wk: i32,
            z: *mut c_void,
            workspace: *mut c_void,
            workspace_bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_exl3_rotate_out_sk(
            c: *const c_void,
            svh: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            y_dtype: i32,
            m: i32,
            n: i32,
            sk: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_exl3_linear_big_ex(
            x: *const c_void,
            x_dtype: i32,
            trellis: *const c_void,
            stride_n: i32,
            suh: *const c_void,
            svh: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            y_dtype: i32,
            m: i32,
            k: i32,
            n: i32,
            bits: i32,
            codebook: i32,
            sk: i32,
            wk: i32,
            workspace: *mut c_void,
            workspace_bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        /// `gb_exl3_linear_ex` on an input rotated already into `workspace`'s first bytes (see [`forward_batch`]).
        #[allow(clippy::too_many_arguments)]
        pub fn gb_exl3_linear_ex_pre(
            trellis: *const c_void,
            stride_n: i32,
            svh: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            y_dtype: i32,
            m: i32,
            k: i32,
            n: i32,
            bits: i32,
            codebook: i32,
            sk: i32,
            wk: i32,
            z: *mut c_void,
            workspace: *mut c_void,
            workspace_bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_exl3_rotate_in_n(
            x: *const *const c_void,
            x_dtype: i32,
            suh: *const *const c_void,
            xh: *const *mut c_void,
            n: i32,
            m: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        /// [`gb_exl3_rotate_in_n`] into the decode kernel's fragment order (the `NT = 2` grouped path, 17..32 rows).
        pub fn gb_exl3_rotate_in_frag_n(
            x: *const *const c_void,
            x_dtype: i32,
            suh: *const *const c_void,
            xh: *const *mut c_void,
            n: i32,
            m: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_exl3_rotate_out_sk_n(
            c: *const *const c_void,
            svh: *const *const c_void,
            bias: *const *const c_void,
            y: *const *mut c_void,
            ns: *const i32,
            sks: *const i32,
            n: i32,
            m: i32,
            y_dtype: i32,
            stream: *mut c_void,
        ) -> i32;
        /// n layers of one K, plan and width in one launch of the decode kernel's blocks (see [`forward_batch`]).
        #[allow(clippy::too_many_arguments)]
        pub fn gb_exl3_linear_grouped_pre(
            xh: *const *mut c_void,
            trellis: *const *const c_void,
            ns: *const i32,
            svh: *const *const c_void,
            bias: *const *const c_void,
            y: *const *mut c_void,
            z: *const *mut c_void,
            n: i32,
            m: i32,
            k: i32,
            bits: i32,
            codebook: i32,
            sk: i32,
            wk: i32,
            y_dtype: i32,
            stream: *mut c_void,
        ) -> i32;
        /// [`gb_exl3_linear_grouped_pre`] for 1..32 rows with an explicit plan: `sk == 1` finishes into `y` directly.
        #[allow(clippy::too_many_arguments)]
        pub fn gb_exl3_linear_grouped_plan(
            xh: *const *mut c_void,
            trellis: *const *const c_void,
            ns: *const i32,
            svh: *const *const c_void,
            bias: *const *const c_void,
            y: *const *mut c_void,
            z: *const *mut c_void,
            n: i32,
            m: i32,
            k: i32,
            bits: i32,
            codebook: i32,
            sk: i32,
            wk: i32,
            y_dtype: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

const INVALID: CudaError = CudaError(1);
const MAX_DECODE_ROWS: usize = 128;
/// The most layers one [`forward_batch`] takes (the kernel's parameter space).
pub const BATCH_MAX_LAYERS: usize = 8;
/// The most rows one [`forward_batch`] takes: the plain rotation form's domain (above 16 rows the decode kernel reads
/// `rot_in_frag`'s layout, which the batch does not write).
pub const BATCH_MAX_ROWS: usize = 16;

#[cfg(not(gb_no_cuda))]
fn codebook_code(cb: gb_exl3::Codebook) -> i32 {
    match cb {
        gb_exl3::Codebook::Inst3 => 0,
        gb_exl3::Codebook::Mcg => 1,
        gb_exl3::Codebook::Mul1 => 2,
    }
}

/// Bytes of workspace of one launch of the cut kernel: the rotated input (`m` rows of `k`), plus the split partials when `sk > 1` and
/// they stay in the workspace (`partials == false`: the launch finishes into `y`).
pub fn ex_workspace_bytes(m: usize, k: usize, n: usize, sk: usize, partials: bool) -> usize {
    #[cfg(not(gb_no_cuda))]
    unsafe {
        ffi::gb_exl3_linear_ex_workspace_bytes(m as i32, k as i32, n as i32, sk as i32, partials as i32)
    }
    #[cfg(gb_no_cuda)]
    {
        let _ = (m, k, n, sk, partials);
        0
    }
}

/// The workspace [`forward_batch`] needs for `m` rows: every layer's decode workspace side by side, each 256-byte aligned.
pub fn batch_workspace_bytes(layers: &[&Exl3Weights], m: usize) -> usize {
    layers.iter().map(|w| w.workspace_bytes(m).div_ceil(256) * 256).sum()
}

/// The decode path on `n` independent layers of one K at once, 1 <= m <= [`BATCH_MAX_ROWS`], row invariant: one launch rotates
/// every layer's input (`xs[i]` `[m, K]` by its own `suh`, into its own workspace region), then each layer's decode kernel runs on
/// its pre-rotated input with its own plan and writes its partials — as one launch of all their blocks when `grouped` and the
/// layers share a plan and a width (`gb_exl3_linear_grouped_pre`), else one launch a layer — then one launch finishes every layer
/// (`ys[i]` `[m, N_i]`). A layer's bits are its own [`Exl3Weights::forward`]'s: every block does the single launch's arithmetic for
/// its layer, row and block. `xs` may repeat a buffer. Integer widths only. Asynchronous on `st`; `ws` needs
/// [`batch_workspace_bytes`] bytes.
#[allow(clippy::too_many_arguments)]
pub fn forward_batch(
    layers: &[&Exl3Weights],
    xs: &[&DevBuf],
    ys: &mut [&mut DevBuf],
    m: usize,
    x_dtype: Dtype,
    y_dtype: Dtype,
    grouped: bool,
    ws: &DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    let n = layers.len();
    let k = layers.first().map_or(0, |w| w.k);
    if n == 0
        || n > BATCH_MAX_LAYERS
        || xs.len() != n
        || ys.len() != n
        || m == 0
        || m > BATCH_MAX_ROWS
        || ws.bytes() < batch_workspace_bytes(layers, m)
    {
        return Err(INVALID);
    }
    let xf_bytes = |w: &Exl3Weights| ((m + 15) / 16 * 16 * w.k * 2).div_ceil(256) * 256; // the C xf_bytes
    let mut off = 0usize;
    let mut xp: Vec<*const core::ffi::c_void> = Vec::with_capacity(n);
    let mut suhp: Vec<*const core::ffi::c_void> = Vec::with_capacity(n);
    let mut xhp: Vec<*mut core::ffi::c_void> = Vec::with_capacity(n);
    let mut zp: Vec<*mut core::ffi::c_void> = Vec::with_capacity(n);
    let mut svhp: Vec<*const core::ffi::c_void> = Vec::with_capacity(n);
    let mut biasp: Vec<*const core::ffi::c_void> = Vec::with_capacity(n);
    let mut yp: Vec<*mut core::ffi::c_void> = Vec::with_capacity(n);
    let mut ns: Vec<i32> = Vec::with_capacity(n);
    let mut sks: Vec<i32> = Vec::with_capacity(n);
    let mut wks: Vec<i32> = Vec::with_capacity(n);
    let mut regions: Vec<(usize, usize)> = Vec::with_capacity(n); // (offset, bytes) of a layer's workspace region
    for (i, w) in layers.iter().enumerate() {
        if w.k != k || w.k2 % 2 != 0 || xs[i].bytes() < m * k * x_dtype.size() || ys[i].bytes() < m * w.n * y_dtype.size() {
            return Err(INVALID);
        }
        let (sk, wk) = w.plan()?;
        let bytes = w.workspace_bytes(m);
        xp.push(xs[i].ptr() as *const _);
        suhp.push(w.suh.ptr() as *const _);
        xhp.push(ws.ptr_at(off));
        zp.push(ws.ptr_at(off + xf_bytes(w)));
        svhp.push(w.svh.ptr() as *const _);
        biasp.push(w.bias.as_ref().map_or(core::ptr::null(), |b| b.ptr() as *const _));
        yp.push(ys[i].ptr());
        ns.push(w.n as i32);
        sks.push(sk as i32);
        wks.push(wk as i32);
        regions.push((off, bytes));
        off += bytes.div_ceil(256) * 256;
    }
    #[cfg(not(gb_no_cuda))]
    unsafe {
        CudaError::check(ffi::gb_exl3_rotate_in_n(
            xp.as_ptr(),
            x_dtype as i32,
            suhp.as_ptr(),
            xhp.as_ptr(),
            n as i32,
            m as i32,
            k as i32,
            st.raw(),
        ))?;
        // the decode kernels as one launch when the layers share a plan and a width (Inkling-2-Mini's projections do:
        // 6-bit mul1, plan (4, 4)): their blocks run together on the card; else one launch a layer, the same blocks
        let uniform = grouped
            && layers.iter().all(|w| w.plan().ok() == layers[0].plan().ok())
            && layers.iter().all(|w| w.bits == layers[0].bits && w.codebook == layers[0].codebook);
        if uniform {
            let tp: Vec<*const core::ffi::c_void> = layers.iter().map(|w| w.trellis.ptr() as *const _).collect();
            let (sk, wk) = layers[0].plan()?;
            CudaError::check(ffi::gb_exl3_linear_grouped_pre(
                xhp.as_ptr(),
                tp.as_ptr(),
                ns.as_ptr(),
                svhp.as_ptr(),
                biasp.as_ptr(),
                yp.as_ptr(),
                zp.as_ptr(),
                n as i32,
                m as i32,
                k as i32,
                layers[0].bits as i32,
                codebook_code(layers[0].codebook),
                sk as i32,
                wk as i32,
                y_dtype as i32,
                st.raw(),
            ))?;
        } else {
            for (i, w) in layers.iter().enumerate() {
                let (off, bytes) = regions[i];
                CudaError::check(ffi::gb_exl3_linear_ex_pre(
                    w.trellis.ptr(),
                    w.n as i32,
                    w.svh.ptr(),
                    biasp[i],
                    yp[i],
                    y_dtype as i32,
                    m as i32,
                    k as i32,
                    w.n as i32,
                    w.bits as i32,
                    codebook_code(w.codebook),
                    sks[i],
                    wks[i],
                    zp[i],
                    ws.ptr_at(off),
                    bytes,
                    st.raw(),
                ))?;
            }
        }
        let cp: Vec<*const core::ffi::c_void> = zp.iter().map(|p| *p as *const _).collect();
        CudaError::check(ffi::gb_exl3_rotate_out_sk_n(
            cp.as_ptr(),
            svhp.as_ptr(),
            biasp.as_ptr(),
            yp.as_ptr(),
            ns.as_ptr(),
            sks.as_ptr(),
            n as i32,
            m as i32,
            y_dtype as i32,
            st.raw(),
        ))
    }
    #[cfg(gb_no_cuda)]
    {
        let _ = (xf_bytes, off, xp, suhp, xhp, zp, svhp, biasp, yp, ns, sks, wks, regions, st);
        Err(CudaError(-1))
    }
}

/// The most rows [`forward_batch_plan`] groups into one launch: up to four 16-row decode passes (`NT = 1..=4`).
const PLAN_MAX_ROWS: usize = 64;

/// The workspace [`forward_batch_plan`] needs for `m` rows and `sk` splits: every layer's planned decode
/// workspace side by side, each 256-byte aligned. With `sk == 1` there are no split partials, so a layer's region
/// is only its rotated input.
pub fn batch_workspace_bytes_plan(layers: &[&Exl3Weights], m: usize, sk: usize) -> usize {
    layers.iter().map(|w| w.workspace_bytes_plan(m, sk).div_ceil(256) * 256).sum()
}

/// The decode path on `n` independent BF16 layers of one K at once with an explicit `(sk, wk)` plan, 1 <= m <= 64,
/// row invariant: one launch rotates every layer's input (`xs[i]` `[m, K]` by its own `suh`, into its own
/// workspace region; `gb_exl3_rotate_in_n` up to 16 rows, `gb_exl3_rotate_in_frag_n` above), then every layer's
/// decode runs as ONE launch of all their blocks (`gb_exl3_linear_grouped_plan`): with `sk == 1` each block
/// rotates and stores its rows straight into `ys[i]` (no partials, no finish launch), with `sk > 1` the partials
/// go to the workspace and `gb_exl3_rotate_out_sk_n` finishes every layer into `ys[i]`. A layer's bits are its own
/// [`Exl3Weights::forward_plan`]'s: every block does the single launch's arithmetic for its layer, row and
/// 128-column block. Layers of different K, k2, bits or codebook (or `m > 32`) fall back to one
/// [`Exl3Weights::forward_plan`] a layer. `xs` may repeat a buffer. Even `k2` only; asynchronous on `st`; `ws`
/// needs [`batch_workspace_bytes_plan`] bytes.
#[allow(clippy::too_many_arguments)]
pub fn forward_batch_plan(
    layers: &[&Exl3Weights],
    xs: &[&DevBuf],
    ys: &mut [&mut DevBuf],
    m: usize,
    sk: usize,
    wk: usize,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    let n = layers.len();
    let k = layers.first().map_or(0, |w| w.k);
    if n == 0
        || n > BATCH_MAX_LAYERS
        || xs.len() != n
        || ys.len() != n
        || m == 0
        || sk == 0
        || ws.bytes() < batch_workspace_bytes_plan(layers, m, sk)
    {
        return Err(INVALID);
    }
    let uniform = m <= PLAN_MAX_ROWS
        && layers.iter().all(|w| w.k == k && w.k2 % 2 == 0)
        && layers.iter().all(|w| w.k2 == layers[0].k2 && w.bits == layers[0].bits && w.codebook == layers[0].codebook);
    if !uniform {
        for (i, w) in layers.iter().enumerate() {
            w.forward_plan(xs[i], &mut *ys[i], m, sk, wk, &mut *ws, st)?;
        }
        return Ok(());
    }
    let (x_dtype, y_dtype) = (Dtype::BF16, Dtype::BF16);
    for (i, w) in layers.iter().enumerate() {
        if xs[i].bytes() < m * k * x_dtype.size() || ys[i].bytes() < m * w.n * y_dtype.size() {
            return Err(INVALID);
        }
    }
    let xf_bytes = |w: &Exl3Weights| ((m + 15) / 16 * 16 * w.k * 2).div_ceil(256) * 256; // the C xf_bytes
    let mut off = 0usize;
    let mut xp: Vec<*const core::ffi::c_void> = Vec::with_capacity(n);
    let mut suhp: Vec<*const core::ffi::c_void> = Vec::with_capacity(n);
    let mut xhp: Vec<*mut core::ffi::c_void> = Vec::with_capacity(n);
    let mut zp: Vec<*mut core::ffi::c_void> = Vec::with_capacity(n);
    let mut svhp: Vec<*const core::ffi::c_void> = Vec::with_capacity(n);
    let mut biasp: Vec<*const core::ffi::c_void> = Vec::with_capacity(n);
    let mut yp: Vec<*mut core::ffi::c_void> = Vec::with_capacity(n);
    let mut ns: Vec<i32> = Vec::with_capacity(n);
    let mut sks: Vec<i32> = Vec::with_capacity(n);
    for (i, w) in layers.iter().enumerate() {
        let bytes = w.workspace_bytes_plan(m, sk);
        if bytes == 0 {
            return Err(INVALID);
        }
        xp.push(xs[i].ptr() as *const _);
        suhp.push(w.suh.ptr() as *const _);
        xhp.push(ws.ptr_at(off));
        zp.push(if sk > 1 { ws.ptr_at(off + xf_bytes(w)) } else { core::ptr::null_mut() });
        svhp.push(w.svh.ptr() as *const _);
        biasp.push(w.bias.as_ref().map_or(core::ptr::null(), |b| b.ptr() as *const _));
        yp.push(ys[i].ptr());
        ns.push(w.n as i32);
        sks.push(sk as i32);
        off += bytes.div_ceil(256) * 256;
    }
    #[cfg(not(gb_no_cuda))]
    unsafe {
        if m <= 16 {
            CudaError::check(ffi::gb_exl3_rotate_in_n(
                xp.as_ptr(),
                x_dtype as i32,
                suhp.as_ptr(),
                xhp.as_ptr(),
                n as i32,
                m as i32,
                k as i32,
                st.raw(),
            ))?;
        } else {
            CudaError::check(ffi::gb_exl3_rotate_in_frag_n(
                xp.as_ptr(),
                x_dtype as i32,
                suhp.as_ptr(),
                xhp.as_ptr(),
                n as i32,
                m as i32,
                k as i32,
                st.raw(),
            ))?;
        }
        let tp: Vec<*const core::ffi::c_void> = layers.iter().map(|w| w.trellis.ptr() as *const _).collect();
        CudaError::check(ffi::gb_exl3_linear_grouped_plan(
            xhp.as_ptr(),
            tp.as_ptr(),
            ns.as_ptr(),
            svhp.as_ptr(),
            biasp.as_ptr(),
            yp.as_ptr(),
            zp.as_ptr(),
            n as i32,
            m as i32,
            k as i32,
            layers[0].bits as i32,
            codebook_code(layers[0].codebook),
            sk as i32,
            wk as i32,
            y_dtype as i32,
            st.raw(),
        ))?;
        if sk == 1 {
            return Ok(()); // the grouped blocks stored each layer's rows themselves
        }
        let cp: Vec<*const core::ffi::c_void> = zp.iter().map(|p| *p as *const _).collect();
        CudaError::check(ffi::gb_exl3_rotate_out_sk_n(
            cp.as_ptr(),
            svhp.as_ptr(),
            biasp.as_ptr(),
            yp.as_ptr(),
            ns.as_ptr(),
            sks.as_ptr(),
            n as i32,
            m as i32,
            y_dtype as i32,
            st.raw(),
        ))
    }
    #[cfg(gb_no_cuda)]
    {
        for (i, w) in layers.iter().enumerate() {
            w.forward_plan(xs[i], &mut *ys[i], m, sk, wk, &mut *ws, st)?;
        }
        let _ = (x_dtype, y_dtype, xf_bytes, off, xp, suhp, xhp, zp, svhp, biasp, yp, ns, sks);
        Ok(())
    }
}

/// The decode path on `n` independent BF16 layers of one K at once over inputs ALREADY rotated into the decode
/// kernel's layout, with an explicit `(sk, wk)` plan, 1 <= m <= 64: `xhs[i]` is `[m, K]` fp16 row-major (the
/// `rot_in` layout) up to 16 rows and the mma A-fragment order of the two to four 16-row tiles (the `rot_in_frag`
/// layout) above that, so no `rot_in` launch runs at all (the caller rotated the activations into it, via
/// `forward_plan_prerotated`'s contract). Every layer's decode runs as ONE launch of all their blocks
/// (`gb_exl3_linear_grouped_plan`) over those buffers: with `sk == 1` each block stores its rows straight into
/// `ys[i]` (no partials, no `Z` buffer and no finish launch), with `sk > 1` the partials go to `ws` and
/// `gb_exl3_rotate_out_sk_n` finishes every layer into `ys[i]`. A layer's bits are its own
/// [`Exl3Weights::forward_plan_prerotated`]'s (and so its [`Exl3Weights::forward_plan`]'s on the same rotated
/// input), bit for bit. Layers of different K, k2, bits or codebook fall back to one
/// [`Exl3Weights::forward_plan_prerotated`] a layer, which refuses more than 64 rows. `xhs` may repeat a buffer. Even `k2` only; asynchronous on
/// `st`; `ws` needs [`batch_workspace_bytes_plan`] bytes (the rotated-input part is unused; only the `sk > 1`
/// split partials are written, at the same layer offsets `forward_batch_plan` uses).
#[allow(clippy::too_many_arguments)]
pub fn forward_batch_plan_prerotated(
    layers: &[&Exl3Weights],
    xhs: &[&DevBuf],
    ys: &mut [&mut DevBuf],
    m: usize,
    sk: usize,
    wk: usize,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    let n = layers.len();
    let k = layers.first().map_or(0, |w| w.k);
    if n == 0
        || n > BATCH_MAX_LAYERS
        || xhs.len() != n
        || ys.len() != n
        || m == 0
        || sk == 0
        || ws.bytes() < batch_workspace_bytes_plan(layers, m, sk)
    {
        return Err(INVALID);
    }
    let uniform = m <= PLAN_MAX_ROWS
        && layers.iter().all(|w| w.k == k && w.k2 % 2 == 0)
        && layers.iter().all(|w| w.k2 == layers[0].k2 && w.bits == layers[0].bits && w.codebook == layers[0].codebook);
    if !uniform {
        for (i, w) in layers.iter().enumerate() {
            w.forward_plan_prerotated(xhs[i], &mut *ys[i], m, sk, wk, &mut *ws, st)?;
        }
        return Ok(());
    }
    let y_dtype = Dtype::BF16;
    for (i, w) in layers.iter().enumerate() {
        // the kernel reads whole 16-row tiles above 16 rows
        let xh_rows = if m > 16 { m.div_ceil(16) * 16 } else { m };
        if xhs[i].bytes() < xh_rows * k * 2 || ys[i].bytes() < m * w.n * y_dtype.size() {
            return Err(INVALID);
        }
    }
    let xf_bytes = |w: &Exl3Weights| ((m + 15) / 16 * 16 * w.k * 2).div_ceil(256) * 256; // the C xf_bytes
    let mut off = 0usize;
    let mut xhp: Vec<*mut core::ffi::c_void> = Vec::with_capacity(n);
    let mut zp: Vec<*mut core::ffi::c_void> = Vec::with_capacity(n);
    let mut svhp: Vec<*const core::ffi::c_void> = Vec::with_capacity(n);
    let mut biasp: Vec<*const core::ffi::c_void> = Vec::with_capacity(n);
    let mut yp: Vec<*mut core::ffi::c_void> = Vec::with_capacity(n);
    let mut ns: Vec<i32> = Vec::with_capacity(n);
    let mut sks: Vec<i32> = Vec::with_capacity(n);
    for (i, w) in layers.iter().enumerate() {
        let bytes = w.workspace_bytes_plan(m, sk);
        if bytes == 0 {
            return Err(INVALID);
        }
        // the caller's already-rotated input, never copied into the workspace
        xhp.push(xhs[i].ptr());
        zp.push(if sk > 1 { ws.ptr_at(off + xf_bytes(w)) } else { core::ptr::null_mut() });
        svhp.push(w.svh.ptr() as *const _);
        biasp.push(w.bias.as_ref().map_or(core::ptr::null(), |b| b.ptr() as *const _));
        yp.push(ys[i].ptr());
        ns.push(w.n as i32);
        sks.push(sk as i32);
        off += bytes.div_ceil(256) * 256;
    }
    #[cfg(not(gb_no_cuda))]
    unsafe {
        let tp: Vec<*const core::ffi::c_void> = layers.iter().map(|w| w.trellis.ptr() as *const _).collect();
        CudaError::check(ffi::gb_exl3_linear_grouped_plan(
            xhp.as_ptr(),
            tp.as_ptr(),
            ns.as_ptr(),
            svhp.as_ptr(),
            biasp.as_ptr(),
            yp.as_ptr(),
            zp.as_ptr(),
            n as i32,
            m as i32,
            k as i32,
            layers[0].bits as i32,
            codebook_code(layers[0].codebook),
            sk as i32,
            wk as i32,
            y_dtype as i32,
            st.raw(),
        ))?;
        if sk == 1 {
            return Ok(()); // the grouped blocks stored each layer's rows themselves
        }
        let cp: Vec<*const core::ffi::c_void> = zp.iter().map(|p| *p as *const _).collect();
        CudaError::check(ffi::gb_exl3_rotate_out_sk_n(
            cp.as_ptr(),
            svhp.as_ptr(),
            biasp.as_ptr(),
            yp.as_ptr(),
            ns.as_ptr(),
            sks.as_ptr(),
            n as i32,
            m as i32,
            y_dtype as i32,
            st.raw(),
        ))
    }
    #[cfg(gb_no_cuda)]
    {
        let _ = (y_dtype, xf_bytes, off, xhp, zp, svhp, biasp, yp, ns, sks, st, wk);
        Ok(())
    }
}

fn check_strips(n: usize, s0: usize, s1: usize) -> Result<(), CudaError> {
    if s1 <= s0 || s1 > n / 128 {
        return Err(INVALID);
    }
    Ok(())
}

impl Exl3Weights {
    /// The plan this layer's decode (and big) kernel reduces with: `plan_for(K, N)`.
    pub fn plan(&self) -> Result<Plan, CudaError> {
        decode_plan(self.k, self.n)
    }

    /// Workspace of [`forward_strip`](Self::forward_strip) over `strips` strips at `m` rows.
    pub fn strip_workspace_bytes(&self, strips: usize, m: usize) -> usize {
        let sk = self.plan().map_or(1, |p| p.0);
        ex_workspace_bytes(m, self.k, strips * 128, sk, false)
    }

    /// S1, decode path: y `[m, (s1 - s0) * 128]` = the columns of 128-column strips `[s0, s1)` of this layer, read in place, reduced with
    /// this layer's plan: bit for bit the full layer's columns, at any strip count and row count (1 ..= 128).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_strip(
        &self,
        s0: usize,
        s1: usize,
        x: &DevBuf,
        y: &mut DevBuf,
        m: usize,
        x_dtype: Dtype,
        y_dtype: Dtype,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        if self.k2 % 2 != 0 {
            return Err(CudaError(1));
        }
        check_strips(self.n, s0, s1)?;
        let n = (s1 - s0) * 128;
        if m == 0
            || m > MAX_DECODE_ROWS
            || x.bytes() < m * self.k * x_dtype.size()
            || y.bytes() < m * n * y_dtype.size()
            || ws.bytes() < self.strip_workspace_bytes(s1 - s0, m)
        {
            return Err(INVALID);
        }
        let (sk, wk) = self.plan()?;
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_exl3_linear_ex(
                x.ptr(),
                x_dtype as i32,
                self.trellis.ptr_at(s0 * 8 * 8 * self.bits * 4),
                self.n as i32,
                self.suh.ptr(),
                self.svh.ptr_at(s0 * 128 * 2),
                self.bias.as_ref().map_or(core::ptr::null(), |b| b.ptr_at(s0 * 128 * 2) as *const _),
                y.ptr(),
                y_dtype as i32,
                m as i32,
                self.k as i32,
                n as i32,
                self.bits as i32,
                codebook_code(self.codebook),
                sk as i32,
                wk as i32,
                core::ptr::null_mut(),
                ws.ptr(),
                ws.bytes(),
                st.raw(),
            ))
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (sk, wk, st);
            Err(CudaError(-1))
        }
    }

    /// S1, big path: [`forward_strip`](Self::forward_strip) for any row count (a prefill chunk), the strips read in place with this
    /// layer's plan; `ws` needs `big_workspace_bytes(m)` (the rotated input only).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_big_strip(
        &self,
        s0: usize,
        s1: usize,
        x: &DevBuf,
        y: &mut DevBuf,
        m: usize,
        x_dtype: Dtype,
        y_dtype: Dtype,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        if self.k2 % 2 != 0 {
            return Err(CudaError(1));
        }
        check_strips(self.n, s0, s1)?;
        let n = (s1 - s0) * 128;
        if m == 0
            || m > i32::MAX as usize / 128
            || x.bytes() < m * self.k * x_dtype.size()
            || y.bytes() < m * n * y_dtype.size()
            || ws.bytes() < self.big_workspace_bytes(m)
        {
            return Err(INVALID);
        }
        let (sk, wk) = self.plan()?;
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_exl3_linear_big_ex(
                x.ptr(),
                x_dtype as i32,
                self.trellis.ptr_at(s0 * 8 * 8 * self.bits * 4),
                self.n as i32,
                self.suh.ptr(),
                self.svh.ptr_at(s0 * 128 * 2),
                self.bias.as_ref().map_or(core::ptr::null(), |b| b.ptr_at(s0 * 128 * 2) as *const _),
                y.ptr(),
                y_dtype as i32,
                m as i32,
                self.k as i32,
                n as i32,
                self.bits as i32,
                codebook_code(self.codebook),
                sk as i32,
                wk as i32,
                ws.ptr(),
                ws.bytes(),
                st.raw(),
            ))
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (sk, wk, st);
            Err(CudaError(-1))
        }
    }

    /// The input columns `[k0, k1)` of the K splits `[s0, s1)` of this layer's plan (the columns a rank must hold to compute them).
    pub fn split_k_range(&self, s0: usize, s1: usize) -> Result<(usize, usize), CudaError> {
        let (sk, _) = self.plan()?;
        if s1 <= s0 || s1 > sk {
            return Err(INVALID);
        }
        let per = self.k / sk;
        Ok((s0 * per, s1 * per))
    }

    /// Workspace of [`forward_split_partials`](Self::forward_split_partials) over splits `[s0, s1)` at `m` rows.
    pub fn split_partials_workspace_bytes(&self, s0: usize, s1: usize, m: usize) -> usize {
        match self.split_k_range(s0, s1) {
            Ok((k0, k1)) => ex_workspace_bytes(m, k1 - k0, self.n, s1 - s0, true),
            Err(_) => 0,
        }
    }

    /// S2: the fp32 partials of the K splits `[s0, s1)` of this layer's plan into `z` from byte `z_off`: `[s1 - s0][m][N]`, split `s0` first
    /// (in a buffer laid out `[sk][m][N]`, `z_off = s0 * m * N * 4`). `x` `[m, k1 - k0]` holds the input columns of the range
    /// ([`split_k_range`](Self::split_k_range)), nothing else. Bit for bit the partials the full layer computes for those splits; nothing is
    /// finished (also for a one-split range). 1 ..= 128 rows.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_split_partials(
        &self,
        s0: usize,
        s1: usize,
        x: &DevBuf,
        x_dtype: Dtype,
        z: &mut DevBuf,
        z_off: usize,
        m: usize,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        if self.k2 % 2 != 0 {
            return Err(CudaError(1));
        }
        let (k0, k1) = self.split_k_range(s0, s1)?;
        let (_, wk) = self.plan()?;
        let kr = k1 - k0;
        if m == 0
            || m > MAX_DECODE_ROWS
            || x.bytes() < m * kr * x_dtype.size()
            || z.bytes() < z_off + (s1 - s0) * m * self.n * 4
            || z_off % 16 != 0
            || ws.bytes() < self.split_partials_workspace_bytes(s0, s1, m)
        {
            return Err(INVALID);
        }
        // the trellis rows of the range: tile rows are (N / 16) tiles of 16 * bits int16 apart
        let row_bytes = (self.n / 16) * 16 * self.bits * 2;
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_exl3_linear_ex(
                x.ptr(),
                x_dtype as i32,
                self.trellis.ptr_at((k0 / 16) * row_bytes),
                self.n as i32,
                self.suh.ptr_at(k0 * 2),
                self.svh.ptr(),
                core::ptr::null(),
                core::ptr::null_mut(),
                Dtype::F32 as i32,
                m as i32,
                kr as i32,
                self.n as i32,
                self.bits as i32,
                codebook_code(self.codebook),
                (s1 - s0) as i32,
                wk as i32,
                z.ptr_at(z_off),
                ws.ptr(),
                ws.bytes(),
                st.raw(),
            ))
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (row_bytes, wk, st);
            Err(CudaError(-1))
        }
    }

    /// y `[m, N]` from the partials of ALL `sk` splits of this layer's plan, `z` `[sk][m][N]` fp32 (gathered from the ranges): the decode
    /// path's second kernel (`rot_out`: the splits added in split order, then H / sqrt(128), * svh, + bias).
    pub fn finish_partials(&self, z: &DevBuf, m: usize, y: &mut DevBuf, y_dtype: Dtype, st: &Stream) -> Result<(), CudaError> {
        let (sk, _) = self.plan()?;
        self.finish_partials_sk(z, sk, m, y, y_dtype, st)
    }

    /// Like [`finish_partials`](Self::finish_partials), over an explicit `sk` split count (`1..=64`, e.g. `sk=1` after a pre-reduced f32 sum).
    pub fn finish_partials_sk(
        &self,
        z: &DevBuf,
        sk: usize,
        m: usize,
        y: &mut DevBuf,
        y_dtype: Dtype,
        st: &Stream,
    ) -> Result<(), CudaError> {
        if m == 0 || sk == 0 || sk > 64 || z.bytes() < sk * m * self.n * 4 || y.bytes() < m * self.n * y_dtype.size() {
            return Err(INVALID);
        }
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_exl3_rotate_out_sk(
                z.ptr(),
                self.svh.ptr(),
                self.bias.as_ref().map_or(core::ptr::null(), |b| b.ptr() as *const _),
                y.ptr(),
                y_dtype as i32,
                m as i32,
                self.n as i32,
                sk as i32,
                st.raw(),
            ))
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (sk, st);
            Err(CudaError(-1))
        }
    }

    /// S1, stored: a copy of some 128-column strips (`ranges`: ascending, disjoint, half-open, in strips) that keeps THIS layer's plan, so
    /// its columns are this layer's bit for bit at any strip count (no 64-strip floor, unlike [`select_strips`](Self::select_strips)).
    /// A rank that serves only its heads stores this and frees the parent.
    pub fn select_strips_planned(&self, ranges: &[(usize, usize)]) -> Result<PlannedExl3, CudaError> {
        let kept = cut_strips(self.n, ranges).ok_or(INVALID)?;
        let plan = self.plan()?;
        let st = Stream::new()?;
        let mut trellis = DevBuf::alloc((self.k / 16) * kept * 64 * self.k2 * 2)?;
        let mut suh = DevBuf::alloc(self.suh.bytes())?;
        let mut svh = DevBuf::alloc(kept * 128 * 2)?;
        let mut bias = match &self.bias {
            Some(_) => Some(DevBuf::alloc(kept * 128 * 2)?),
            None => None,
        };
        for c in strip_trellis_plan(self.k, self.n, self.k2, ranges) {
            trellis.copy_2d_from(c.dst_off, c.dst_pitch, &self.trellis, c.src_off, c.src_pitch, c.width, c.height, &st)?;
        }
        suh.copy_from(&self.suh, self.suh.bytes(), &st)?;
        for c in strip_vector_plan(ranges) {
            svh.copy_range_from(c.dst_off, &self.svh, c.src_off, c.width, &st)?;
            if let (Some(dst), Some(src)) = (bias.as_mut(), self.bias.as_ref()) {
                dst.copy_range_from(c.dst_off, src, c.src_off, c.width, &st)?;
            }
        }
        st.sync()?;
        let w = Exl3Weights {
            trellis,
            suh,
            svh,
            bias,
            k: self.k,
            n: kept * 128,
            bits: self.bits,
            k2: self.k2,
            codebook: self.codebook,
        };
        Ok(PlannedExl3 { w, plan })
    }
}

/// The strips a cut of an `n`-column layer keeps: `ranges` of 128-column strips, ascending, disjoint, half-open and non-empty, inside the
/// layer. `None` for anything else.
pub fn cut_strips(n: usize, ranges: &[(usize, usize)]) -> Option<usize> {
    let strips = n / 128;
    let mut at = 0usize;
    for &(lo, hi) in ranges {
        if lo < at || hi <= lo || hi > strips {
            return None;
        }
        at = hi;
    }
    let kept: usize = ranges.iter().map(|&(lo, hi)| hi - lo).sum();
    (n % 128 == 0 && kept > 0).then_some(kept)
}

/// Where a stored cut's trellis comes from in its parent's (`k x n`, `bits` wide): `(parent_offset, cut_offset, bytes)` runs, one per
/// k-tile row (`k / 16` of them) and range, in the parent's byte order, laid out as [`Exl3Weights::select_strips_planned`] lays out its copy
/// (each tile row the ranges' strips one after another). Pure: a loader places a rank's strips straight from the pack with it
/// (lane E, the GLM head split's rank strips), and the copy and the load give the same bytes at the same offsets.
pub fn cut_trellis_runs(k: usize, n: usize, bits: usize, ranges: &[(usize, usize)]) -> Option<Vec<(usize, usize, usize)>> {
    cut_strips(n, ranges)?;
    if k % 16 != 0 {
        return None;
    }
    let mut runs = Vec::with_capacity(k / 16 * ranges.len());
    let plan = strip_trellis_plan(k, n, 2 * bits, ranges);
    for row in 0..k / 16 {
        for c in &plan {
            runs.push((c.src_off + row * c.src_pitch, c.dst_off + row * c.dst_pitch, c.width));
        }
    }
    Some(runs)
}

/// [`cut_trellis_runs`] for a per-column fp16 vector of the layer (`svh`, a bias): one run a range.
pub fn cut_vector_runs(n: usize, ranges: &[(usize, usize)]) -> Option<Vec<(usize, usize, usize)>> {
    cut_strips(n, ranges)?;
    Some(strip_vector_plan(ranges).iter().map(|c| (c.src_off, c.dst_off, c.width)).collect())
}

/// A stored cut of a layer with its PARENT's plan (see the module docs): its columns are the parent's bit for bit.
pub struct PlannedExl3 {
    pub w: Exl3Weights,
    /// The parent's `(sk, wk)`.
    pub plan: Plan,
}

impl PlannedExl3 {
    /// A stored cut that is already on the device: `w` holds the kept strips of a `w.k x parent_n` layer laid out by [`cut_trellis_runs`] /
    /// [`cut_vector_runs`] (a rank that loaded only its strips, lane E's GLM rank strips), run with the parent's plan
    /// `plan_for(w.k, parent_n)`, so its columns are the parent's bit for bit, exactly as [`Exl3Weights::select_strips_planned`]'s copy.
    /// `w`'s buffers must be views of a block (the load regions): they are shared, not copied.
    pub fn of_loaded_cut(w: &Exl3Weights, parent_n: usize) -> Result<Self, CudaError> {
        if parent_n % 128 != 0 || w.n % 128 != 0 || w.n > parent_n || w.n == 0 {
            return Err(INVALID);
        }
        let share = |b: &DevBuf| -> Result<DevBuf, CudaError> {
            b.block().ok_or(INVALID)?;
            Ok(b.subview(0, b.bytes()))
        };
        let shared = Exl3Weights {
            trellis: share(&w.trellis)?,
            suh: share(&w.suh)?,
            svh: share(&w.svh)?,
            bias: match &w.bias {
                Some(b) => Some(share(b)?),
                None => None,
            },
            k: w.k,
            n: w.n,
            bits: w.bits,
            k2: w.k2,
            codebook: w.codebook,
        };
        Ok(Self { w: shared, plan: decode_plan(w.k, parent_n)? })
    }
}

impl PlannedExl3 {
    /// Decode workspace for `m` rows.
    pub fn workspace_bytes(&self, m: usize) -> usize {
        ex_workspace_bytes(m, self.w.k, self.w.n, self.plan.0, false)
    }

    /// Big-path workspace for `m` rows (the rotated input).
    pub fn big_workspace_bytes(&self, m: usize) -> usize {
        self.w.big_workspace_bytes(m)
    }

    /// Decode path (1 ..= 128 rows) with the parent's plan: y `[m, n]` = the parent's columns of the kept strips.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x: &DevBuf,
        y: &mut DevBuf,
        m: usize,
        x_dtype: Dtype,
        y_dtype: Dtype,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let w = &self.w;
        if w.k2 % 2 != 0 {
            return Err(CudaError(1));
        }
        if m == 0
            || m > MAX_DECODE_ROWS
            || x.bytes() < m * w.k * x_dtype.size()
            || y.bytes() < m * w.n * y_dtype.size()
            || ws.bytes() < self.workspace_bytes(m)
        {
            return Err(INVALID);
        }
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_exl3_linear_ex(
                x.ptr(),
                x_dtype as i32,
                w.trellis.ptr(),
                w.n as i32,
                w.suh.ptr(),
                w.svh.ptr(),
                w.bias.as_ref().map_or(core::ptr::null(), |b| b.ptr() as *const _),
                y.ptr(),
                y_dtype as i32,
                m as i32,
                w.k as i32,
                w.n as i32,
                w.bits as i32,
                codebook_code(w.codebook),
                self.plan.0 as i32,
                self.plan.1 as i32,
                core::ptr::null_mut(),
                ws.ptr(),
                ws.bytes(),
                st.raw(),
            ))
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = st;
            Err(CudaError(-1))
        }
    }

    /// [`PlannedExl3::forward_big`] with the blocks in bands of `band` strips ([`Exl3Weights::forward_big_banded`]). The same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_big_banded(
        &self,
        x: &DevBuf,
        y: &mut DevBuf,
        m: usize,
        x_dtype: Dtype,
        y_dtype: Dtype,
        band: usize,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        self.w.big_banded_as(self.plan, x, y, m, x_dtype, y_dtype, band, ws, st)
    }

    /// Big path (any row count) with the parent's plan.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_big(
        &self,
        x: &DevBuf,
        y: &mut DevBuf,
        m: usize,
        x_dtype: Dtype,
        y_dtype: Dtype,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let w = &self.w;
        if w.k2 % 2 != 0 {
            return Err(CudaError(1));
        }
        if m == 0
            || m > i32::MAX as usize / 128
            || x.bytes() < m * w.k * x_dtype.size()
            || y.bytes() < m * w.n * y_dtype.size()
            || ws.bytes() < self.big_workspace_bytes(m)
        {
            return Err(INVALID);
        }
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_exl3_linear_big_ex(
                x.ptr(),
                x_dtype as i32,
                w.trellis.ptr(),
                w.n as i32,
                w.suh.ptr(),
                w.svh.ptr(),
                w.bias.as_ref().map_or(core::ptr::null(), |b| b.ptr() as *const _),
                y.ptr(),
                y_dtype as i32,
                m as i32,
                w.k as i32,
                w.n as i32,
                w.bits as i32,
                codebook_code(w.codebook),
                self.plan.0 as i32,
                self.plan.1 as i32,
                ws.ptr(),
                ws.bytes(),
                st.raw(),
            ))
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = st;
            Err(CudaError(-1))
        }
    }
}
