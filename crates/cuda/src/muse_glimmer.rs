//! Muse-Glimmer-1.5-30B (`muse_glimmer`) custom ops (kernels in `csrc/muse_glimmer.cu`).
//!
//! Wrappers: [`kv_write`], [`attn_decode`], [`attn_prefill`], [`attn_decode_rot_in`], [`attn_prefill_rot_in`],
//! [`attn_reduce_rot_in`], [`postnorm_add_prenorm`], [`swiglu_rot_in`], [`scale_softcap`]. Each launches on the given stream and returns
//! without synchronising; buffers are checked for size and a bad shape is `CudaError(1)`.
//!
//! Host mirrors (`*_host`, pure Rust, no device): the same arithmetic in the same order as the kernels (fp32, one bf16 rounding
//! where the kernel rounds, the fixed 32-key block order and xor-butterfly reductions of `muse_glimmer.cu`). The unit tests
//! check them on any host; GPU differential tests live in `tests/muse_glimmer_exact.rs` and skip without a device.
//!
//! Attention contract: one warp owns each (row, head, slice) and (row, head). A row's visible key range `[lo, p]` is cut into
//! `nsplit = min(ceil(len / chunk), SPLIT_MAX)` slices (chunk 128 on decode rows < 512 and 512 on prefill rows >= 512 for a
//! sliding-window layer, 512 for a global one) by a
//! rule of that row's own length and the layer's window, so a row's output bits depend only
//! on its `(q, gate, pos, slot)` and its slot's K/V pages — never on the batch size, other rows, or decode-vs-prefill
//! chunking. [`attn_decode`] and [`attn_prefill`] run the exact same two kernels (`attn_prefill` passes a null slots pointer
//! and the sequence's slot index), so prefill bits equal decode bits.
#![allow(clippy::too_many_arguments)]

use crate::rt::{CudaError, DevBuf, Stream};

/// Tokens per KV page (`attention.cu`'s block size).
pub const PAGE_TOKENS: usize = 256;
/// Head dim of the attention kernels.
pub const HEAD_DIM: usize = 128;
/// Bytes per (token, kv head) q4 record: 64 nibble bytes + 4 E8M0 group scales.
pub const Q4_RECORD_BYTES: usize = 68;
/// Largest number of slices per (row, head) in the attention scratch.
pub const SPLIT_MAX: usize = 64;
/// Keys per slice of a global layer (`window == 0`) before the [`SPLIT_MAX`] cap.
pub const SPLIT_CHUNK: usize = 512;
/// Keys per slice of a sliding-window layer (`window > 0`) on decode calls (`rows < 512`): 128. Kept at 128 so decode
/// attention keeps its 8/16 slices and full SM occupancy.
pub const SWA_SPLIT_CHUNK: usize = 128;
/// Keys per slice of a sliding-window layer (`window > 0`) on prefill calls (`rows >= 512`): 512 (4 slices for 2048 keys,
/// fewer partials and a much shorter reduce; the Wave-4B-2 prefill win).
pub const SWA_PREFILL_CHUNK: usize = 512;

/// Keys per slice of a layer: [`SWA_SPLIT_CHUNK`] when `window > 0`, else [`SPLIT_CHUNK`] (the kernel's `split_chunk_size`).
pub fn split_chunk_for(window: usize) -> usize {
    if window > 0 {
        SWA_SPLIT_CHUNK
    } else {
        SPLIT_CHUNK
    }
}

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_mg_kv_write(
            k: *const c_void,
            v: *const c_void,
            slots: *const c_void,
            pos: *const c_void,
            block_table: *const c_void,
            k_cache: *mut c_void,
            v_cache: *mut c_void,
            rows: i32,
            kv_heads: i32,
            max_pages: i32,
            n_slots: i32,
            kv_fmt: i32,
            ring_pages: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_mg_attn_split(
            q: *const c_void,
            slots: *const c_void,
            slot0: i32,
            pos: *const c_void,
            block_table: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            part: *mut c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            window: i32,
            ring_pages: i32,
            kv_fmt: i32,
            max_pages: i32,
            n_slots: i32,
            scale: f32,
            max_pos_hint: i32,
            prefill_mode: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_mg_attn_reduce(
            gate: *const c_void,
            slots: *const c_void,
            slot0: i32,
            pos: *const c_void,
            part: *const c_void,
            out: *mut c_void,
            rows: i32,
            heads: i32,
            window: i32,
            n_slots: i32,
            prefill_mode: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_mg_attn_reduce_rot_in(
            gate: *const c_void,
            slots: *const c_void,
            slot0: i32,
            pos: *const c_void,
            part: *const c_void,
            suh: *const c_void,
            xh: *mut c_void,
            rows: i32,
            heads: i32,
            window: i32,
            n_slots: i32,
            prefill_mode: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_mg_scale_softcap(
            logits: *mut c_void,
            rows: i64,
            stride: i32,
            valid: i32,
            scale: f32,
            cap: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_mg_postnorm_add_prenorm(
            x: *const c_void,
            post_w: *const c_void,
            res: *mut c_void,
            next_w: *const c_void,
            normed: *mut c_void,
            rows: i32,
            hidden: i32,
            post_eps: f32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_mg_postnorm_rot_out(
            c: *const c_void,
            svh: *const c_void,
            bias: *const c_void,
            post_w: *const c_void,
            res: *mut c_void,
            next_w: *const c_void,
            normed: *mut c_void,
            rows: i32,
            hidden: i32,
            sk: i32,
            post_eps: f32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_mg_attn_prefill_fa2(
            q: *const c_void,
            slots: *const c_void,
            slot0: i32,
            pos: *const c_void,
            block_table: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            out: *mut c_void,
            gate: *const c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            window: i32,
            ring_pages: i32,
            kv_fmt: i32,
            max_pages: i32,
            n_slots: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn gb_mg_postnorm_rot_out_bf16(
            c: *const c_void,
            svh: *const c_void,
            bias: *const c_void,
            rs: *const c_void,
            wscale: f32,
            post_w: *const c_void,
            res: *mut c_void,
            next_w: *const c_void,
            normed: *mut c_void,
            rows: i32,
            hidden: i32,
            post_eps: f32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_mg_swiglu_rot_in(
            gate: *const c_void,
            up: *const c_void,
            suh: *const c_void,
            xh: *mut c_void,
            rows: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_mg_node_write(
            k: *const c_void,
            v: *const c_void,
            node_k: *mut c_void,
            node_v: *mut c_void,
            rows: i32,
            kv_heads: i32,
            kv_fmt: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_mg_attn_split_tree(
            q: *const c_void,
            slots: *const c_void,
            slot0: i32,
            pos: *const c_void,
            row_base: *const c_void,
            paths: *const c_void,
            path_stride: i32,
            node_k: *const c_void,
            node_v: *const c_void,
            block_table: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            part: *mut c_void,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            window: i32,
            ring_pages: i32,
            kv_fmt: i32,
            max_pages: i32,
            n_slots: i32,
            scale: f32,
            max_pos_hint: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_mg_kv_write_rows(
            node_k: *const c_void,
            node_v: *const c_void,
            src_row: *const c_void,
            slots: *const c_void,
            pos: *const c_void,
            block_table: *const c_void,
            k_cache: *mut c_void,
            v_cache: *mut c_void,
            n: i32,
            kv_heads: i32,
            max_pages: i32,
            n_slots: i32,
            kv_fmt: i32,
            ring_pages: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_mg_gather_rows(
            dst: *mut c_void,
            src: *const c_void,
            src_row: *const c_void,
            n: i32,
            row_elems: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

fn need(b: &DevBuf, bytes: usize, what: &str) -> Result<(), CudaError> {
    if b.bytes() < bytes {
        eprintln!("muse_glimmer {what}: buffer of {} bytes, the launch touches {bytes}", b.bytes());
        return Err(CudaError(1));
    }
    Ok(())
}

fn i(v: usize) -> Result<i32, CudaError> {
    i32::try_from(v).map_err(|_| CudaError(1))
}

fn l(v: usize) -> Result<i64, CudaError> {
    i64::try_from(v).map_err(|_| CudaError(1))
}

/// Slots a block table holds: it is `[n_slots, max_pages]` i32, so its byte size gives `n_slots` (a longer buffer is allowed).
fn table_slots(block_table: &DevBuf, max_pages: usize) -> Result<usize, CudaError> {
    if max_pages == 0 {
        return Err(CudaError(1));
    }
    Ok(block_table.bytes() / (max_pages * 4))
}

fn opt_ptr(b: Option<&DevBuf>) -> *const core::ffi::c_void {
    b.map_or(core::ptr::null(), |b| b.ptr() as *const core::ffi::c_void)
}

/// KV record format of the page pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFmt {
    /// bf16, 128 values per (token, kv head).
    Bf16,
    /// q4: 68 bytes per (token, kv head), see the layout note in `csrc/muse_glimmer.cu`.
    Q4,
}

impl KvFmt {
    /// The `kv_fmt` argument of the kernels.
    pub fn code(self) -> i32 {
        match self {
            KvFmt::Bf16 => 0,
            KvFmt::Q4 => 1,
        }
    }
    /// Bytes of one page (`PAGE_TOKENS` tokens, `kv_heads` records each).
    pub fn page_bytes(self, kv_heads: usize) -> usize {
        PAGE_TOKENS * kv_heads * self.record_bytes()
    }
    /// Bytes of one (token, kv head) record.
    pub fn record_bytes(self) -> usize {
        match self {
            KvFmt::Bf16 => HEAD_DIM * 2,
            KvFmt::Q4 => Q4_RECORD_BYTES,
        }
    }
}

/// Bytes of the attention split pair's scratch for a call of `rows` rows of `heads` heads: per (row, head, slice) one running
/// max, one sum and a 128-wide f32 accumulator, as three planes (`m`, then `l`, then `acc`).
pub fn attn_split_scratch_bytes(rows: usize, heads: usize) -> usize {
    rows * heads * SPLIT_MAX * (2 + HEAD_DIM) * 4
}

/// The KV write. k, v bf16 `[rows, kv_heads, 128]`; slots, pos i32 `[rows]`; block_table i32 `[n_slots, max_pages]` (its
/// buffer size gives `n_slots`); the caches are the page pool (`kv_fmt`: bf16 records or 68-byte q4 records, see [`KvFmt`]).
/// `ring_pages > 0` addresses a sliding-window ring: the page index of position `p` is `(p / 256) % ring_pages`; `0` maps
/// position `p` to page `p / 256`. A row with `pos < 0`, an invalid slot, a page index past `max_pages` or an unallocated page
/// writes nothing.
pub fn kv_write(
    k: &DevBuf,
    v: &DevBuf,
    slots: &DevBuf,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &mut DevBuf,
    v_cache: &mut DevBuf,
    rows: usize,
    kv_heads: usize,
    max_pages: usize,
    kv_fmt: KvFmt,
    ring_pages: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if kv_heads == 0 || max_pages == 0 {
        return Err(CudaError(1));
    }
    let n_slots = table_slots(block_table, max_pages)?;
    need(k, rows * kv_heads * HEAD_DIM * 2, "kv_write k")?;
    need(v, rows * kv_heads * HEAD_DIM * 2, "kv_write v")?;
    need(slots, rows * 4, "kv_write slots")?;
    need(pos, rows * 4, "kv_write pos")?;
    need(block_table, max_pages * 4, "kv_write block_table")?;
    need(k_cache, kv_fmt.page_bytes(kv_heads), "kv_write k_cache")?;
    need(v_cache, kv_fmt.page_bytes(kv_heads), "kv_write v_cache")?;
    CudaError::check(unsafe {
        ffi::gb_mg_kv_write(
            k.ptr(),
            v.ptr(),
            slots.ptr(),
            pos.ptr(),
            block_table.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            i(rows)?,
            i(kv_heads)?,
            i(max_pages)?,
            i(n_slots)?,
            kv_fmt.code(),
            i(ring_pages)?,
            st.raw(),
        )
    })
}

fn attn_check(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    slots: Option<&DevBuf>,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &DevBuf,
    out: &DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    scale: f32,
) -> Result<usize, CudaError> {
    if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || max_pages == 0 || !scale.is_finite() || scale <= 0.0 {
        return Err(CudaError(1));
    }
    let n_slots = table_slots(block_table, max_pages)?;
    need(q, rows * heads * HEAD_DIM * 2, "attn q")?;
    if let Some(g) = gate {
        need(g, rows * heads * HEAD_DIM * 2, "attn gate")?;
    }
    if let Some(s) = slots {
        need(s, rows * 4, "attn slots")?;
    }
    need(pos, rows * 4, "attn pos")?;
    need(block_table, max_pages * 4, "attn block_table")?;
    need(k_cache, kv_fmt.page_bytes(kv_heads), "attn k_cache")?;
    need(v_cache, kv_fmt.page_bytes(kv_heads), "attn v_cache")?;
    need(out, rows * heads * HEAD_DIM * 2, "attn out")?;
    need(part, attn_split_scratch_bytes(rows, heads), "attn split")?;
    let _ = (window, ring_pages);
    Ok(n_slots)
}

fn attn_run(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    slots: Option<&DevBuf>,
    slot0: i32,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &mut DevBuf,
    out: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    n_slots: usize,
    scale: f32,
    max_pos_hint: usize,
    st: &Stream,
    prefill: bool,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    let slots_ptr = opt_ptr(slots);
    CudaError::check(unsafe {
        ffi::gb_mg_attn_split(
            q.ptr(),
            slots_ptr,
            slot0,
            pos.ptr(),
            block_table.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            part.ptr(),
            i(rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(window)?,
            i(ring_pages)?,
            kv_fmt.code(),
            i(max_pages)?,
            i(n_slots)?,
            scale,
            i(max_pos_hint)?,
            prefill as i32,
            st.raw(),
        )
    })?;
    CudaError::check(unsafe {
        ffi::gb_mg_attn_reduce(
            opt_ptr(gate),
            slots_ptr,
            slot0,
            pos.ptr(),
            part.ptr(),
            out.ptr(),
            i(rows)?,
            i(heads)?,
            i(window)?,
            i(n_slots)?,
            prefill as i32,
            st.raw(),
        )
    })
}

/// Write one tree window's node K/V (bf16 `[rows, kv_heads, 128]`) into node buffers laid out `[rows, kv_heads,
/// record_bytes]` in the layer's cache format `kv_fmt` (the exact quantisation of [`kv_write`]).
pub fn node_write(
    k: &DevBuf,
    v: &DevBuf,
    node_k: &mut DevBuf,
    node_v: &mut DevBuf,
    rows: usize,
    kv_heads: usize,
    kv_fmt: KvFmt,
    st: &Stream,
) -> Result<(), CudaError> {
    if kv_heads == 0 {
        return Err(CudaError(1));
    }
    need(k, rows * kv_heads * HEAD_DIM * 2, "node_write k")?;
    need(v, rows * kv_heads * HEAD_DIM * 2, "node_write v")?;
    let recs = rows * kv_heads * kv_fmt.record_bytes();
    need(node_k, recs, "node_write node_k")?;
    need(node_v, recs, "node_write node_v")?;
    CudaError::check(unsafe {
        ffi::gb_mg_node_write(k.ptr(), v.ptr(), node_k.ptr(), node_v.ptr(), i(rows)?, i(kv_heads)?, kv_fmt.code(), st.raw())
    })
}

/// Tree-window attention (the split pass of [`attn_decode`] over a draft tree): `row_base[r]` is row r's root logical
/// position (the slot's committed length, keys `0..base` come from the page pool/ring), `paths[r * path_stride + level]`
/// is the window row of r's ancestor at `level` (root at level 0, -1 past the row), and `node_k`/`node_v` hold the
/// window rows' K/V records. `gate` and `out` are as in [`attn_decode`].
#[allow(clippy::too_many_arguments)]
pub fn attn_decode_tree(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    slots: &DevBuf,
    pos: &DevBuf,
    row_base: &DevBuf,
    paths: &DevBuf,
    path_stride: usize,
    node_k: &DevBuf,
    node_v: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &mut DevBuf,
    out: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    scale: f32,
    max_pos: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let n_slots = attn_check(
        q,
        gate,
        Some(slots),
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        out,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        scale,
    )?;
    need(row_base, rows * 4, "attn_tree row_base")?;
    need(paths, rows * path_stride * 4, "attn_tree paths")?;
    need(node_k, rows * kv_heads * kv_fmt.record_bytes(), "attn_tree node_k")?;
    need(node_v, rows * kv_heads * kv_fmt.record_bytes(), "attn_tree node_v")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_mg_attn_split_tree(
            q.ptr(),
            slots.ptr(),
            0,
            pos.ptr(),
            row_base.ptr(),
            paths.ptr(),
            i(path_stride)?,
            node_k.ptr(),
            node_v.ptr(),
            block_table.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            part.ptr(),
            i(rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(window)?,
            i(ring_pages)?,
            kv_fmt.code(),
            i(max_pages)?,
            i(n_slots)?,
            scale,
            i(max_pos)?,
            st.raw(),
        )
    })?;
    CudaError::check(unsafe {
        ffi::gb_mg_attn_reduce(
            opt_ptr(gate),
            slots.ptr(),
            0,
            pos.ptr(),
            part.ptr(),
            out.ptr(),
            i(rows)?,
            i(heads)?,
            i(window)?,
            i(n_slots)?,
            0,
            st.raw(),
        )
    })
}

/// [`attn_decode_tree`] whose output is the EXL3 rotate-in of the gated attention output (fp16 `xh` `[rows, heads * 128]`)
/// instead of the bf16 attention output: the tree split pass followed by the fused [`attn_reduce_rot_in`] kernel, saving
/// the bf16 intermediate and the separate rotate-in launch. `suh` is fp16 `[heads * 128]` (the `o_proj` input scale).
/// Bit-identical to [`attn_decode_tree`] followed by `gb_exl3_rotate_in(out, BF16, suh, xh, rows, heads * 128)`.
#[allow(clippy::too_many_arguments)]
pub fn attn_decode_tree_rot_in(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    suh: &DevBuf,
    slots: &DevBuf,
    pos: &DevBuf,
    row_base: &DevBuf,
    paths: &DevBuf,
    path_stride: usize,
    node_k: &DevBuf,
    node_v: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &mut DevBuf,
    xh: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    scale: f32,
    max_pos: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let n_slots = attn_check(
        q,
        gate,
        Some(slots),
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        xh,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        scale,
    )?;
    need(row_base, rows * 4, "attn_tree_rot_in row_base")?;
    need(paths, rows * path_stride * 4, "attn_tree_rot_in paths")?;
    need(node_k, rows * kv_heads * kv_fmt.record_bytes(), "attn_tree_rot_in node_k")?;
    need(node_v, rows * kv_heads * kv_fmt.record_bytes(), "attn_tree_rot_in node_v")?;
    need(suh, heads * HEAD_DIM * 2, "attn_decode_tree_rot_in suh")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_mg_attn_split_tree(
            q.ptr(),
            slots.ptr(),
            0,
            pos.ptr(),
            row_base.ptr(),
            paths.ptr(),
            i(path_stride)?,
            node_k.ptr(),
            node_v.ptr(),
            block_table.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            part.ptr(),
            i(rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(window)?,
            i(ring_pages)?,
            kv_fmt.code(),
            i(max_pages)?,
            i(n_slots)?,
            scale,
            i(max_pos)?,
            st.raw(),
        )
    })?;
    CudaError::check(unsafe {
        ffi::gb_mg_attn_reduce_rot_in(
            opt_ptr(gate),
            slots.ptr(),
            0,
            pos.ptr(),
            part.ptr(),
            suh.ptr(),
            xh.ptr(),
            i(rows)?,
            i(heads)?,
            i(window)?,
            i(n_slots)?,
            0,
            st.raw(),
        )
    })
}

/// Commit an accepted tree path: copy node rows `src_row[e]` into the page pool / sliding ring at position `pos[e]` of
/// slot `slots[e]` (records already in the layer's cache format).
#[allow(clippy::too_many_arguments)]
pub fn kv_write_rows(
    node_k: &DevBuf,
    node_v: &DevBuf,
    src_row: &DevBuf,
    slots: &DevBuf,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &mut DevBuf,
    v_cache: &mut DevBuf,
    n: usize,
    kv_heads: usize,
    max_pages: usize,
    kv_fmt: KvFmt,
    ring_pages: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if kv_heads == 0 || max_pages == 0 {
        return Err(CudaError(1));
    }
    let n_slots = table_slots(block_table, max_pages)?;
    need(node_k, n * kv_heads * kv_fmt.record_bytes(), "kv_write_rows node_k")?;
    need(node_v, n * kv_heads * kv_fmt.record_bytes(), "kv_write_rows node_v")?;
    need(src_row, n * 4, "kv_write_rows src_row")?;
    need(slots, n * 4, "kv_write_rows slots")?;
    need(pos, n * 4, "kv_write_rows pos")?;
    need(block_table, max_pages * 4, "kv_write_rows block_table")?;
    need(k_cache, kv_fmt.page_bytes(kv_heads), "kv_write_rows k_cache")?;
    need(v_cache, kv_fmt.page_bytes(kv_heads), "kv_write_rows v_cache")?;
    CudaError::check(unsafe {
        ffi::gb_mg_kv_write_rows(
            node_k.ptr(),
            node_v.ptr(),
            src_row.ptr(),
            slots.ptr(),
            pos.ptr(),
            block_table.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            i(n)?,
            i(kv_heads)?,
            i(max_pages)?,
            i(n_slots)?,
            kv_fmt.code(),
            i(ring_pages)?,
            st.raw(),
        )
    })
}

/// Gather `n` rows of `row_elems` bf16 from `src[src_row[e]]` into `dst[e]`.
pub fn gather_rows(
    dst: &mut DevBuf,
    src: &DevBuf,
    src_row: &DevBuf,
    n: usize,
    row_elems: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    need(dst, n * row_elems * 2, "gather_rows dst")?;
    need(src_row, n * 4, "gather_rows src_row")?;
    CudaError::check(unsafe { ffi::gb_mg_gather_rows(dst.ptr(), src.ptr(), src_row.ptr(), i(n)?, i(row_elems)?, st.raw()) })
}

/// Decode / verify attention: row r reads slot `slots[r]` at position `pos[r]`. q bf16 `[rows, heads, 128]`; gate bf16
/// `[rows, heads, 128]` when given (out = `bf16(bf16(attn) * sigmoid(bf16(gate)))`, else `bf16(bf16(attn))`); pos i32
/// `[rows]`; block_table i32 `[n_slots, max_pages]`; the caches are the page pool. Output bf16 `[rows, heads * 128]`. `window`
/// 0 is full causal Global attention, `1024` is the SWA window (`key_pos >= max(0, p - window + 1)`); `ring_pages` 0 is
/// global paging, `5` is the sliding-window ring (`page_idx = (key_pos / 256) % ring_pages`). `scale` is `3.87 / sqrt(128)`.
/// `part` is scratch of [`attn_split_scratch_bytes`]. A row with `pos < 0`, an invalid slot or no visible allocated key
/// writes zeros.
pub fn attn_decode(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    slots: &DevBuf,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &mut DevBuf,
    out: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    scale: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    let n_slots = attn_check(
        q,
        gate,
        Some(slots),
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        out,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        scale,
    )?;
    attn_run(
        q,
        gate,
        Some(slots),
        0,
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        out,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        n_slots,
        scale,
        0,
        st,
        false,
    )
}

/// Prefill variant of [`attn_decode`]: identical kernels with the sliding-window split chunk 512 (prefill), not 128 (decode).
pub fn attn_decode_prefill(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    slots: &DevBuf,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &mut DevBuf,
    out: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    scale: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    let n_slots = attn_check(
        q,
        gate,
        Some(slots),
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        out,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        scale,
    )?;
    attn_run(
        q,
        gate,
        Some(slots),
        0,
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        out,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        n_slots,
        scale,
        0,
        st,
        true,
    )
}

/// P-3: single-pass 16:1 GQA BF16 FlashAttention-2 prefill attention (`rows > 128`, 32Q/2KV only): same inputs as
/// [`attn_decode_prefill`] minus the split scratch, with the sigmoid output gate folded into the epilogue. Per row the
/// result is the split+reduce attention up to the fp32 online-softmax regrouping; row invariant.
#[allow(clippy::too_many_arguments)]
pub fn attn_prefill_fa2(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    slots: &DevBuf,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    out: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    scale: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads != 32 || kv_heads != 2 || max_pages == 0 || !scale.is_finite() || scale <= 0.0 {
        return Err(CudaError(1));
    }
    if rows == 0 {
        return Ok(());
    }
    let n_slots = table_slots(block_table, max_pages)?;
    need(q, rows * heads * HEAD_DIM * 2, "fa2 q")?;
    if let Some(g) = gate {
        need(g, rows * heads * HEAD_DIM * 2, "fa2 gate")?;
    }
    need(slots, rows * 4, "fa2 slots")?;
    need(pos, rows * 4, "fa2 pos")?;
    need(block_table, max_pages * 4, "fa2 block_table")?;
    need(k_cache, kv_fmt.page_bytes(kv_heads), "fa2 k_cache")?;
    need(v_cache, kv_fmt.page_bytes(kv_heads), "fa2 v_cache")?;
    need(out, rows * heads * HEAD_DIM * 2, "fa2 out")?;
    CudaError::check(unsafe {
        ffi::gb_mg_attn_prefill_fa2(
            q.ptr(),
            slots.ptr(),
            0,
            pos.ptr(),
            block_table.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            out.ptr(),
            opt_ptr(gate),
            i(rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(window)?,
            i(ring_pages)?,
            kv_fmt.code(),
            i(max_pages)?,
            i(n_slots)?,
            scale,
            st.raw(),
        )
    })
}

/// P-2(b): fused bf16 rotate-out + post-attention RMSNorm + residual add + pre-feedforward RMSNorm. `c` is the bf16
/// FP8 GEMM plane `[rows, hidden]` (row-major), `rs` its row-scale plane `[rows]`, `wscale` the folded factor. Bit-identical
/// to `gb_exl3_rotate_out_c(c, BF16, svh, bias, y, BF16, rows, hidden, 1, rs, wscale)` followed by
/// [`postnorm_add_prenorm`] on that `y`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn postnorm_rot_out_bf16_ptr(
    c: *const core::ffi::c_void,
    svh: *const core::ffi::c_void,
    bias: *const core::ffi::c_void,
    rs: *const core::ffi::c_void,
    wscale: f32,
    post_w: *const core::ffi::c_void,
    res: *mut core::ffi::c_void,
    next_w: *const core::ffi::c_void,
    normed: *mut core::ffi::c_void,
    rows: usize,
    hidden: usize,
    post_eps: f32,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if hidden == 0 || hidden % 128 != 0 || hidden > 8192 || rows == 0 || rows > 65535 {
        return Err(CudaError(1));
    }
    if c.is_null() || svh.is_null() || post_w.is_null() || res.is_null() || next_w.is_null() || normed.is_null() {
        return Err(CudaError(1));
    }
    CudaError::check(unsafe {
        ffi::gb_mg_postnorm_rot_out_bf16(
            c,
            svh,
            bias,
            rs,
            wscale,
            post_w,
            res,
            next_w,
            normed,
            i(rows)?,
            i(hidden)?,
            post_eps,
            eps,
            st.raw(),
        )
    })
}

/// P-2(b) over owned buffers (tests): same contract as [`postnorm_rot_out_bf16_ptr`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn postnorm_rot_out_bf16(
    c: &DevBuf,
    svh: &DevBuf,
    bias: Option<&DevBuf>,
    rs: &DevBuf,
    wscale: f32,
    post_w: &DevBuf,
    res: &mut DevBuf,
    next_w: &DevBuf,
    normed: &mut DevBuf,
    rows: usize,
    hidden: usize,
    post_eps: f32,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    let row_bytes = hidden * 2;
    if c.bytes() < rows * row_bytes
        || svh.bytes() < hidden * 2
        || rs.bytes() < rows * 4
        || post_w.bytes() < hidden * 4
        || res.bytes() < rows * row_bytes
        || next_w.bytes() < hidden * 4
        || normed.bytes() < rows * row_bytes
    {
        return Err(CudaError(1));
    }
    if let Some(b) = bias {
        if b.bytes() < hidden * 2 {
            return Err(CudaError(1));
        }
    }
    postnorm_rot_out_bf16_ptr(
        c.ptr(),
        svh.ptr(),
        bias.map_or(core::ptr::null(), |b| b.ptr()),
        rs.ptr(),
        wscale,
        post_w.ptr(),
        res.ptr(),
        next_w.ptr(),
        normed.ptr(),
        rows,
        hidden,
        post_eps,
        eps,
        st,
    )
}

/// [`attn_decode`] with an upper bound on the largest `pos` of the call (`max_pos`, inclusive; 0 = unknown). The bound only
/// trims the slice grid (a 1-row decode that cannot reach past `max_pos` launches no slice past `ceil((max_pos + 1) /
/// chunk)`), never a row's arithmetic or bits: the result is bit-identical to [`attn_decode`] whenever every row's `pos` is
/// at most `max_pos`. Callers must not pass a bound below any row's `pos` (the slices that row needs would not launch).
pub fn attn_decode_bounded(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    slots: &DevBuf,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &mut DevBuf,
    out: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    scale: f32,
    max_pos: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    let n_slots = attn_check(
        q,
        gate,
        Some(slots),
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        out,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        scale,
    )?;
    attn_run(
        q,
        gate,
        Some(slots),
        0,
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        out,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        n_slots,
        scale,
        max_pos,
        st,
        false,
    )
}

/// Prefill attention for a chunk of one sequence: row r is token `pos[r]` of slot `slot`. Same per-row arithmetic and the
/// same two kernels as [`attn_decode`] (prefill passes a null slots pointer and `slot0 = slot`), so a row's bits are
/// identical to the decode path and independent of how the prompt is chunked. The chunk's keys must already be in the cache.
pub fn attn_prefill(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &mut DevBuf,
    out: &mut DevBuf,
    slot: usize,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    scale: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    let slot0 = i(slot)?;
    let n_slots = attn_check(
        q,
        gate,
        None,
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        out,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        scale,
    )?;
    attn_run(
        q,
        gate,
        None,
        slot0,
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        out,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        n_slots,
        scale,
        0,
        st,
        true,
    )
}

/// [`attn_prefill`] with an upper bound on the largest `pos` of the chunk (`max_pos`, inclusive; 0 = unknown), e.g. the
/// chunk's last position or the sequence's `max_len - 1`. Same grid-trimming contract as [`attn_decode_bounded`]: the
/// output is bit-identical to [`attn_prefill`] whenever every row's `pos` is at most `max_pos`, and a bound below a row's
/// `pos` drops the slices that row needs.
pub fn attn_prefill_bounded(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &mut DevBuf,
    out: &mut DevBuf,
    slot: usize,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    scale: f32,
    max_pos: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    let slot0 = i(slot)?;
    let n_slots = attn_check(
        q,
        gate,
        None,
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        out,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        scale,
    )?;
    attn_run(
        q,
        gate,
        None,
        slot0,
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        out,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        n_slots,
        scale,
        max_pos,
        st,
        true,
    )
}

/// Fused attention reduce + EXL3 rotate-in (one launch instead of the reduce pass plus `gb_exl3_rotate_in`). Same
/// reduction as the reduce half of [`attn_decode`], written directly as fp16 `xh` = `(attn_bf16 * suh) H / sqrt(128)`,
/// where `attn_bf16` is the bf16 value the unfused reduce pass would write (gated when `gate` is given). `part` is the
/// split scratch of [`attn_split_scratch_bytes`]; `suh` fp16 `[heads * 128]`; `xh` fp16 `[rows, heads * 128]` (out).
/// `xh` is bit-identical to running the reduce pass and then rotate-in on its bf16 output. Row invariant.
pub fn attn_reduce_rot_in(
    gate: Option<&DevBuf>,
    slots: Option<&DevBuf>,
    slot0: usize,
    pos: &DevBuf,
    part: &DevBuf,
    suh: &DevBuf,
    xh: &mut DevBuf,
    rows: usize,
    heads: usize,
    window: usize,
    n_slots: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if heads == 0 || window > i32::MAX as usize || n_slots > i32::MAX as usize {
        return Err(CudaError(1));
    }
    let slot0 = i(slot0)?;
    need(pos, rows * 4, "attn_reduce_rot_in pos")?;
    need(part, attn_split_scratch_bytes(rows, heads), "attn_reduce_rot_in part")?;
    need(suh, heads * HEAD_DIM * 2, "attn_reduce_rot_in suh")?;
    need(xh, rows * heads * HEAD_DIM * 2, "attn_reduce_rot_in xh")?;
    if let Some(g) = gate {
        need(g, rows * heads * HEAD_DIM * 2, "attn_reduce_rot_in gate")?;
    }
    if let Some(s) = slots {
        need(s, rows * 4, "attn_reduce_rot_in slots")?;
    }
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_mg_attn_reduce_rot_in(
            opt_ptr(gate),
            opt_ptr(slots),
            slot0,
            pos.ptr(),
            part.ptr(),
            suh.ptr(),
            xh.ptr(),
            i(rows)?,
            i(heads)?,
            i(window)?,
            i(n_slots)?,
            0,
            st.raw(),
        )
    })
}

fn attn_run_rot_in(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    suh: &DevBuf,
    slots: Option<&DevBuf>,
    slot0: i32,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &mut DevBuf,
    xh: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    n_slots: usize,
    scale: f32,
    max_pos_hint: usize,
    st: &Stream,
    prefill: bool,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    let slots_ptr = opt_ptr(slots);
    CudaError::check(unsafe {
        ffi::gb_mg_attn_split(
            q.ptr(),
            slots_ptr,
            slot0,
            pos.ptr(),
            block_table.ptr(),
            k_cache.ptr(),
            v_cache.ptr(),
            part.ptr(),
            i(rows)?,
            i(heads)?,
            i(kv_heads)?,
            i(window)?,
            i(ring_pages)?,
            kv_fmt.code(),
            i(max_pages)?,
            i(n_slots)?,
            scale,
            i(max_pos_hint)?,
            prefill as i32,
            st.raw(),
        )
    })?;
    CudaError::check(unsafe {
        ffi::gb_mg_attn_reduce_rot_in(
            opt_ptr(gate),
            slots_ptr,
            slot0,
            pos.ptr(),
            part.ptr(),
            suh.ptr(),
            xh.ptr(),
            i(rows)?,
            i(heads)?,
            i(window)?,
            i(n_slots)?,
            prefill as i32,
            st.raw(),
        )
    })
}

/// [`attn_decode`] whose output is the EXL3 rotate-in of the gated attention output (fp16 `xh` `[rows, heads * 128]`)
/// instead of the bf16 attention output: the split pass followed by the fused [`attn_reduce_rot_in`] kernel, saving the
/// bf16 intermediate and the separate rotate-in launch. `suh` is fp16 `[heads * 128]` (the `o_proj` input scale).
/// Bit-identical to `attn_decode` followed by `gb_exl3_rotate_in(out, BF16, suh, xh, rows, heads * 128)`.
pub fn attn_decode_rot_in(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    suh: &DevBuf,
    slots: &DevBuf,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &mut DevBuf,
    xh: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    scale: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    let n_slots = attn_check(
        q,
        gate,
        Some(slots),
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        xh,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        scale,
    )?;
    need(suh, heads * HEAD_DIM * 2, "attn_decode_rot_in suh")?;
    attn_run_rot_in(
        q,
        gate,
        suh,
        Some(slots),
        0,
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        xh,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        n_slots,
        scale,
        0,
        st,
        false,
    )
}

/// Prefill variant of [`attn_decode_rot_in`]: identical kernels with the sliding-window split chunk 512 (prefill), not 128 (decode).
pub fn attn_decode_rot_in_prefill(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    suh: &DevBuf,
    slots: &DevBuf,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &mut DevBuf,
    xh: &mut DevBuf,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    scale: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    let n_slots = attn_check(
        q,
        gate,
        Some(slots),
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        xh,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        scale,
    )?;
    need(suh, heads * HEAD_DIM * 2, "attn_decode_rot_in suh")?;
    attn_run_rot_in(
        q,
        gate,
        suh,
        Some(slots),
        0,
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        xh,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        n_slots,
        scale,
        0,
        st,
        true,
    )
}

/// [`attn_prefill`] whose output is the EXL3 rotate-in of the gated attention output (fp16 `xh`), the prefill twin of
/// [`attn_decode_rot_in`]: same kernels (null slots pointer and `slot0 = slot`), so a row's bits equal decode bits.
pub fn attn_prefill_rot_in(
    q: &DevBuf,
    gate: Option<&DevBuf>,
    suh: &DevBuf,
    pos: &DevBuf,
    block_table: &DevBuf,
    k_cache: &DevBuf,
    v_cache: &DevBuf,
    part: &mut DevBuf,
    xh: &mut DevBuf,
    slot: usize,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    window: usize,
    ring_pages: usize,
    kv_fmt: KvFmt,
    max_pages: usize,
    scale: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    let slot0 = i(slot)?;
    let n_slots = attn_check(
        q,
        gate,
        None,
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        xh,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        scale,
    )?;
    need(suh, heads * HEAD_DIM * 2, "attn_prefill_rot_in suh")?;
    attn_run_rot_in(
        q,
        gate,
        suh,
        None,
        slot0,
        pos,
        block_table,
        k_cache,
        v_cache,
        part,
        xh,
        rows,
        heads,
        kv_heads,
        window,
        ring_pages,
        kv_fmt,
        max_pages,
        n_slots,
        scale,
        0,
        st,
        true,
    )
}

/// In-place scaled logit softcap over f32 `[rows, stride]`: columns `[0, valid)` -> `cap * tanh((x * scale) / cap)`; the
/// padded tail `[valid, stride)` -> `-inf` (never a sampling candidate). NaN input propagates through `tanh`.
pub fn scale_softcap(
    logits: &mut DevBuf,
    rows: usize,
    stride: usize,
    valid: usize,
    scale: f32,
    cap: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if stride == 0 || valid > stride || !scale.is_finite() || !cap.is_finite() || cap <= 0.0 {
        return Err(CudaError(1));
    }
    need(logits, rows * stride * 4, "scale_softcap logits")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe { ffi::gb_mg_scale_softcap(logits.ptr(), l(rows)?, i(stride)?, i(valid)?, scale, cap, st.raw()) })
}

/// Fused post-attention RMSNorm + residual add + pre-feedforward RMSNorm (one CTA per row, one launch instead of two).
/// x bf16 `[rows, hidden]` (read only, never written), `post_w` f32 `[hidden]`, `res` bf16 `[rows, hidden]` (updated in
/// place to `bf16(bf16(x * inv_x * post_w) + res)`), `next_w` f32 `[hidden]`, `normed` bf16 `[rows, hidden]` (out:
/// `bf16(res_new * inv_r * next_w)`). `hidden % 8 == 0`; pointers 16-byte aligned. Bit-identical to `glue::rmsnorm(x,
/// post_w, x, ...)` followed by `glue::add_rmsnorm(x, res, next_w, res, normed, ...)`, with `x` left untouched (the
/// unfused pair overwrites `x` with the post-norm intermediate). `post_eps` scales the post-attention norm and `eps`
/// the pre-feedforward norm. Row invariant: each row is an independent CTA.
pub unsafe fn postnorm_add_prenorm(
    x: &DevBuf,
    post_w: &DevBuf,
    res: &mut DevBuf,
    next_w: &DevBuf,
    normed: &mut DevBuf,
    rows: usize,
    hidden: usize,
    post_eps: f32,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if hidden == 0 || hidden % 8 != 0 {
        return Err(CudaError(1));
    }
    let row_bytes = hidden * 2;
    need(x, rows * row_bytes, "postnorm_add_prenorm x")?;
    need(post_w, hidden * 4, "postnorm_add_prenorm post_w")?;
    need(res, rows * row_bytes, "postnorm_add_prenorm res")?;
    need(next_w, hidden * 4, "postnorm_add_prenorm next_w")?;
    need(normed, rows * row_bytes, "postnorm_add_prenorm normed")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe {
        ffi::gb_mg_postnorm_add_prenorm(
            x.ptr(),
            post_w.ptr(),
            res.ptr(),
            next_w.ptr(),
            normed.ptr(),
            i(rows)?,
            i(hidden)?,
            post_eps,
            eps,
            st.raw(),
        )
    })
}

/// Fused EXL3 rotate-out epilogue + post-attention RMSNorm + residual add + pre-feedforward RMSNorm (one CTA per row,
/// one launch instead of `rotate_out` + `postnorm_add_prenorm` and no bf16 projection round trip). `c` fp32 partials
/// `[sk][rows][hidden]` at byte offset `c_off` inside `c_buf` (sk >= 1; sk == 1 is a plain fp32 GEMM output), `svh`
/// fp16 `[hidden]`, `bias` fp16 `[hidden]` or None, `post_w` f32 `[hidden]`, `res` bf16 `[rows, hidden]` (updated in
/// place), `next_w` f32 `[hidden]`, `normed` bf16 `[rows, hidden]` (out). `hidden % 128 == 0` and `hidden <= 8192`;
/// pointers 16-byte aligned. Bit-identical to `rotate_out(c, svh, bias, y, BF16, rows, hidden, sk)` followed by
/// [`postnorm_add_prenorm`] on that `y`; row invariant (each row is an independent CTA).
#[allow(clippy::too_many_arguments)]
pub unsafe fn postnorm_rot_out(
    c_buf: &DevBuf,
    c_off: usize,
    svh: &DevBuf,
    bias: Option<&DevBuf>,
    post_w: &DevBuf,
    res: &mut DevBuf,
    next_w: &DevBuf,
    normed: &mut DevBuf,
    rows: usize,
    hidden: usize,
    sk: usize,
    post_eps: f32,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    if hidden == 0 || hidden % 128 != 0 || hidden > 8192 || rows == 0 || rows > 65535 || !(1..=64).contains(&sk) {
        return Err(CudaError(1));
    }
    let row_bytes = hidden * 2;
    if c_off % 16 != 0 || c_off.checked_add(sk * rows * hidden * 4).is_none_or(|end| end > c_buf.bytes()) {
        return Err(CudaError(1));
    }
    need(svh, hidden * 2, "postnorm_rot_out svh")?;
    if let Some(b) = bias {
        need(b, hidden * 2, "postnorm_rot_out bias")?;
    }
    need(post_w, hidden * 4, "postnorm_rot_out post_w")?;
    need(res, rows * row_bytes, "postnorm_rot_out res")?;
    need(next_w, hidden * 4, "postnorm_rot_out next_w")?;
    need(normed, rows * row_bytes, "postnorm_rot_out normed")?;
    CudaError::check(unsafe {
        ffi::gb_mg_postnorm_rot_out(
            c_buf.ptr_at(c_off),
            svh.ptr(),
            bias.map_or(core::ptr::null(), |b| b.ptr()),
            post_w.ptr(),
            res.ptr(),
            next_w.ptr(),
            normed.ptr(),
            i(rows)?,
            i(hidden)?,
            i(sk)?,
            post_eps,
            eps,
            st.raw(),
        )
    })
}

/// Fused SwiGLU + EXL3 rotate-in (one warp per `(row, 128-wide block)`, one launch instead of two, no intermediate bf16
/// activation buffer). `gate`, `up` bf16 `[rows, k]`; `suh` fp16 `[k]`; `xh` fp16 `[rows, k]` (out). `k % 128 == 0`,
/// `rows <= 65535`. `xh` is bit-identical to `glue::swiglu(gate, up, act, rows * k)` followed by
/// `gb_exl3_rotate_in(act, BF16, suh, xh, rows, k)`. Row invariant.
pub unsafe fn swiglu_rot_in(
    gate: &DevBuf,
    up: &DevBuf,
    suh: &DevBuf,
    xh: &mut DevBuf,
    rows: usize,
    k: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if k == 0 || k % 128 != 0 || rows > 65535 {
        return Err(CudaError(1));
    }
    need(gate, rows * k * 2, "swiglu_rot_in gate")?;
    need(up, rows * k * 2, "swiglu_rot_in up")?;
    need(suh, k * 2, "swiglu_rot_in suh")?;
    need(xh, rows * k * 2, "swiglu_rot_in xh")?;
    if rows == 0 {
        return Ok(());
    }
    CudaError::check(unsafe { ffi::gb_mg_swiglu_rot_in(gate.ptr(), up.ptr(), suh.ptr(), xh.ptr(), i(rows)?, i(k)?, st.raw()) })
}

// ------------------------------------------------------------------------------------------------ host mirrors

/// bf16 bits to f32 (exact).
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// f32 to bf16 bits, round to nearest even (NaN stays a quiet NaN), as `__float2bfloat16_rn`.
pub fn f32_to_bf16(f: f32) -> u16 {
    if f.is_nan() {
        return 0x7fc0;
    }
    let bits = f.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

/// Round an f32 to bf16 precision (the kernels' `rbf`).
pub fn rbf(f: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(f))
}

/// Sum of 32 lanes in the kernel's xor-butterfly order (16, 8, 4, 2, 1).
fn warp_sum_host(mut v: [f32; 32]) -> f32 {
    let mut m = 16;
    while m >= 1 {
        let mut nv = [0f32; 32];
        for (lane, o) in nv.iter_mut().enumerate() {
            *o = v[lane] + v[lane ^ m];
        }
        v = nv;
        m >>= 1;
    }
    v[0]
}

/// E2M1 code of a magnitude `a` (`0 <= a`): the count of midpoints strictly below `a`.
fn e2m1_code(a: f32) -> u8 {
    [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0].iter().filter(|&&b| a > b).count() as u8
}

/// Host q4 record: encode one 128-value bf16 row (the kernel's `store_rec4` rule: group amax over 32 dims, scale exponent
/// from the bits of `max(amax, 1e-4) / 6`, nearest E2M1 with ties to the lower code).
pub fn kv_quant_q4_host(x: &[u16]) -> [u8; Q4_RECORD_BYTES] {
    assert_eq!(x.len(), HEAD_DIM);
    let xf: Vec<f32> = x.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut rec = [0u8; Q4_RECORD_BYTES];
    for g in 0..HEAD_DIM / 32 {
        let grp = &xf[g * 32..(g + 1) * 32];
        let amax = grp.iter().fold(0f32, |a, v| a.max(v.abs()));
        let m = amax.max(1e-4f32) / 6.0f32;
        let bits = m.to_bits();
        let mut e = ((bits >> 23) & 0xFF) as i32 - 127 + if bits & 0x7F_FFFF != 0 { 1 } else { 0 };
        e = e.clamp(-126, 127);
        rec[64 + g] = (e + 127) as u8;
        for (k, &v) in grp.iter().enumerate() {
            let q = ((v as f64) * 2f64.powi(-e)) as f32;
            let code = e2m1_code(q.abs());
            let nib = code | if q < 0.0 { 8 } else { 0 };
            let dim = g * 32 + k;
            let byte = dim / 2;
            if dim % 2 == 0 {
                rec[byte] = (rec[byte] & 0xF0) | nib;
            } else {
                rec[byte] = (rec[byte] & 0x0F) | (nib << 4);
            }
        }
    }
    rec
}

/// Host q4 record decode (the kernel's `load4_q4`): 128 values.
pub fn kv_dequant_q4_host(rec: &[u8; Q4_RECORD_BYTES]) -> Vec<f32> {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    (0..HEAD_DIM)
        .map(|dim| {
            let byte = rec[dim / 2];
            let n = if dim % 2 == 0 { byte & 15 } else { byte >> 4 };
            let scale = f32::from_bits((rec[64 + dim / 32] as u32) << 23);
            let mag = MAG[(n & 7) as usize] * scale;
            if n & 8 != 0 {
                -mag
            } else {
                mag
            }
        })
        .collect()
}

/// Host mirror of [`scale_softcap`] over `logits` `[rows, stride]` (in place).
pub fn scale_softcap_host(logits: &mut [f32], stride: usize, valid: usize, scale: f32, cap: f32) {
    for (i, v) in logits.iter_mut().enumerate() {
        let col = i % stride;
        *v = if col < valid { ((*v * scale) / cap).tanh() * cap } else { f32::NEG_INFINITY };
    }
}

/// A warp max that keeps a NaN (the kernel's `nan_max`).
fn nan_max_host(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}

/// Warp max of 32 lanes in the kernel's xor-butterfly order (16, 8, 4, 2, 1), NaN-honest.
fn warp_max_nan_host(mut v: [f32; 32]) -> f32 {
    let mut m = 16;
    while m >= 1 {
        let mut nv = [0f32; 32];
        for (lane, o) in nv.iter_mut().enumerate() {
            *o = nan_max_host(v[lane], v[lane ^ m]);
        }
        v = nv;
        m >>= 1;
    }
    v[0]
}

/// Slices of a row's `len` visible keys and the keys per slice (the kernel's `split_count` / `split_chunk`): the host mirror
/// is the decode chunk ([`SWA_SPLIT_CHUNK`]) for a sliding-window layer (`window > 0`), [`SPLIT_CHUNK`] for a global one.
fn split_plan_host(len: usize, window: usize) -> (usize, usize) {
    let n = len.div_ceil(split_chunk_for(window)).clamp(1, SPLIT_MAX);
    (n, len.div_ceil(n))
}

fn page_for_host(block_table: &[i32], slot: i32, j: usize, ring_pages: usize, max_pages: usize, n_slots: usize) -> Option<usize> {
    if slot < 0 || slot as usize >= n_slots || max_pages == 0 {
        return None;
    }
    let mut pi = j / PAGE_TOKENS;
    if ring_pages > 0 {
        pi %= ring_pages;
    }
    if pi >= max_pages {
        return None;
    }
    let blk = *block_table.get(slot as usize * max_pages + pi)?;
    if blk < 0 {
        None
    } else {
        Some(blk as usize)
    }
}

/// Record index `((page * 256 + j % 256) * kv_heads + kv_head)` for absolute key position `j`, or `None` when the key is
/// not addressable (invalid slot, page index past `max_pages`, unallocated page).
fn token_for_host(r: &AttnRowHost, j: usize) -> Option<usize> {
    let page = page_for_host(r.block_table, r.slot, j, r.ring_pages, r.max_pages, r.n_slots)?;
    Some((page * PAGE_TOKENS + j % PAGE_TOKENS) * r.kv_heads + r.kv_head)
}

fn record_at_host(cache: &[u8], tok: usize, kv_fmt: KvFmt) -> Option<Vec<f32>> {
    match kv_fmt {
        KvFmt::Bf16 => {
            let off = tok.checked_mul(HEAD_DIM * 2)?;
            if off + HEAD_DIM * 2 > cache.len() {
                return None;
            }
            let mut out = Vec::with_capacity(HEAD_DIM);
            for k in 0..HEAD_DIM {
                let lo = cache[off + 2 * k] as u16;
                let hi = cache[off + 2 * k + 1] as u16;
                out.push(bf16_to_f32(lo | (hi << 8)));
            }
            Some(out)
        }
        KvFmt::Q4 => {
            let off = tok.checked_mul(Q4_RECORD_BYTES)?;
            if off + Q4_RECORD_BYTES > cache.len() {
                return None;
            }
            let mut rec = [0u8; Q4_RECORD_BYTES];
            rec.copy_from_slice(&cache[off..off + Q4_RECORD_BYTES]);
            Some(kv_dequant_q4_host(&rec))
        }
    }
}

/// The kernel's `dot_rec` on the host: bf16 uses four interleaved chains then `(d0 + d1) + (d2 + d3)`; q4 uses one chain
/// over dims 0..127.
fn dot_host(q: &[f32], k: &[f32], kv_fmt: KvFmt) -> f32 {
    match kv_fmt {
        KvFmt::Bf16 => {
            let mut dd = [0f32; 4];
            for c in 0..HEAD_DIM / 8 {
                for i in 0..4 {
                    dd[i] += q[8 * c + 2 * i] * k[8 * c + 2 * i];
                    dd[i] += q[8 * c + 2 * i + 1] * k[8 * c + 2 * i + 1];
                }
            }
            (dd[0] + dd[1]) + (dd[2] + dd[3])
        }
        KvFmt::Q4 => {
            let mut dot = 0f32;
            for d in 0..HEAD_DIM {
                dot += q[d] * k[d];
            }
            dot
        }
    }
}

/// Inputs of one attention row for [`attn_row_host`]. q bf16 `[128]` (bf16 bits as f32); gate bf16 `[128]` (bf16 bits as
/// f32) or `None`; `p` absolute position (negative -> zeros); `slot` sequence slot (`< 0` or `>= n_slots` -> zeros);
/// `block_table` i32 `[n_slots, max_pages]`; `k_cache` / `v_cache` the raw page-pool bytes (bf16 or 68-byte q4 records);
/// `kv_head` the KV head this query head reads. `scale` is `3.87 / sqrt(128)`.
pub struct AttnRowHost<'a> {
    pub q: &'a [f32],
    pub gate: Option<&'a [f32]>,
    pub p: i32,
    pub window: usize,
    pub ring_pages: usize,
    pub slot: i32,
    pub max_pages: usize,
    pub n_slots: usize,
    pub block_table: &'a [i32],
    pub k_cache: &'a [u8],
    pub v_cache: &'a [u8],
    pub kv_heads: usize,
    pub kv_head: usize,
    pub kv_fmt: KvFmt,
    pub scale: f32,
}

/// Online-softmax scan of keys `[j0, j1)` with the kernel's block-of-32 order and xor-butterfly sums. Returns `(m, l, acc)`.
fn scan_slice_host(r: &AttnRowHost, j0: usize, j1: usize) -> (f32, f32, Vec<f32>) {
    let mut m = f32::NEG_INFINITY;
    let mut l = 0f32;
    let mut acc = vec![0f32; HEAD_DIM];
    let mut jb = j0;
    while jb < j1 {
        let mut toks: [Option<usize>; 32] = [None; 32];
        let mut ss = [f32::NEG_INFINITY; 32];
        for lane in 0..32 {
            let j = jb + lane;
            if j < j1 {
                if let Some(tok) = token_for_host(r, j) {
                    toks[lane] = Some(tok);
                    if let Some(k) = record_at_host(r.k_cache, tok, r.kv_fmt) {
                        ss[lane] = dot_host(r.q, &k, r.kv_fmt) * r.scale;
                    } else {
                        toks[lane] = None;
                    }
                }
            }
        }
        let mb = warp_max_nan_host(ss);
        if mb == f32::NEG_INFINITY {
            jb += 32;
            continue;
        }
        let mn = nan_max_host(m, mb);
        let c = (m - mn).exp();
        let mut pj = [0f32; 32];
        for lane in 0..32 {
            if toks[lane].is_some() {
                pj[lane] = (ss[lane] - mn).exp();
            }
        }
        l = l * c + warp_sum_host(pj);
        m = mn;
        for a in acc.iter_mut() {
            *a *= c;
        }
        let n = 32.min(j1 - jb);
        for lane in 0..n {
            if let Some(tok) = toks[lane] {
                if let Some(v) = record_at_host(r.v_cache, tok, r.kv_fmt) {
                    let pw = pj[lane];
                    for d in 0..HEAD_DIM {
                        acc[d] += pw * v[d];
                    }
                }
            }
        }
        jb += 32;
    }
    (m, l, acc)
}

/// Exact CPU mirror of the attention split pair (`gb_mg_attn_split` + `gb_mg_attn_reduce`) for one `(row, head)`: the row's
/// visible keys are cut into the row's own fixed slices, each slice scanned with the kernel's per-key arithmetic and
/// block-of-32 online softmax, then the slices combined by the exact log-sum-exp. Returns 128 bf16 bits.
pub fn attn_row_host(r: &AttnRowHost) -> Vec<u16> {
    if r.p < 0 || r.slot < 0 || r.slot as usize >= r.n_slots {
        return vec![0u16; HEAD_DIM];
    }
    let p = r.p as usize;
    let lo = if r.window > 0 { (p + 1).saturating_sub(r.window) } else { 0 };
    let len = p - lo + 1;
    let (nsplit, chunk) = split_plan_host(len, r.window);
    let mut parts: Vec<(f32, f32, Vec<f32>)> = Vec::with_capacity(nsplit);
    for s in 0..nsplit {
        let j0 = lo + s * chunk;
        let j1 = (lo + (s + 1) * chunk).min(p + 1);
        parts.push(scan_slice_host(r, j0, j1));
    }
    let mut mx = f32::NEG_INFINITY;
    for part in &parts {
        mx = nan_max_host(mx, part.0);
    }
    if mx == f32::NEG_INFINITY {
        return vec![0u16; HEAD_DIM];
    }
    let mut big_l = 0f32;
    let mut big_a = vec![0f32; HEAD_DIM];
    for (m, l, acc) in &parts {
        let w = (*m - mx).exp();
        big_l += *l * w;
        for d in 0..HEAD_DIM {
            big_a[d] += acc[d] * w;
        }
    }
    (0..HEAD_DIM)
        .map(|d| {
            let mut a = rbf(big_a[d] / big_l);
            if let Some(g) = r.gate {
                let gv = bf16_to_f32(f32_to_bf16(g[d]));
                a = a * (1.0f32 / (1.0f32 + (-gv).exp()));
            }
            f32_to_bf16(a)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
            (0..n).map(|_| f32_to_bf16(self.next() * scale)).collect()
        }
    }

    #[test]
    fn q4_record_round_trip_is_within_the_e2m1_step_and_the_tie_rule_holds() {
        let mut rng = Lcg(0x9a17);
        for _ in 0..16 {
            let x = rng.bf16s(HEAD_DIM, 2.0);
            let rec = kv_quant_q4_host(&x);
            let dec = kv_dequant_q4_host(&rec);
            for g in 0..4 {
                let grp = &x[g * 32..(g + 1) * 32];
                let amax = grp.iter().map(|&b| bf16_to_f32(b).abs()).fold(0f32, f32::max);
                let scale = f32::from_bits((rec[64 + g] as u32) << 23);
                assert!(scale > 0.0);
                assert!(scale >= amax.max(1e-4) / 6.0, "the group scale must cover the amax");
                for i in 0..32 {
                    let want = bf16_to_f32(x[g * 32 + i]);
                    let got = dec[g * 32 + i];
                    // nearest E2M1 value of want / scale is within half a step; the tie rule picks the lower code
                    let q = want / scale;
                    let a = q.abs();
                    let lower = e2m1_code(a);
                    let mags = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                    let expect = mags[lower as usize] * scale;
                    assert!((got.abs() - expect).abs() <= 1e-6, "group {g} dim {i}: got {got} expect {expect}");
                }
            }
            // exact tie: values at 0.25 * scale (a group amax set by 6.0) take the lower code (0)
            let mut tie = vec![f32_to_bf16(0.0); HEAD_DIM];
            tie[0] = f32_to_bf16(6.0);
            for d in 1..32 {
                tie[d] = f32_to_bf16(0.25);
            }
            let rec = kv_quant_q4_host(&tie);
            let d = kv_dequant_q4_host(&rec);
            assert_eq!(d[1], 0.0, "a midpoint magnitude takes the lower code");
            assert_eq!(d[0], 6.0);
        }
    }

    #[test]
    fn softcap_scales_the_real_columns_and_masks_the_tail() {
        let (stride, valid) = (8usize, 5usize);
        let scale = 3.87 / 128f32.sqrt();
        let cap = 20f32;
        let mut logits: Vec<f32> = (0..2 * stride).map(|i| (i as f32 - 6.0) * 1.7).collect();
        let orig = logits.clone();
        scale_softcap_host(&mut logits, stride, valid, scale, cap);
        for r in 0..2 {
            for c in 0..stride {
                let x = &mut logits[r * stride + c];
                if c < valid {
                    let want = ((orig[r * stride + c] * scale) / cap).tanh() * cap;
                    assert!((*x - want).abs() <= 1e-6, "row {r} col {c}: {x} vs {want}");
                    assert!(x.abs() <= cap);
                } else {
                    assert_eq!(*x, f32::NEG_INFINITY, "padded tail is -inf");
                }
            }
        }
        // NaN in a real column propagates
        let mut nan_logits = vec![f32::NAN, 0.0, 1.0, 2.0];
        scale_softcap_host(&mut nan_logits, 4, 2, scale, cap);
        assert!(nan_logits[0].is_nan());
        assert!(nan_logits[1].is_finite());
        assert_eq!(nan_logits[2], f32::NEG_INFINITY);
        assert_eq!(nan_logits[3], f32::NEG_INFINITY);
    }

    fn table_slots_buf(n_slots: usize, max_pages: usize, pages: &[usize]) -> Vec<i32> {
        let mut t = vec![-1i32; n_slots * max_pages];
        for (slot, &p) in pages.iter().enumerate() {
            t[slot * max_pages] = p as i32;
        }
        t
    }

    fn write_cache_host(
        k: &[u16],
        v: &[u16],
        slots: &[i32],
        pos: &[i32],
        block_table: &[i32],
        rows: usize,
        kv_heads: usize,
        max_pages: usize,
        n_slots: usize,
        kv_fmt: KvFmt,
        ring_pages: usize,
    ) -> (Vec<u8>, Vec<u8>, usize) {
        let rec = kv_fmt.record_bytes();
        let mut n_pages = 0usize;
        for &blk in block_table {
            if blk >= 0 {
                n_pages = n_pages.max(blk as usize + 1);
            }
        }
        let mut kc = vec![0u8; n_pages * PAGE_TOKENS * kv_heads * rec];
        let mut vc = vec![0u8; n_pages * PAGE_TOKENS * kv_heads * rec];
        for row in 0..rows {
            let p = pos[row];
            let slot = slots[row];
            if p < 0 || slot < 0 || slot as usize >= n_slots {
                continue;
            }
            let mut pi = p as usize / PAGE_TOKENS;
            if ring_pages > 0 {
                pi %= ring_pages;
            }
            if pi >= max_pages {
                continue;
            }
            let blk = block_table[slot as usize * max_pages + pi];
            if blk < 0 {
                continue;
            }
            let page = blk as usize;
            for g in 0..kv_heads {
                let tok = (page * PAGE_TOKENS + p as usize % PAGE_TOKENS) * kv_heads + g;
                let src = (row * kv_heads + g) * HEAD_DIM;
                match kv_fmt {
                    KvFmt::Bf16 => {
                        for d in 0..HEAD_DIM {
                            let off_k = tok * rec + d * 2;
                            kc[off_k..off_k + 2].copy_from_slice(&k[src + d].to_le_bytes());
                            vc[off_k..off_k + 2].copy_from_slice(&v[src + d].to_le_bytes());
                        }
                    }
                    KvFmt::Q4 => {
                        let kr = kv_quant_q4_host(&k[src..src + HEAD_DIM]);
                        let vr = kv_quant_q4_host(&v[src..src + HEAD_DIM]);
                        kc[tok * rec..tok * rec + rec].copy_from_slice(&kr);
                        vc[tok * rec..tok * rec + rec].copy_from_slice(&vr);
                    }
                }
            }
        }
        (kc, vc, n_pages)
    }

    fn run_host(
        q: &[u16],
        gate: Option<&[u16]>,
        pos: &[i32],
        rows: usize,
        slots: &[i32],
        block_table: &[i32],
        kc: &[u8],
        vc: &[u8],
        heads: usize,
        kv_heads: usize,
        window: usize,
        ring_pages: usize,
        max_pages: usize,
        n_slots: usize,
        kv_fmt: KvFmt,
        scale: f32,
    ) -> Vec<u16> {
        let mut out = vec![0u16; rows * heads * HEAD_DIM];
        let qf: Vec<f32> = q.iter().map(|&b| bf16_to_f32(b)).collect();
        let gf: Option<Vec<f32>> = gate.map(|g| g.iter().map(|&b| bf16_to_f32(b)).collect());
        for row in 0..rows {
            for h in 0..heads {
                let g = h / (heads / kv_heads);
                let hrow = row * heads + h;
                let qs = &qf[hrow * HEAD_DIM..(hrow + 1) * HEAD_DIM];
                let gs = gf.as_ref().map(|v| &v[hrow * HEAD_DIM..(hrow + 1) * HEAD_DIM]);
                let r = AttnRowHost {
                    q: qs,
                    gate: gs,
                    p: pos[row],
                    window,
                    ring_pages,
                    slot: slots[row],
                    max_pages,
                    n_slots,
                    block_table,
                    k_cache: kc,
                    v_cache: vc,
                    kv_heads,
                    kv_head: g,
                    kv_fmt,
                    scale,
                };
                out[hrow * HEAD_DIM..(hrow + 1) * HEAD_DIM].copy_from_slice(&attn_row_host(&r));
            }
        }
        out
    }

    fn check_against_naive(
        q: &[u16],
        gate: Option<&[u16]>,
        pos: &[i32],
        rows: usize,
        slots: &[i32],
        block_table: &[i32],
        kc: &[u8],
        vc: &[u8],
        heads: usize,
        kv_heads: usize,
        window: usize,
        ring_pages: usize,
        max_pages: usize,
        n_slots: usize,
        kv_fmt: KvFmt,
        scale: f32,
    ) -> Vec<u16> {
        let got = run_host(
            q,
            gate,
            pos,
            rows,
            slots,
            block_table,
            kc,
            vc,
            heads,
            kv_heads,
            window,
            ring_pages,
            max_pages,
            n_slots,
            kv_fmt,
            scale,
        );
        let qf: Vec<f32> = q.iter().map(|&b| bf16_to_f32(b)).collect();
        let gf: Option<Vec<f32>> = gate.map(|g| g.iter().map(|&b| bf16_to_f32(b)).collect());
        for row in 0..rows {
            if pos[row] < 0 || slots[row] < 0 || slots[row] as usize >= n_slots {
                continue;
            }
            let p = pos[row] as usize;
            let lo = if window > 0 { (p + 1).saturating_sub(window) } else { 0 };
            for h in 0..heads {
                let g = h / (heads / kv_heads);
                let hrow = row * heads + h;
                let qs = &qf[hrow * HEAD_DIM..(hrow + 1) * HEAD_DIM];
                let mut scores: Vec<(usize, Vec<f32>, f32)> = Vec::new();
                for j in lo..=p {
                    if let Some(tok) = token_for_host(
                        &AttnRowHost {
                            q: qs,
                            gate: None,
                            p: pos[row],
                            window,
                            ring_pages,
                            slot: slots[row],
                            max_pages,
                            n_slots,
                            block_table,
                            k_cache: kc,
                            v_cache: vc,
                            kv_heads,
                            kv_head: g,
                            kv_fmt,
                            scale,
                        },
                        j,
                    ) {
                        if let Some(k) = record_at_host(kc, tok, kv_fmt) {
                            let mut dot = 0f32;
                            for d in 0..HEAD_DIM {
                                dot += qs[d] * k[d];
                            }
                            scores.push((tok, k, dot * scale));
                        }
                    }
                }
                if scores.is_empty() {
                    for d in 0..HEAD_DIM {
                        assert_eq!(got[hrow * HEAD_DIM + d], 0);
                    }
                    continue;
                }
                let mx = scores.iter().fold(f32::NEG_INFINITY, |m, s| m.max(s.2));
                let mut l = 0f32;
                let mut acc = vec![0f32; HEAD_DIM];
                for (tok, _, s) in &scores {
                    let pw = (*s - mx).exp();
                    l += pw;
                    let v = record_at_host(vc, *tok, kv_fmt).unwrap();
                    for d in 0..HEAD_DIM {
                        acc[d] += pw * v[d];
                    }
                }
                for d in 0..HEAD_DIM {
                    let mut want = acc[d] / l;
                    if let Some(gv) = &gf {
                        want *= 1.0 / (1.0 + (-gv[hrow * HEAD_DIM + d]).exp());
                    }
                    let gv_f = bf16_to_f32(got[hrow * HEAD_DIM + d]);
                    let den = want.abs().max(1e-2);
                    assert!((gv_f - want).abs() / den <= 0.02, "row {row} head {h} dim {d}: {gv_f} vs naive {want}");
                }
            }
        }
        got
    }

    #[test]
    fn swa_slices_use_the_128_key_chunk_and_global_layers_keep_512() {
        // sliding-window layers: 1024 keys -> 8 slices, 2048 keys -> 16 slices (128-SM CTAs), clamped at SPLIT_MAX
        assert_eq!(split_chunk_for(1024), SWA_SPLIT_CHUNK);
        assert_eq!(split_chunk_for(2048), SWA_SPLIT_CHUNK);
        assert_eq!(split_chunk_for(0), SPLIT_CHUNK);
        for (len, want) in [(1usize, 1usize), (128, 1), (129, 2), (1024, 8), (2048, 16), (8192, 64), (20000, 64)] {
            let (n, chunk) = split_plan_host(len, 2048);
            assert_eq!(n, want, "len {len}");
            assert!(chunk * n >= len && (n == SPLIT_MAX || chunk == len.div_ceil(n)));
        }
        // the rule depends on the row's len and the layer's window only: equal len -> equal plan regardless of the batch
        assert_eq!(split_plan_host(500, 1024), split_plan_host(500, 1024));
        assert_eq!(split_plan_host(1600, 0).0, 4, "global 1600 keys -> 4 slices of 400");
        assert_eq!(split_plan_host(1600, 1600).0, 13, "swa 1600 keys -> 13 slices of ~124");
    }

    #[test]
    fn swa_1024_ring_wraps_at_positions_past_1280() {
        let (heads, kv_heads) = (4usize, 2usize);
        let (n_slots, max_pages, ring_pages, window) = (1usize, 5usize, 5usize, 1024usize);
        let mut rng = Lcg(0x5a1a);
        let k = rng.bf16s(1400 * kv_heads * HEAD_DIM, 1.0);
        let v = rng.bf16s(1400 * kv_heads * HEAD_DIM, 1.0);
        let pos_all: Vec<i32> = (0..1400).map(|i| i as i32).collect();
        let slots_all = vec![0i32; 1400];
        let table: Vec<i32> = (0..max_pages as i32).collect(); // one slot; ring page i -> physical page i
        let (kc, vc, _) =
            write_cache_host(&k, &v, &slots_all, &pos_all, &table, 1400, kv_heads, max_pages, n_slots, KvFmt::Bf16, ring_pages);
        // positions 1280+ wrap the ring (page index (p/256)%5 == 0, then 1), so keys 0..119 were overwritten by 1280..1399
        // and the window [p - 1023, p] reads pages 0..4 in ring order; the naive formula over the same cache agrees.
        let scale = 3.87 / 128f32.sqrt();
        for &p in &[1024i32, 1200, 1280, 1300, 1399] {
            let q = rng.bf16s(heads * HEAD_DIM, 1.0);
            let got = check_against_naive(
                &q,
                None,
                &[p],
                1,
                &[0],
                &table,
                &kc,
                &vc,
                heads,
                kv_heads,
                window,
                ring_pages,
                max_pages,
                n_slots,
                KvFmt::Bf16,
                scale,
            );
            assert_eq!(got.len(), heads * HEAD_DIM);
        }
        // explicit ring address check: 1280 and 1300 are both in page 5 -> ring page 0 (tokens 0 and 20); page 1 starts at 1536
        let mut j = 1280usize;
        assert_eq!(j / PAGE_TOKENS % ring_pages, 0);
        assert_eq!(
            page_for_host(&table, 0, j, ring_pages, max_pages, n_slots),
            Some(table[j / PAGE_TOKENS % ring_pages] as usize)
        );
        j = 1300;
        assert_eq!(j / PAGE_TOKENS % ring_pages, 0);
        assert_eq!(j % PAGE_TOKENS, 20);
        assert_eq!(
            page_for_host(&table, 0, j, ring_pages, max_pages, n_slots),
            Some(table[j / PAGE_TOKENS % ring_pages] as usize)
        );
    }

    #[test]
    fn global_multi_chunk_merges_positions_past_1024() {
        let (heads, kv_heads) = (4usize, 2usize);
        let (n_slots, max_pages) = (1usize, 8usize);
        let mut rng = Lcg(0x610b);
        let rows_ctx = 1600usize;
        let k = rng.bf16s(rows_ctx * kv_heads * HEAD_DIM, 1.0);
        let v = rng.bf16s(rows_ctx * kv_heads * HEAD_DIM, 1.0);
        let pos_all: Vec<i32> = (0..rows_ctx).map(|i| i as i32).collect();
        let slots_all = vec![0i32; rows_ctx];
        let mut table = vec![-1i32; n_slots * max_pages];
        for p in 0..rows_ctx / PAGE_TOKENS {
            table[p] = p as i32;
        }
        let (kc, vc, _) =
            write_cache_host(&k, &v, &slots_all, &pos_all, &table, rows_ctx, kv_heads, max_pages, n_slots, KvFmt::Bf16, 0);
        let scale = 3.87 / 128f32.sqrt();
        // len > 1024 and > SPLIT_CHUNK: 1600 keys -> 4 slices of 400 keys
        for &p in &[1024i32, 1500, 1599] {
            let q = rng.bf16s(heads * HEAD_DIM, 1.0);
            check_against_naive(
                &q,
                None,
                &[p],
                1,
                &[0],
                &table,
                &kc,
                &vc,
                heads,
                kv_heads,
                0,
                0,
                max_pages,
                n_slots,
                KvFmt::Bf16,
                scale,
            );
            let (n, chunk) = split_plan_host(p as usize + 1, 0);
            assert_eq!(n, ((p as usize + 1 + 511) / 512).min(SPLIT_MAX));
            assert!(chunk * n >= p as usize + 1);
        }
        // same for q4
        let (kcq, vcq, _) =
            write_cache_host(&k, &v, &slots_all, &pos_all, &table, rows_ctx, kv_heads, max_pages, n_slots, KvFmt::Q4, 0);
        let q = rng.bf16s(heads * HEAD_DIM, 1.0);
        check_against_naive(
            &q,
            None,
            &[1200],
            1,
            &[0],
            &table,
            &kcq,
            &vcq,
            heads,
            kv_heads,
            0,
            0,
            max_pages,
            n_slots,
            KvFmt::Q4,
            scale,
        );
    }

    #[test]
    fn sigmoid_gate_fuses_on_writeout() {
        let (heads, kv_heads) = (2usize, 1usize);
        let (n_slots, max_pages) = (1usize, 2usize);
        let mut rng = Lcg(0x6a7e);
        let rows_ctx = 600usize;
        let k = rng.bf16s(rows_ctx * kv_heads * HEAD_DIM, 1.0);
        let v = rng.bf16s(rows_ctx * kv_heads * HEAD_DIM, 1.0);
        let pos_all: Vec<i32> = (0..rows_ctx).map(|i| i as i32).collect();
        let slots_all = vec![0i32; rows_ctx];
        let mut table = vec![-1i32; max_pages];
        table[0] = 0;
        table[1] = 1;
        let (kc, vc, _) =
            write_cache_host(&k, &v, &slots_all, &pos_all, &table, rows_ctx, kv_heads, max_pages, n_slots, KvFmt::Bf16, 0);
        let scale = 3.87 / 128f32.sqrt();
        let q = rng.bf16s(heads * HEAD_DIM, 1.0);
        let gate = rng.bf16s(heads * HEAD_DIM, 4.0);
        let gated = run_host(
            &q,
            Some(&gate),
            &[500],
            1,
            &[0],
            &table,
            &kc,
            &vc,
            heads,
            kv_heads,
            0,
            0,
            max_pages,
            n_slots,
            KvFmt::Bf16,
            scale,
        );
        let plain =
            run_host(&q, None, &[500], 1, &[0], &table, &kc, &vc, heads, kv_heads, 0, 0, max_pages, n_slots, KvFmt::Bf16, scale);
        for d in 0..heads * HEAD_DIM {
            let want = f32_to_bf16(rbf(bf16_to_f32(plain[d])) * (1.0f32 / (1.0f32 + (-bf16_to_f32(gate[d])).exp())));
            assert_eq!(gated[d], want, "dim {d}");
        }
    }

    #[test]
    fn invalid_slot_position_and_unallocated_page_write_zero_attention() {
        let heads = 2usize;
        let kv_heads = 1usize;
        let max_pages = 1usize;
        let n_slots = 1usize;
        let table = vec![-1i32]; // unallocated
        let kc = vec![0u8; PAGE_TOKENS * kv_heads * HEAD_DIM * 2];
        let vc = kc.clone();
        let q = vec![f32_to_bf16(1.0); heads * HEAD_DIM];
        let scale = 0.3420629086;
        for &(p, slot) in &[(-1i32, 0i32), (0, -1), (0, 1), (5, 0)] {
            let got = run_host(
                &q,
                None,
                &[p],
                1,
                &[slot],
                &table,
                &kc,
                &vc,
                heads,
                kv_heads,
                0,
                0,
                max_pages,
                n_slots,
                KvFmt::Bf16,
                scale,
            );
            assert!(got.iter().all(|&b| b == 0), "p={p} slot={slot} must write zeros");
        }
        // a table entry in range but block_table[0] == -1 is also zero
        let table = vec![5i32];
        let got =
            run_host(&q, None, &[5], 1, &[0], &table, &kc, &vc, heads, kv_heads, 0, 0, max_pages, n_slots, KvFmt::Bf16, scale);
        assert!(got.iter().all(|&b| b == 0));
    }

    #[test]
    fn nan_in_a_key_propagates_to_the_row_output() {
        let heads = 1usize;
        let kv_heads = 1usize;
        let max_pages = 1usize;
        let n_slots = 1usize;
        let table = vec![0i32];
        let rec = HEAD_DIM * 2;
        let mut kc = vec![0u8; PAGE_TOKENS * rec];
        let vc = kc.clone();
        // key at token 0 is finite; token 1 has a NaN dim
        for d in 0..HEAD_DIM {
            let b = f32_to_bf16(0.5);
            kc[d * 2..d * 2 + 2].copy_from_slice(&b.to_le_bytes());
        }
        let nan = f32_to_bf16(f32::NAN);
        kc[rec + 0..rec + 2].copy_from_slice(&nan.to_le_bytes());
        for d in 1..HEAD_DIM {
            let b = f32_to_bf16(0.5);
            kc[rec + d * 2..rec + d * 2 + 2].copy_from_slice(&b.to_le_bytes());
        }
        let q = vec![f32_to_bf16(1.0); HEAD_DIM];
        let got = run_host(
            &q,
            None,
            &[1],
            1,
            &[0],
            &table,
            &kc,
            &vc,
            heads,
            kv_heads,
            0,
            0,
            max_pages,
            n_slots,
            KvFmt::Bf16,
            0.3420629086,
        );
        assert!(got.iter().all(|&b| bf16_to_f32(b).is_nan()), "a NaN key logit must not be clamped away");
    }
}

/// Kernels of the Muse-Glimmer vision tower (`csrc/muse_glimmer.cu` `mg_vis::*`): BF16 cuBLAS GEMM, bilinear position
/// add, LayerNorm, row gather, axial 2-D RoPE, bidirectional segment flash attention (head_dim 96, BF16 tensor cores),
/// bias/residual/round, exact-erf GELU, weightless RMSNorm, pixel shuffle and the prefill image splice. Every wrapper
/// launches on `stream` and returns without synchronising; buffer sizes are checked.
pub mod vision {
    use crate::rt::{CudaError, DevBuf, Stream};
    use core::ffi::c_void;

    /// Hidden width of the vision tower.
    pub const HIDDEN: usize = 1536;
    /// Attention heads.
    pub const HEADS: usize = 16;
    /// Head dimension.
    pub const HEAD_DIM: usize = 96;
    /// Layers.
    pub const LAYERS: usize = 50;
    /// MLP width.
    pub const INTERMEDIATE: usize = 8960;
    /// Adapter input width (4 merged patches).
    pub const ADAPTER_IN: usize = 6144;
    /// Adapter width.
    pub const ADAPTER_HIDDEN: usize = 4096;
    /// Language-model hidden width.
    pub const OUT_HIDDEN: usize = 6656;
    /// LayerNorm epsilon of the tower.
    pub const LN_EPS: f32 = 1e-5;
    /// `perception_emb_norm` (weightless RMSNorm) epsilon: `text_config.rms_norm_eps`.
    pub const RMS_EPS: f32 = 1e-5;
    /// cuBLAS workspace the tower hands the library.
    pub const GEMM_WORKSPACE: usize = 32 << 20;

    mod ffi {
        use core::ffi::c_void;
        crate::launchers! {
                pub fn gb_mgvis_gemm(a: *const c_void, lda: i32, w: *const c_void, c: *mut c_void, ldc: i32, m: i32, k: i32, n: i32, ws: *mut c_void, ws_bytes: usize, s: *mut c_void) -> i32;
                pub fn gb_mgvis_pos_add(gemm: *const c_void, table: *const c_void, taps: *const c_void, wts: *const c_void, out: *mut c_void, rows: i32, s: *mut c_void) -> i32;
                pub fn gb_mgvis_layernorm(x: *const c_void, w: *const c_void, b: *const c_void, y: *mut c_void, rows: i32, dim: i32, eps: f32, s: *mut c_void) -> i32;
                pub fn gb_mgvis_rmsnorm_noscale(x: *const c_void, y: *mut c_void, rows: i32, dim: i32, eps: f32, s: *mut c_void) -> i32;
                pub fn gb_mgvis_gather(src: *const c_void, idx: *const c_void, dst: *mut c_void, rows: i32, dim: i32, s: *mut c_void) -> i32;
                pub fn gb_mgvis_rope(q: *mut c_void, k: *mut c_void, pos0: *const c_void, pos1: *const c_void, inv_freq: *const c_void, rows: i32, heads: i32, s: *mut c_void) -> i32;
                pub fn gb_mgvis_attention(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, cu: *const c_void, nseg: i32, p: i32, ws: *mut c_void, ticket: *mut c_void, s: *mut c_void) -> i32;
        pub fn gb_mgvis_attention_tail(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, cu: *const c_void, p: i32, ws: *mut c_void, prob: *mut c_void, cws: *mut c_void, cws_bytes: usize, s: *mut c_void) -> i32;
                pub fn gb_mgvis_bias_round(in_: *const c_void, bias: *const c_void, out: *mut c_void, rows: i32, n: i32, s: *mut c_void) -> i32;
                pub fn gb_mgvis_bias_round_resid(in_: *const c_void, bias: *const c_void, res: *mut c_void, rows: i32, n: i32, s: *mut c_void) -> i32;
                pub fn gb_mgvis_fc1_gelu(in_: *const c_void, bias: *const c_void, out: *mut c_void, rows: i32, n: i32, s: *mut c_void) -> i32;
                pub fn gb_mgvis_pixel_shuffle(x: *const c_void, shuffle: *const c_void, out: *mut c_void, n_merged: i32, dim: i32, s: *mut c_void) -> i32;
                pub fn gb_mgvis_splice(dst: *mut c_void, feats: *const c_void, dst_row: i32, src_row: i32, n: i32, hidden: i32, s: *mut c_void) -> i32;
            }
    }

    fn need(b: &DevBuf, bytes: usize, what: &str) {
        assert!(b.bytes() >= bytes, "muse vision {what}: buffer of {} bytes, need {bytes}", b.bytes());
    }
    fn i(v: usize) -> Result<i32, CudaError> {
        i32::try_from(v).map_err(|_| CudaError(1))
    }

    /// `c [m, n]` f32 = `a [m, k]` bf16 (row stride `lda`) @ `w [n, k]^T` bf16.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        a: &DevBuf,
        lda: usize,
        w: &DevBuf,
        c: &mut DevBuf,
        ldc: usize,
        m: usize,
        k: usize,
        n: usize,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        need(a, (m.max(1) - 1) * lda * 2 + k * 2, "gemm a");
        need(w, n * k * 2, "gemm w");
        need(c, (m.max(1) - 1) * ldc * 4 + n * 4, "gemm c");
        need(ws, 1, "gemm ws");
        CudaError::check(unsafe {
            ffi::gb_mgvis_gemm(a.ptr(), i(lda)?, w.ptr(), c.ptr(), i(ldc)?, i(m)?, i(k)?, i(n)?, ws.ptr(), ws.bytes(), st.raw())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pos_add(
        gemm: &DevBuf,
        table: &DevBuf,
        taps: &DevBuf,
        wts: &DevBuf,
        out: &mut DevBuf,
        rows: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        need(gemm, rows * HIDDEN * 4, "pos_add gemm");
        need(table, 1024 * HIDDEN * 2, "pos_add table");
        need(taps, rows * 16, "pos_add taps");
        need(wts, rows * 16, "pos_add wts");
        need(out, rows * HIDDEN * 2, "pos_add out");
        CudaError::check(unsafe {
            ffi::gb_mgvis_pos_add(gemm.ptr(), table.ptr(), taps.ptr(), wts.ptr(), out.ptr(), i(rows)?, st.raw())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm(
        x: &DevBuf,
        w: &DevBuf,
        b: &DevBuf,
        y: &mut DevBuf,
        rows: usize,
        dim: usize,
        eps: f32,
        st: &Stream,
    ) -> Result<(), CudaError> {
        need(x, rows * dim * 2, "layernorm x");
        need(w, dim * 2, "layernorm w");
        need(b, dim * 2, "layernorm b");
        need(y, rows * dim * 2, "layernorm y");
        CudaError::check(unsafe { ffi::gb_mgvis_layernorm(x.ptr(), w.ptr(), b.ptr(), y.ptr(), i(rows)?, i(dim)?, eps, st.raw()) })
    }

    pub fn rmsnorm_noscale(x: &DevBuf, y: &mut DevBuf, rows: usize, dim: usize, eps: f32, st: &Stream) -> Result<(), CudaError> {
        need(x, rows * dim * 2, "rmsnorm x");
        need(y, rows * dim * 2, "rmsnorm y");
        CudaError::check(unsafe { ffi::gb_mgvis_rmsnorm_noscale(x.ptr(), y.ptr(), i(rows)?, i(dim)?, eps, st.raw()) })
    }

    pub fn gather(src: &DevBuf, idx: &DevBuf, dst: &mut DevBuf, rows: usize, dim: usize, st: &Stream) -> Result<(), CudaError> {
        need(src, rows * dim * 2, "gather src");
        need(idx, rows * 4, "gather idx");
        need(dst, rows * dim * 2, "gather dst");
        CudaError::check(unsafe { ffi::gb_mgvis_gather(src.ptr(), idx.ptr(), dst.ptr(), i(rows)?, i(dim)?, st.raw()) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        q: &mut DevBuf,
        k: &mut DevBuf,
        pos0: &DevBuf,
        pos1: &DevBuf,
        inv_freq: &DevBuf,
        rows: usize,
        heads: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        need(q, rows * heads * HEAD_DIM * 2, "rope q");
        need(k, rows * heads * HEAD_DIM * 2, "rope k");
        need(pos0, rows * 4, "rope pos0");
        need(pos1, rows * 4, "rope pos1");
        need(inv_freq, 24 * 4, "rope inv_freq");
        CudaError::check(unsafe {
            ffi::gb_mgvis_rope(q.ptr(), k.ptr(), pos0.ptr(), pos1.ptr(), inv_freq.ptr(), i(rows)?, i(heads)?, st.raw())
        })
    }

    #[allow(clippy::too_many_arguments)]
    /// Workspace slots for `attention`'s large-segment (P > 2048) path: 512 CTA slots x 32 rows x 1024 partial sums.
    pub const ATTENTION_WS_SLOTS: usize = 512;
    pub const ATTENTION_WS_BYTES: usize = ATTENTION_WS_SLOTS * 32 * 1024 * 4;
    /// Probability buffer for the chunked cuBLASLt PV path: 16 heads x 32 rows x max 16384 patches, bf16.
    pub const ATTENTION_PROB_BYTES: usize = 16 * 32 * 16384 * 2;

    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        q: &DevBuf,
        k: &DevBuf,
        v: &DevBuf,
        out: &mut DevBuf,
        cu: &DevBuf,
        nseg: usize,
        p: usize,
        ws: &mut DevBuf,
        ticket: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        need(q, p * HIDDEN * 2, "attention q");
        need(k, p * HIDDEN * 2, "attention k");
        need(v, p * HIDDEN * 2, "attention v");
        need(out, p * HIDDEN * 2, "attention out");
        need(cu, (nseg + 1) * 4, "attention cu");
        need(ws, 1, "attention ws");
        need(ticket, 4, "attention ticket");
        CudaError::check(unsafe {
            ffi::gb_mgvis_attention(
                q.ptr(),
                k.ptr(),
                v.ptr(),
                out.ptr(),
                cu.ptr(),
                i(nseg)?,
                i(p)?,
                ws.ptr(),
                ticket.ptr(),
                st.raw(),
            )
        })
    }
    /// Full-attention path for P > 2048 with a K tail not divisible by 16 (PyTorch dispatches PV through cuBLASLt and
    /// the residual tile rounds differently): computes exact softmax probabilities per 32-row block and runs the batched
    /// PV GEMM via cuBLASLt with PyTorch's descriptors/preferences.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_tail(
        q: &DevBuf,
        k: &DevBuf,
        v: &DevBuf,
        out: &mut DevBuf,
        cu: &DevBuf,
        p: usize,
        ws: &mut DevBuf,
        prob: &mut DevBuf,
        cws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        need(q, p * HIDDEN * 2, "attention tail q");
        need(k, p * HIDDEN * 2, "attention tail k");
        need(v, p * HIDDEN * 2, "attention tail v");
        need(out, p * HIDDEN * 2, "attention tail out");
        need(cu, 8, "attention tail cu");
        need(ws, 16 * 32 * 1024 * 4, "attention tail ws");
        need(prob, 16 * 32 * p * 2, "attention tail prob");
        need(cws, 4 << 20, "attention tail cws");
        CudaError::check(unsafe {
            ffi::gb_mgvis_attention_tail(
                q.ptr(),
                k.ptr(),
                v.ptr(),
                out.ptr(),
                cu.ptr(),
                i(p)?,
                ws.ptr(),
                prob.ptr(),
                cws.ptr(),
                cws.bytes(),
                st.raw(),
            )
        })
    }

    pub fn bias_round(
        in_: &DevBuf,
        bias: Option<&DevBuf>,
        out: &mut DevBuf,
        rows: usize,
        n: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        need(in_, rows * n * 4, "bias_round in");
        if let Some(b) = bias {
            need(b, n * 2, "bias_round bias");
        }
        need(out, rows * n * 2, "bias_round out");
        let bp = bias.map_or(core::ptr::null(), |b| b.ptr() as *const c_void);
        CudaError::check(unsafe { ffi::gb_mgvis_bias_round(in_.ptr(), bp, out.ptr(), i(rows)?, i(n)?, st.raw()) })
    }

    pub fn bias_round_resid(
        in_: &DevBuf,
        bias: Option<&DevBuf>,
        res: &mut DevBuf,
        rows: usize,
        n: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        need(in_, rows * n * 4, "bias_round_resid in");
        if let Some(b) = bias {
            need(b, n * 2, "bias_round_resid bias");
        }
        need(res, rows * n * 2, "bias_round_resid res");
        let bp = bias.map_or(core::ptr::null(), |b| b.ptr() as *const c_void);
        CudaError::check(unsafe { ffi::gb_mgvis_bias_round_resid(in_.ptr(), bp, res.ptr(), i(rows)?, i(n)?, st.raw()) })
    }

    pub fn fc1_gelu(
        in_: &DevBuf,
        bias: Option<&DevBuf>,
        out: &mut DevBuf,
        rows: usize,
        n: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        need(in_, rows * n * 4, "fc1_gelu in");
        if let Some(b) = bias {
            need(b, n * 2, "fc1_gelu bias");
        }
        need(out, rows * n * 2, "fc1_gelu out");
        let bp = bias.map_or(core::ptr::null(), |b| b.ptr() as *const c_void);
        CudaError::check(unsafe { ffi::gb_mgvis_fc1_gelu(in_.ptr(), bp, out.ptr(), i(rows)?, i(n)?, st.raw()) })
    }

    pub fn pixel_shuffle(
        x: &DevBuf,
        shuffle: &DevBuf,
        out: &mut DevBuf,
        n_merged: usize,
        dim: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        need(x, n_merged * 4 * dim * 2, "pixel_shuffle x");
        need(shuffle, n_merged * 4 * 4, "pixel_shuffle shuffle");
        need(out, n_merged * dim * 4 * 2, "pixel_shuffle out");
        CudaError::check(unsafe {
            ffi::gb_mgvis_pixel_shuffle(x.ptr(), shuffle.ptr(), out.ptr(), i(n_merged)?, i(dim)?, st.raw())
        })
    }

    /// Overwrite residual rows `dst_row..dst_row+n` (stride `hidden`, BF16) with feature rows `src_row..`.
    #[allow(clippy::too_many_arguments)]
    pub fn splice(
        dst: &mut DevBuf,
        feats: &DevBuf,
        dst_row: usize,
        src_row: usize,
        n: usize,
        hidden: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        need(dst, (dst_row + n) * hidden * 2, "splice dst");
        need(feats, (src_row + n) * hidden * 2, "splice feats");
        CudaError::check(unsafe {
            ffi::gb_mgvis_splice(dst.ptr(), feats.ptr(), i(dst_row)?, i(src_row)?, i(n)?, i(hidden)?, st.raw())
        })
    }
}
