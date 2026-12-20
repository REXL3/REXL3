//! Fast deep-position prefill attention for MiniCPM5-15B-A2.5B (`csrc/minicpm5_attn_prefill.cu`, with the exact
//! shallow-row companion in `csrc/minicpm5_attn_prefill_low.cu`).
//!
//! The scalar kernels of [`crate::minicpm5_attn`] are exact but row-serial over keys: their fixed order is the right
//! decode arithmetic and the arithmetic this family was first validated with, but it uses almost none of the GB10's
//! tensor-core throughput on a long prompt.  This module is the prefill-only second arithmetic.  A row at absolute
//! position [`FAST_FROM_POS`] or deeper is served by a bf16 tensor-core flash kernel (64-key tiles, 32,768-key splits,
//! fp32 accumulation and merge); a shallower row is served by an exact skip-aware transcription of the scalar
//! arithmetic.  The choice depends only on the row's absolute position, so a token's bits do not depend on
//! the prefill chunking, the other rows in the call, or their batch order.  Decode is not changed.
//!
//! The split is a quality contract, not an implementation accident: positions below 1,024 keep the pinned scalar bits
//! (including every shape pinned by `tests/minicpm5_attn.rs`), while deep positions use the tensor-core arithmetic whose
//! accuracy is pinned against the Tier A oracle and the host mirror in `tests/minicpm5_attn_prefill.rs`.

use crate::attention::{BlockTable, RowIndex};
use crate::minicpm5_attn::{self, KvPool, Q_ROW_ELEMS};
use crate::rt::{CudaError, DevBuf, Stream};
use core::ffi::c_void;

/// First absolute position (0-based) served by the tensor-core kernel.  Positions 0..=1023 keep the scalar bits.
pub const FAST_FROM_POS: usize = 1024;
/// Keys of one online-softmax tile in the tensor-core kernel.
pub const FLASH_TILE_KEYS: usize = 64;
/// Keys of one split partial in the tensor-core kernel.
pub const FLASH_SPLIT_KEYS: usize = 32768;
/// Rows served by one tensor-core CTA.
pub const FLASH_ROWS_PER_CTA: usize = 8;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_m5_attn_prefill_low(
            q: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            block_tables: *const c_void,
            seq_ids: *const c_void,
            positions: *const c_void,
            out: *mut c_void,
            ws: *mut c_void,
            n_rows: i32,
            max_blocks_per_seq: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5pf_attention(
            q: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            block_tables: *const c_void,
            seq_ids: *const c_void,
            positions: *const c_void,
            out: *mut c_void,
            ws: *mut c_void,
            n_rows: i32,
            max_blocks_per_seq: i32,
            row_blocks: i32,
            max_context: i32,
            from_pos: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5pf_attn_ws_bytes(rows: i32, max_context: i32) -> usize;
    }
}

fn i(v: usize) -> Result<i32, CudaError> {
    i32::try_from(v).map_err(|_| CudaError(1))
}

fn align256(x: usize) -> usize {
    x.div_ceil(256) * 256
}

/// Bytes of the tensor-core partials and row-block plan for `rows` rows and positions below `max_context`.
pub fn flash_workspace_bytes(rows: usize, max_context: usize) -> usize {
    if rows == 0 || max_context == 0 {
        return 0;
    }
    let splits = max_context.div_ceil(FLASH_SPLIT_KEYS).max(1);
    let pairs = rows * splits * minicpm5_attn::HEADS;
    align256(pairs * minicpm5_attn::HEAD_DIM * 4) + align256(pairs * 2 * 4) + align256((rows + 1) * 8)
}

/// Bytes of the scalar shallow-row partials.  They are time-overlaid with the flash partials: the scalar merge is
/// stream-launched before the flash kernels touch the same bytes.
pub fn low_workspace_bytes(rows: usize) -> usize {
    minicpm5_attn::decode_workspace_bytes(rows, FAST_FROM_POS)
}

/// Bytes a hybrid prefill launch needs in the worst case.  Workspace owners take the maximum of this value and their
/// decode need rather than adding them; `minicpm5_attn::attention_workspace_bytes` pins the exact production sizes.
pub fn hybrid_workspace_bytes(rows: usize, max_context: usize) -> usize {
    low_workspace_bytes(rows).max(flash_workspace_bytes(rows, max_context))
}

/// Conservative row-block bound for an all-deep row order, still grouped by the public eight-row constant.  The CUDA
/// kernel packs twelve rows into a CTA, so its device plan never exceeds this bound; extra CTAs in the oversized launch
/// grid exit on the plan count.  Rows may be grouped only while they are consecutive rows of one slot; shallow rows
/// cannot occur in an all-deep call.  Passing this bound to [`flash_deep_with_row_blocks`] avoids the large empty-CTA
/// tail of the `rows` upper bound: a contiguous 1,024-row prefill piece launches 128 CTAs per head/split, not 1,024.
pub fn deep_row_blocks(slots: &[i32]) -> usize {
    let mut blocks = 0usize;
    let mut at = 0usize;
    while at < slots.len() {
        let mut end = at + 1;
        while end < slots.len() && slots[end] == slots[at] {
            end += 1;
        }
        blocks += (end - at).div_ceil(FLASH_ROWS_PER_CTA);
        at = end;
    }
    blocks
}

/// The CUDA export's independent flash-layout size computation (a launch-time layout cross-check in tests).
pub fn ffi_flash_workspace_bytes(rows: usize, max_context: usize) -> usize {
    #[cfg(not(gb_no_cuda))]
    unsafe {
        ffi::gb_m5pf_attn_ws_bytes(rows as i32, max_context as i32)
    }
    #[cfg(gb_no_cuda)]
    {
        let _ = (rows, max_context);
        0
    }
}

/// Exact scalar attention for the rows below [`FAST_FROM_POS`]; deeper rows are skipped inside the kernels.
///
/// # Safety
/// All device pointers and shapes must be valid and stream ordering is the caller's, as for [`minicpm5_attn::prefill`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn low_exact(
    q: &DevBuf,
    pool: &KvPool,
    table: &BlockTable,
    idx: &RowIndex,
    out: &mut DevBuf,
    ws: &mut DevBuf,
    stream: &Stream,
) -> Result<(), CudaError> {
    let rows = idx.rows;
    assert!(q.bytes() >= rows * Q_ROW_ELEMS * 2, "Q input too small");
    assert!(out.bytes() >= rows * Q_ROW_ELEMS * 2, "output too small");
    assert!(ws.bytes() >= low_workspace_bytes(rows), "scalar shallow-row workspace too small");
    CudaError::check(ffi::gb_m5_attn_prefill_low(
        q.ptr() as *const c_void,
        pool.k.ptr() as *const c_void,
        pool.v.ptr() as *const c_void,
        table.buf.ptr() as *const c_void,
        idx.slot.ptr() as *const c_void,
        idx.pos.ptr() as *const c_void,
        out.ptr(),
        ws.ptr(),
        i(rows)?,
        i(table.max_blocks)?,
        stream.raw(),
    ))
}

/// Tensor-core attention for the rows at or beyond `from_pos`; shallower rows are skipped by every kernel.
///
/// `max_context` is the workspace's positional capacity and must cover every row's position.  It also sizes the split
/// launch.  The launch is stream-ordered but not synchronised here.
///
/// # Safety
/// All device pointers and shapes must be valid.  `ws` must be at least [`flash_workspace_bytes`] for `rows` and
/// `max_context` and must remain live until the stream consumes the launch.
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_deep(
    q: &DevBuf,
    pool: &KvPool,
    table: &BlockTable,
    idx: &RowIndex,
    out: &mut DevBuf,
    ws: &mut DevBuf,
    max_context: usize,
    from_pos: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    flash_deep_with_row_blocks(q, pool, table, idx, out, ws, max_context, from_pos, idx.rows.max(1), stream)
}

/// [`flash_deep`] with a host-computed upper bound on the plan kernel's row blocks.  `row_blocks` must be at least the
/// number of blocks the device plan will make; [`deep_row_blocks`] is exact for an all-deep row order.  A larger bound
/// is correct but launches empty CTAs, while a smaller bound is a caller bug and can skip rows.
///
/// # Safety
/// In addition to [`flash_deep`]'s requirements, the row-block bound must be valid for the rows in `idx`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_deep_with_row_blocks(
    q: &DevBuf,
    pool: &KvPool,
    table: &BlockTable,
    idx: &RowIndex,
    out: &mut DevBuf,
    ws: &mut DevBuf,
    max_context: usize,
    from_pos: usize,
    row_blocks: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    let rows = idx.rows;
    if rows == 0 {
        return Ok(());
    }
    assert!(q.bytes() >= rows * Q_ROW_ELEMS * 2, "Q input too small");
    assert!(out.bytes() >= rows * Q_ROW_ELEMS * 2, "output too small");
    assert!(max_context > 0, "flash workspace context is zero");
    assert!(row_blocks > 0 && row_blocks <= rows, "flash row-block bound outside 1..=rows");
    assert!(ws.bytes() >= flash_workspace_bytes(rows, max_context), "flash attention workspace too small");
    CudaError::check(ffi::gb_m5pf_attention(
        q.ptr() as *const c_void,
        pool.k.ptr() as *const c_void,
        pool.v.ptr() as *const c_void,
        table.buf.ptr() as *const c_void,
        idx.slot.ptr() as *const c_void,
        idx.pos.ptr() as *const c_void,
        out.ptr(),
        ws.ptr(),
        i(rows)?,
        i(table.max_blocks)?,
        i(row_blocks)?,
        i(max_context)?,
        i(from_pos)?,
        stream.raw(),
    ))
}

/// Full dense causal prefill by the positional hybrid: scalar bits below [`FAST_FROM_POS`], tensor-core bits at and
/// above it.  `max_context` must be greater than the threshold and cover every row position.  The two partial layouts
/// intentionally start at the same workspace address; the scalar merge is stream-ordered before the flash plan, so the
/// bytes are never live in both layouts at once.
///
/// # Safety
/// All device pointers and shapes must be valid.  The launch is stream-ordered but not synchronised here.
#[allow(clippy::too_many_arguments)]
pub unsafe fn prefill_hybrid(
    q: &DevBuf,
    pool: &KvPool,
    table: &BlockTable,
    idx: &RowIndex,
    out: &mut DevBuf,
    ws: &mut DevBuf,
    max_context: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    assert!(max_context > FAST_FROM_POS, "hybrid prefill needs a context above {FAST_FROM_POS}");
    assert!(ws.bytes() >= hybrid_workspace_bytes(idx.rows, max_context), "hybrid prefill workspace too small");
    low_exact(q, pool, table, idx, out, ws, stream)?;
    flash_deep(q, pool, table, idx, out, ws, max_context, FAST_FROM_POS, stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_and_tiles_are_absolute_boundaries() {
        assert_eq!(FAST_FROM_POS % FLASH_TILE_KEYS, 0);
        assert_eq!(FLASH_SPLIT_KEYS % FLASH_TILE_KEYS, 0);
        assert_eq!(FLASH_SPLIT_KEYS % minicpm5_attn::BLOCK_TOKENS, 0);
        assert_eq!(minicpm5_attn::BLOCK_TOKENS % FLASH_TILE_KEYS, 0);
    }

    #[test]
    fn deep_row_block_count_matches_the_plan_grouping_rule() {
        assert_eq!(deep_row_blocks(&[]), 0);
        assert_eq!(deep_row_blocks(&vec![0; 1]), 1);
        assert_eq!(deep_row_blocks(&vec![0; 8]), 1);
        assert_eq!(deep_row_blocks(&vec![0; 9]), 2);
        assert_eq!(deep_row_blocks(&vec![0; 1024]), 128);
        let mut mixed = vec![0i32; 7];
        mixed.extend([1i32; 9]);
        mixed.extend([0i32; 2]);
        assert_eq!(deep_row_blocks(&mixed), 1 + 2 + 1);
        assert_eq!(deep_row_blocks(&[0, 1, 0, 1, 0]), 5);
    }

    #[test]
    fn flash_workspace_formula_is_aligned_and_monotone() {
        assert_eq!(flash_workspace_bytes(0, 32_768), 0);
        assert_eq!(flash_workspace_bytes(1, 32_768) % 256, 0);
        assert!(flash_workspace_bytes(2, 32_769) > flash_workspace_bytes(2, 32_768));
        assert!(flash_workspace_bytes(2, 32_768) > flash_workspace_bytes(1, 32_768));
    }

    #[test]
    fn existing_decode_workspace_always_covers_the_hybrid_need_above_the_threshold() {
        for rows in [1usize, 2, 7, 64, 256] {
            for ctx in [1025usize, 4096, 8192, 8193, 65_536, 262_144, minicpm5_attn::MAX_POSITIONS] {
                assert!(
                    minicpm5_attn::decode_workspace_bytes(rows, ctx) >= hybrid_workspace_bytes(rows, ctx),
                    "rows {rows} ctx {ctx}: decode {} hybrid {}",
                    minicpm5_attn::decode_workspace_bytes(rows, ctx),
                    hybrid_workspace_bytes(rows, ctx)
                );
            }
        }
    }
}
