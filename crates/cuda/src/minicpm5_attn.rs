//! MiniCPM5-15B-A2.5B dense causal GQA attention (32 query heads, 2 KV heads, head dim 128).
//!
//! This module is independent of the existing Nemotron attention implementation: MiniCPM5 uses a 128-wide head and
//! stores one token of paged KV as `2 x 128` bf16 (`[kv_head][dim]`), 256 tokens per page.  The CUDA kernels in
//! `csrc/minicpm5_attn.cu` use fixed-order scalar fp32 arithmetic.  [`cpu::causal_gqa_ref`] is not a numerical
//! approximation or a torch-like reference written independently; it transcribes the kernels lane for lane, including
//! the butterfly reduction order, the bf16 rounding of softmax probabilities before PV, and the fp32 `exp` polynomial,
//! so bit equality with device output is the contract.

use crate::attention::{BlockTable, RowIndex};
use crate::rt::{CudaError, DevBuf, Stream};
use core::ffi::c_void;

/// Query heads per token/row.
pub const HEADS: usize = 32;
/// Key/value heads.
pub const KV_HEADS: usize = 2;
/// Head width.
pub const HEAD_DIM: usize = 128;
/// Tokens in one KV page. This is the same page size as the existing engine block tables.
pub const BLOCK_TOKENS: usize = 256;
/// Keys covered by one split/merge partial.
pub const CHUNK_KEYS: usize = 512;
/// MiniCPM5's configured causal context ceiling.
pub const MAX_POSITIONS: usize = 524_288;
/// `1/sqrt(128)` as the kernels use it.
pub const SCALE: f32 = 0.088_388_346;
/// bf16 elements in one token of KV (`2 x 128`).
pub const KV_ROW_ELEMS: usize = KV_HEADS * HEAD_DIM;
/// bf16 elements in one query/output row (`32 x 128`).
pub const Q_ROW_ELEMS: usize = HEADS * HEAD_DIM;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_m5_kv_write(
            k: *const c_void,
            v: *const c_void,
            k_cache: *mut c_void,
            v_cache: *mut c_void,
            block_tables: *const c_void,
            seq_ids: *const c_void,
            positions: *const c_void,
            n_rows: i32,
            max_blocks_per_seq: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_attn_decode(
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
            max_ctx_hint: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_m5_attn_prefill(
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
        pub fn gb_m5_attn_decode_ws_bytes(max_rows: i32, max_ctx: i32) -> usize;
    }
}

fn i(v: usize) -> Result<i32, CudaError> {
    i32::try_from(v).map_err(|_| CudaError(1))
}

fn align256(x: usize) -> usize {
    x.div_ceil(256) * 256
}

/// Workspace bytes for `rows` rows and positions below `max_context`: fp32 partial outputs plus fp32 `(m, l)` pairs.
pub fn decode_workspace_bytes(rows: usize, max_context: usize) -> usize {
    if rows == 0 || max_context == 0 {
        return 0;
    }
    let chunks = max_context.div_ceil(CHUNK_KEYS).max(1);
    let pairs = rows * chunks * HEADS;
    align256(pairs * HEAD_DIM * 4) + align256(pairs * 2 * 4)
}

/// Paged BF16 KV storage for this attention shape.
pub struct KvPool {
    pub k: DevBuf,
    pub v: DevBuf,
    pub n_blocks: usize,
    pub block_tokens: usize,
}

impl KvPool {
    pub fn block_bytes() -> usize {
        BLOCK_TOKENS * KV_ROW_ELEMS * 2
    }

    /// Uninitialized device storage for `n_blocks` pages.
    pub fn new(n_blocks: usize) -> Result<Self, CudaError> {
        let bytes = n_blocks * Self::block_bytes();
        Ok(Self { k: DevBuf::alloc(bytes)?, v: DevBuf::alloc(bytes)?, n_blocks, block_tokens: BLOCK_TOKENS })
    }

    /// Zeroed device storage for `n_blocks` pages (used by sparse long-context stress tests).
    pub fn zeroed(n_blocks: usize) -> Result<Self, CudaError> {
        let bytes = n_blocks * Self::block_bytes();
        Ok(Self { k: DevBuf::zeroed(bytes)?, v: DevBuf::zeroed(bytes)?, n_blocks, block_tokens: BLOCK_TOKENS })
    }

    pub fn capacity_tokens(&self) -> usize {
        self.n_blocks * self.block_tokens
    }
}

/// Bytes of one attention workspace that serves decode launches of up to `decode_rows` rows and prefill launches of up
/// to `prefill_rows` rows at positions below `max_context`.  The two uses never overlap in time, so the allocation is
/// the maximum, not the sum.  At a deep context the tensor-core prefill partials of 1,024 rows are approximately the
/// scalar decode partials of 64 rows (8,448 bytes larger at the full 524,288-position window), so wide prefill launches
/// fit in approximately the existing workspace reservation rather than scaling with the full 4,096-row prompt chunk.
pub fn attention_workspace_bytes(decode_rows: usize, prefill_rows: usize, max_context: usize) -> usize {
    let decode = decode_workspace_bytes(decode_rows, max_context);
    let prefill = if max_context > crate::minicpm5_attn_prefill::FAST_FROM_POS {
        crate::minicpm5_attn_prefill::hybrid_workspace_bytes(prefill_rows, max_context)
    } else {
        decode_workspace_bytes(prefill_rows, max_context)
    };
    decode.max(prefill)
}

/// Split/merge partial workspace. One allocation holds partial outputs followed by `(m, l)` pairs.  `rows` is the
/// decode launch capacity; a workspace made by [`AttnWorkspace::new_with_prefill_rows`] may accept wider prefill calls.
pub struct AttnWorkspace {
    buf: DevBuf,
    rows: usize,
    prefill_rows: usize,
    max_context: usize,
}

impl AttnWorkspace {
    pub fn new(rows: usize, max_context: usize) -> Result<Self, CudaError> {
        Self::new_with_prefill_rows(rows, rows, max_context)
    }

    /// One allocation for decode launches of `decode_rows` rows and prefill launches of `prefill_rows` rows.
    pub fn new_with_prefill_rows(decode_rows: usize, prefill_rows: usize, max_context: usize) -> Result<Self, CudaError> {
        let bytes = attention_workspace_bytes(decode_rows, prefill_rows, max_context);
        Ok(Self { buf: DevBuf::alloc(bytes.max(1))?, rows: decode_rows, prefill_rows, max_context })
    }

    pub fn bytes(&self) -> usize {
        self.buf.bytes()
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn prefill_rows(&self) -> usize {
        self.prefill_rows
    }
    pub fn max_context(&self) -> usize {
        self.max_context
    }

    /// The CUDA export's independent size computation (a launch-time layout cross-check in tests).
    pub fn ffi_decode_bytes(rows: usize, max_context: usize) -> usize {
        #[cfg(not(gb_no_cuda))]
        unsafe {
            ffi::gb_m5_attn_decode_ws_bytes(rows as i32, max_context as i32)
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (rows, max_context);
            0
        }
    }
}

/// Write one BF16 K row and one BF16 V row per input row into the paged pool.
///
/// Input rows are `[rows][2][128]` bf16 in row-major order; `idx` gives each row's slot and absolute token position.
///
/// # Safety
/// `k`, `v`, the cache planes, table and index must be live device allocations whose sizes match their shapes. The
/// caller orders this launch with the kernels that produce or consume those rows.
pub unsafe fn kv_write(
    k: &DevBuf,
    v: &DevBuf,
    pool: &KvPool,
    table: &BlockTable,
    idx: &RowIndex,
    stream: &Stream,
) -> Result<(), CudaError> {
    let rows = idx.rows;
    assert!(k.bytes() >= rows * KV_ROW_ELEMS * 2, "K input too small");
    assert!(v.bytes() >= rows * KV_ROW_ELEMS * 2, "V input too small");
    CudaError::check(ffi::gb_m5_kv_write(
        k.ptr() as *const c_void,
        v.ptr() as *const c_void,
        pool.k.ptr(),
        pool.v.ptr(),
        table.buf.ptr() as *const c_void,
        idx.slot.ptr() as *const c_void,
        idx.pos.ptr() as *const c_void,
        i(rows)?,
        i(table.max_blocks)?,
        stream.raw(),
    ))
}

/// Causal GQA for rows whose K/V at and before `pos` are already in `pool`.
///
/// `max_ctx_hint` is the split width. It must be at least `max(pos)+1` for correctness and at most the workspace's
/// construction context; using exactly `max(pos)+1` is most efficient. Output rows are `[rows][32][128]` bf16.
///
/// # Safety
/// All device pointers and shapes must be valid. The launch is stream-ordered but not synchronized here.
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode(
    q: &DevBuf,
    pool: &KvPool,
    table: &BlockTable,
    idx: &RowIndex,
    out: &mut DevBuf,
    ws: &mut AttnWorkspace,
    max_ctx_hint: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    let rows = idx.rows;
    assert!(q.bytes() >= rows * Q_ROW_ELEMS * 2, "Q input too small");
    assert!(out.bytes() >= rows * Q_ROW_ELEMS * 2, "output too small");
    assert!(max_ctx_hint > 0 && max_ctx_hint <= ws.max_context, "decode hint outside workspace context");
    assert!(rows <= ws.rows, "workspace row capacity exceeded");
    CudaError::check(ffi::gb_m5_attn_decode(
        q.ptr() as *const c_void,
        pool.k.ptr() as *const c_void,
        pool.v.ptr() as *const c_void,
        table.buf.ptr() as *const c_void,
        idx.slot.ptr() as *const c_void,
        idx.pos.ptr() as *const c_void,
        out.ptr(),
        ws.buf.ptr(),
        i(rows)?,
        i(table.max_blocks)?,
        i(max_ctx_hint)?,
        stream.raw(),
    ))
}

/// Dense causal prefill attention. K/V for every row must already have been written to the cache; keys beyond each
/// row's causal position are masked rather than read. This makes chunked prefill deterministic and row-invariant.
///
/// For a workspace whose context crosses [`crate::minicpm5_attn_prefill::FAST_FROM_POS`] this is the hybrid positional
/// arithmetic of [`crate::minicpm5_attn_prefill`]: scalar bit-exact rows below position 1,024 and the bf16 tensor-core
/// flash kernel at and above it. The positional split is what keeps chunked prefill invariant; it is intentionally not
/// bit-identical to decode at deep positions. At or below the threshold this remains exactly the old fixed-order scalar
/// prefill (including the capacity-shaped launch below), so the pinned small-shape bits are unchanged.
///
/// # Safety
/// All device pointers and shapes must be valid. The launch is stream-ordered but not synchronized here.
pub unsafe fn prefill(
    q: &DevBuf,
    pool: &KvPool,
    table: &BlockTable,
    idx: &RowIndex,
    out: &mut DevBuf,
    ws: &mut AttnWorkspace,
    stream: &Stream,
) -> Result<(), CudaError> {
    prefill_with_context(q, pool, table, idx, out, ws, ws.max_context, stream)
}

/// [`prefill`] whose launch is shaped for `launch_context` rather than the workspace's whole positional capacity.
/// This changes only the number of empty split/chunk CTAs: tile and split boundaries are absolute, so the output bits
/// are the same.  `launch_context` must cover every row position and must not exceed the workspace capacity.
///
/// # Safety
/// All device pointers and shapes must be valid. The launch is stream-ordered but not synchronized here.
#[allow(clippy::too_many_arguments)]
pub unsafe fn prefill_with_context(
    q: &DevBuf,
    pool: &KvPool,
    table: &BlockTable,
    idx: &RowIndex,
    out: &mut DevBuf,
    ws: &mut AttnWorkspace,
    launch_context: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    let rows = idx.rows;
    assert!(q.bytes() >= rows * Q_ROW_ELEMS * 2, "Q input too small");
    assert!(out.bytes() >= rows * Q_ROW_ELEMS * 2, "output too small");
    assert!(rows <= ws.prefill_rows, "workspace prefill row capacity exceeded");
    assert!(launch_context > 0 && launch_context <= ws.max_context, "prefill hint outside workspace context");
    if launch_context > crate::minicpm5_attn_prefill::FAST_FROM_POS {
        return crate::minicpm5_attn_prefill::prefill_hybrid(q, pool, table, idx, out, &mut ws.buf, launch_context, stream);
    }
    let capacity = table.max_blocks.checked_mul(BLOCK_TOKENS).ok_or(CudaError(1))?;
    let rc = if capacity <= launch_context {
        ffi::gb_m5_attn_prefill(
            q.ptr() as *const c_void,
            pool.k.ptr() as *const c_void,
            pool.v.ptr() as *const c_void,
            table.buf.ptr() as *const c_void,
            idx.slot.ptr() as *const c_void,
            idx.pos.ptr() as *const c_void,
            out.ptr(),
            ws.buf.ptr(),
            i(rows)?,
            i(table.max_blocks)?,
            stream.raw(),
        )
    } else {
        ffi::gb_m5_attn_decode(
            q.ptr() as *const c_void,
            pool.k.ptr() as *const c_void,
            pool.v.ptr() as *const c_void,
            table.buf.ptr() as *const c_void,
            idx.slot.ptr() as *const c_void,
            idx.pos.ptr() as *const c_void,
            out.ptr(),
            ws.buf.ptr(),
            i(rows)?,
            i(table.max_blocks)?,
            i(launch_context)?,
            stream.raw(),
        )
    };
    CudaError::check(rc)
}

/// The deep half of [`prefill_with_context`], without launching the shallow-row scalar kernels at all.
///
/// This is a launch-count optimization for callers that already know every row's absolute position is at least
/// [`crate::minicpm5_attn_prefill::FAST_FROM_POS`].  The output is exactly the deep rows of [`prefill_with_context`];
/// the skipped scalar kernels would have read the same positions and exited.  If any row is shallower the call is
/// incomplete (that row is left unwritten), so generic callers must use [`prefill_with_context`].
///
/// # Safety
/// All device pointers and shapes must be valid, every row position must be at least the fast threshold and below
/// `launch_context`, and the launch is stream-ordered but not synchronized here.
#[allow(clippy::too_many_arguments)]
pub unsafe fn prefill_deep_with_context(
    q: &DevBuf,
    pool: &KvPool,
    table: &BlockTable,
    idx: &RowIndex,
    out: &mut DevBuf,
    ws: &mut AttnWorkspace,
    launch_context: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    prefill_deep_with_context_and_row_blocks(q, pool, table, idx, out, ws, launch_context, idx.rows.max(1), stream)
}

/// [`prefill_deep_with_context`] with the exact host-computed row-block upper bound described by
/// [`crate::minicpm5_attn_prefill::flash_deep_with_row_blocks`].  Production prefill uses this to avoid launching the
/// conservative one-empty-CTA-per-row tail.
///
/// # Safety
/// In addition to [`prefill_deep_with_context`]'s requirements, the row-block bound must cover the device row plan.
#[allow(clippy::too_many_arguments)]
pub unsafe fn prefill_deep_with_context_and_row_blocks(
    q: &DevBuf,
    pool: &KvPool,
    table: &BlockTable,
    idx: &RowIndex,
    out: &mut DevBuf,
    ws: &mut AttnWorkspace,
    launch_context: usize,
    row_blocks: usize,
    stream: &Stream,
) -> Result<(), CudaError> {
    let rows = idx.rows;
    assert!(q.bytes() >= rows * Q_ROW_ELEMS * 2, "Q input too small");
    assert!(out.bytes() >= rows * Q_ROW_ELEMS * 2, "output too small");
    assert!(rows <= ws.prefill_rows, "workspace prefill row capacity exceeded");
    assert!(launch_context > crate::minicpm5_attn_prefill::FAST_FROM_POS, "deep prefill needs a deep context");
    assert!(launch_context <= ws.max_context, "prefill hint outside workspace context");
    crate::minicpm5_attn_prefill::flash_deep_with_row_blocks(
        q,
        pool,
        table,
        idx,
        out,
        &mut ws.buf,
        launch_context,
        crate::minicpm5_attn_prefill::FAST_FROM_POS,
        row_blocks,
        stream,
    )
}

/// Convert bf16 bits to fp32 by shifting into the upper half, exactly like the kernel.
pub fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// Round-to-nearest-even fp32 to bf16, exactly like the kernel.
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let bias = 0x7fffu32 + ((bits >> 16) & 1);
    ((bits + bias) >> 16) as u16
}

/// Host mirror of the CUDA kernels. Everything in this module is scalar, fixed-order fp32 arithmetic.
pub mod cpu {
    use super::{bf16_to_f32, f32_to_bf16, BLOCK_TOKENS, CHUNK_KEYS, HEADS, HEAD_DIM, KV_ROW_ELEMS, SCALE};

    const TILE: usize = 64;

    /// Transcription of `m5_exp` in `minicpm5_attn.cu` (same clamp, range reduction and degree-7 polynomial).
    pub fn exp_mirror(x0: f32) -> f32 {
        if x0.is_nan() {
            return x0;
        }
        let mut x = x0;
        x = x.clamp(-80.0, 80.0);
        let nf = (x * std::f32::consts::LOG2_E).round_ties_even();
        let n = nf as i32;
        let mut t = x - nf * 0.693_359_4f32;
        t -= nf * -0.000_212_194_44f32;
        let mut p = 0.000_198_412_7f32;
        p = 0.001_388_888_9f32 + t * p;
        p = 0.008_333_334f32 + t * p;
        p = 0.041_666_668f32 + t * p;
        p = 0.166_666_67f32 + t * p;
        p = 0.5f32 + t * p;
        p = 1.0f32 + t * p;
        p = 1.0f32 + t * p;
        p * f32::from_bits(((n + 127) as u32) << 23)
    }

    fn warp_max32(vals: &mut [f32; 32]) -> f32 {
        for off in [16usize, 8, 4, 2, 1] {
            let old = *vals;
            for lane in 0..32 {
                vals[lane] = vals[lane].max(old[lane ^ off]);
            }
        }
        vals[0]
    }

    fn warp_sum32(vals: &mut [f32; 32]) -> f32 {
        for off in [16usize, 8, 4, 2, 1] {
            let old = *vals;
            for lane in 0..32 {
                vals[lane] += old[lane ^ off];
            }
        }
        vals[0]
    }

    /// Host copy of the paged KV write kernel. `table` is the same flat `[slot][max_blocks]` i32 layout as on device.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_write_host(
        k: &[u16],
        v: &[u16],
        k_cache: &mut [u16],
        v_cache: &mut [u16],
        table: &[i32],
        max_blocks: usize,
        slots: &[i32],
        positions: &[i32],
    ) {
        assert_eq!(slots.len(), positions.len());
        let rows = slots.len();
        assert!(k.len() >= rows * KV_ROW_ELEMS && v.len() >= rows * KV_ROW_ELEMS);
        for r in 0..rows {
            let pos = positions[r];
            if pos < 0 {
                continue;
            }
            let slot = slots[r] as usize;
            let blk = table[slot * max_blocks + pos as usize / BLOCK_TOKENS];
            if blk < 0 {
                continue;
            }
            let dst = (blk as usize * BLOCK_TOKENS + pos as usize % BLOCK_TOKENS) * KV_ROW_ELEMS;
            let src = r * KV_ROW_ELEMS;
            k_cache[dst..dst + KV_ROW_ELEMS].copy_from_slice(&k[src..src + KV_ROW_ELEMS]);
            v_cache[dst..dst + KV_ROW_ELEMS].copy_from_slice(&v[src..src + KV_ROW_ELEMS]);
        }
    }

    fn cache_elem(cache: &[u16], table: &[i32], max_blocks: usize, slot: usize, key: usize, kv_head: usize, d: usize) -> u16 {
        let blk = table[slot * max_blocks + key / BLOCK_TOKENS];
        if blk < 0 {
            return 0;
        }
        let at = (blk as usize * BLOCK_TOKENS + key % BLOCK_TOKENS) * KV_ROW_ELEMS + kv_head * HEAD_DIM + d;
        cache.get(at).copied().unwrap_or(0)
    }

    /// One `(row, query head, 512-key chunk)` kernel partial. Returned as `(unnormalized o, m, l)`.
    #[allow(clippy::too_many_arguments)]
    pub fn partial_chunk(
        q_row: &[u16],
        k_cache: &[u16],
        v_cache: &[u16],
        table: &[i32],
        max_blocks: usize,
        slot: i32,
        pos: i32,
        head: usize,
        chunk: usize,
    ) -> ([f32; HEAD_DIM], f32, f32) {
        assert!(head < HEADS);
        let mut acc = [0.0f32; HEAD_DIM];
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        if pos < 0 || chunk * CHUNK_KEYS > pos as usize {
            return (acc, m, l);
        }
        let kv_head = head / 16;
        let qf: Vec<f32> = q_row[head * HEAD_DIM..(head + 1) * HEAD_DIM].iter().map(|&x| bf16_to_f32(x)).collect();
        let key0 = chunk * CHUNK_KEYS;
        let nkeys = pos as usize + 1;
        let mut ts = key0;
        while ts < nkeys {
            let w = TILE.min(pos as usize + 1 - ts).min(key0 + CHUNK_KEYS - ts);
            if w == 0 {
                break;
            }
            let mut ks = [[0u16; HEAD_DIM]; TILE];
            let mut vs = [[0u16; HEAD_DIM]; TILE];
            for t in 0..w {
                let key = ts + t;
                for d in 0..HEAD_DIM {
                    ks[t][d] = cache_elem(k_cache, table, max_blocks, slot as usize, key, kv_head, d);
                    vs[t][d] = cache_elem(v_cache, table, max_blocks, slot as usize, key, kv_head, d);
                }
            }

            let mut s0 = [f32::NEG_INFINITY; 32];
            let mut s1 = [f32::NEG_INFINITY; 32];
            for lane in 0..32 {
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                for (d, &qv) in qf.iter().enumerate() {
                    a0 = qv.mul_add(bf16_to_f32(ks[lane][d]), a0);
                    a1 = qv.mul_add(bf16_to_f32(ks[lane + 32][d]), a1);
                }
                if lane < w {
                    s0[lane] = a0 * SCALE;
                }
                if lane + 32 < w {
                    s1[lane] = a1 * SCALE;
                }
            }
            let mut mx = [0.0f32; 32];
            for lane in 0..32 {
                mx[lane] = s0[lane].max(s1[lane]);
            }
            let tile_max = warp_max32(&mut mx);
            let m_new = m.max(tile_max);
            let alpha = if m == f32::NEG_INFINITY { 0.0 } else { exp_mirror(m - m_new) };
            let mut pair = [0.0f32; 32];
            let mut pround = [0.0f32; TILE];
            for lane in 0..32 {
                let p0 = if lane < w { exp_mirror(s0[lane] - m_new) } else { 0.0 };
                let p1 = if lane + 32 < w { exp_mirror(s1[lane] - m_new) } else { 0.0 };
                pair[lane] = p0 + p1;
                pround[lane] = bf16_to_f32(f32_to_bf16(p0));
                pround[lane + 32] = bf16_to_f32(f32_to_bf16(p1));
            }
            let tile_l = warp_sum32(&mut pair);

            for lane in 0..32 {
                let outd = lane * 4;
                let mut b = [0.0f32; 4];
                for t in 0..w {
                    let p = pround[t];
                    for (j, bv) in b.iter_mut().enumerate() {
                        *bv = p.mul_add(bf16_to_f32(vs[t][outd + j]), *bv);
                    }
                }
                for (j, bv) in b.iter().enumerate() {
                    acc[outd + j] = acc[outd + j].mul_add(alpha, *bv);
                }
            }
            l = l.mul_add(alpha, tile_l);
            m = m_new;
            ts += TILE;
        }
        (acc, m, l)
    }

    /// Merge a sequence of kernel partials in the exact order and arithmetic of `m5_attn_merge_k`.
    pub fn merge_partials(parts: &[([f32; HEAD_DIM], f32, f32)], out: &mut [u16]) {
        for d in 0..HEAD_DIM {
            let mut acc = 0.0f32;
            let mut m = f32::NEG_INFINITY;
            let mut l = 0.0f32;
            let mut first = true;
            for (po, pm, pl) in parts {
                let oc = po[d];
                if first {
                    acc = oc;
                    m = *pm;
                    l = *pl;
                    first = false;
                } else {
                    let mn = m.max(*pm);
                    let alpha = exp_mirror(m - mn);
                    let beta = exp_mirror(*pm - mn);
                    acc = acc.mul_add(alpha, oc * beta);
                    l = l.mul_add(alpha, *pl * beta);
                    m = mn;
                }
            }
            out[d] = f32_to_bf16(acc / l);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn one_output(
        q: &[u16],
        k_cache: &[u16],
        v_cache: &[u16],
        table: &[i32],
        max_blocks: usize,
        slots: &[i32],
        positions: &[i32],
        row: usize,
        head: usize,
    ) -> [u16; HEAD_DIM] {
        let qrow = &q[row * HEADS * HEAD_DIM..(row + 1) * HEADS * HEAD_DIM];
        let chunks = (positions[row] as usize + 1).div_ceil(CHUNK_KEYS).max(1);
        let parts: Vec<_> = (0..chunks)
            .map(|chunk| partial_chunk(qrow, k_cache, v_cache, table, max_blocks, slots[row], positions[row], head, chunk))
            .collect();
        let mut one = [0u16; HEAD_DIM];
        merge_partials(&parts, &mut one);
        one
    }

    /// Whole-batch host mirror. Inputs and cache planes are bf16 bits in exactly the device layouts; `table` is flat
    /// `[slot][max_blocks]` i32. Returns bit-level bf16 output rows `[rows][32][128]`.
    ///
    /// Rows and heads are independent reduction units, so long contexts are evaluated on scoped worker threads. Every
    /// output element is still produced by the same fixed-order serial arithmetic; only the order in which independent
    /// heads are assigned to CPUs is parallel, which cannot change their bits.
    pub fn causal_gqa_ref(
        q: &[u16],
        k_cache: &[u16],
        v_cache: &[u16],
        table: &[i32],
        max_blocks: usize,
        slots: &[i32],
        positions: &[i32],
    ) -> Vec<u16> {
        assert_eq!(slots.len(), positions.len());
        let rows = slots.len();
        assert!(q.len() >= rows * HEADS * HEAD_DIM);
        let tasks = rows * HEADS;
        let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(tasks.max(1));
        if workers <= 1 || tasks <= 1 {
            let mut out = vec![0u16; tasks * HEAD_DIM];
            for row in 0..rows {
                for head in 0..HEADS {
                    let one = one_output(q, k_cache, v_cache, table, max_blocks, slots, positions, row, head);
                    out[(row * HEADS + head) * HEAD_DIM..(row * HEADS + head + 1) * HEAD_DIM].copy_from_slice(&one);
                }
            }
            return out;
        }

        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;
        let next = AtomicUsize::new(0);
        let slots_out: Vec<Mutex<[u16; HEAD_DIM]>> = (0..tasks).map(|_| Mutex::new([0u16; HEAD_DIM])).collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let task = next.fetch_add(1, Ordering::Relaxed);
                    if task >= tasks {
                        break;
                    }
                    let row = task / HEADS;
                    let head = task % HEADS;
                    let one = one_output(q, k_cache, v_cache, table, max_blocks, slots, positions, row, head);
                    *slots_out[task].lock().unwrap() = one;
                });
            }
        });
        let mut out = vec![0u16; tasks * HEAD_DIM];
        for (task, slot) in slots_out.into_iter().enumerate() {
            let one = slot.into_inner().unwrap();
            out[task * HEAD_DIM..(task + 1) * HEAD_DIM].copy_from_slice(&one);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::cpu;
    use super::*;

    #[test]
    fn workspace_layout_formula() {
        assert_eq!(decode_workspace_bytes(0, 512), 0);
        let one = decode_workspace_bytes(1, 512);
        assert_eq!(one, 32 * 128 * 4 + 32 * 2 * 4);
        assert!(decode_workspace_bytes(2, 513) > decode_workspace_bytes(2, 512));
        assert_eq!(decode_workspace_bytes(1, MAX_POSITIONS) % 256, 0);
        assert_eq!(attention_workspace_bytes(64, 64, MAX_POSITIONS), decode_workspace_bytes(64, MAX_POSITIONS));
        assert_eq!(attention_workspace_bytes(64, 512, MAX_POSITIONS), 1_090_519_040);
        assert_eq!(attention_workspace_bytes(64, 1024, MAX_POSITIONS), 1_090_519_040);
        assert!(
            attention_workspace_bytes(64, 512, MAX_POSITIONS)
                >= crate::minicpm5_attn_prefill::hybrid_workspace_bytes(512, MAX_POSITIONS)
        );
        assert!(attention_workspace_bytes(64, 512, 1024) >= decode_workspace_bytes(512, 1024));
    }

    #[test]
    fn scale_is_rsqrt_128_not_one_sixteenth() {
        assert_eq!(SCALE.to_bits(), 0x3db5_04f3);
        assert_ne!(SCALE.to_bits(), (1.0f32 / 16.0).to_bits());
    }

    #[test]
    fn bf16_round_trips() {
        for &bits in &[0u16, 1, 0x3f80, 0xbf80, 0x7f7f, 0xff80] {
            assert_eq!(f32_to_bf16(bf16_to_f32(bits)), bits);
        }
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
    }

    #[test]
    fn exp_mirror_is_close_and_finite() {
        for &x in &[-80.0f32, -20.0, -2.0, -0.1, 0.0, 0.1, 2.0, 20.0, 80.0] {
            let got = cpu::exp_mirror(x);
            assert!(got.is_finite(), "x={x} got={got}");
            let rel = ((got - x.exp()) / x.exp()).abs();
            assert!(rel < 3e-6, "x={x} got={got} std={} rel={rel}", x.exp());
        }
    }
}
