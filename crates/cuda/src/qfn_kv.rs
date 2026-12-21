//! Quantized paged KV cache (the experimental `int8` / `q4` formats, `REXL3_QFN_KV=int8|q4`; `--kv-dtype` is bf16) and
//! attention dispatch for Qwen4 / Flash-Next.
//!
//! K and V live in separate page buffers (`QfnPagedKv.k`, `QfnPagedKv.v`) so K and V scales can never alias.
//! For `QfnKvFmt::Bf16`, every operation forwards directly to the existing BF16 `attention.cu` and `qsa.cu`
//! kernels with zero behavior or performance change. For `Int8` and `Q4`, `csrc/qfn_kv_kernels.cu` provides
//! row-invariant dense decode, causal prefill, and QSA sparse attention (sharing `gb_qsa_merge*`).
//!
//! The flag's surface stays exact: `--kv-dtype bf16` is the only value these families take, and `int8`/`q4` are the
//! experimental, unqualified formats selected only through [`KV_FMT_ENV`] (`gb_server::kv_dtype` states the rule).
//!
//! Non-finite and out-of-range values are absorbed rather than carried (the full rule is in `csrc/qfn_kv.cuh`): a NaN
//! stores full negative scale (-127 for int8, `q = -7` for q4) and one infinite element makes its whole q4 group
//! dequantise to NaN, while int8 clamps the exponent to [`I8_EMAX`] and saturates magnitudes above 32,512. bf16 carries
//! those values through visibly, so a divergence that appears only under these formats is not necessarily arithmetic.
#![allow(clippy::too_many_arguments)]

use crate::attention::{
    AttnShape, BlockTable, KvHeads, RowIndex, BLOCK_TOKENS, CHUNK_KEYS, HEAD_DIM, MAX_DECODE_ROWS, MAX_PREFILL_ROWS,
};
use crate::qsa::{self, TOPK};
use crate::rt::{CudaError, DevBuf, Stream};

/// Environment variable selecting the Qwen4 / Flash-Next KV cache format (`--kv-dtype` sets it).
pub const KV_FMT_ENV: &str = "REXL3_QFN_KV";
/// The refusal of `fp8`: the words `nemotron_attn::FP8_REJECTED` states, repeated so this module does not import Nemotron's kernels.
pub const FP8_REJECTED: &str = "fp8 KV was evaluated and rejected, see docs/NEMOTRON_KV_INT8.md (use int8)";

pub const I8_EMIN: i32 = -24;
pub const I8_EMAX: i32 = 8;
pub const Q4_GROUP_SIZE: usize = 32;
pub const Q4_GROUPS_PER_HEAD: usize = HEAD_DIM / Q4_GROUP_SIZE; // 8

/// KV cache format for Qwen4 / Flash-Next full-attention layers (`qsa_pool` stays FP16 in all formats).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum QfnKvFmt {
    #[default]
    Bf16,
    Int8,
    Q4,
}

impl QfnKvFmt {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
            Self::Q4 => "q4",
        }
    }

    /// Explicit FFI code (never bare `as i32`).
    pub const fn ffi_code(self) -> i32 {
        match self {
            Self::Bf16 => 0,
            Self::Int8 => 1,
            Self::Q4 => 2,
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "int8" | "i8" | "q8" => Ok(Self::Int8),
            "q4" | "int4" | "i4" => Ok(Self::Q4),
            "fp8" | "e4m3" | "fp8_e4m3" | "fp8e4m3" => Err(FP8_REJECTED.to_string()),
            other => Err(format!("unknown Qwen4/Flash-Next KV format {other:?}; expected bf16, int8, or q4")),
        }
    }

    pub fn configured() -> Result<Self, String> {
        match std::env::var(KV_FMT_ENV) {
            Ok(v) if !v.trim().is_empty() => Self::parse(&v),
            _ => Ok(Self::Bf16),
        }
    }

    /// Bytes of one token's K (or one token's V) plane for `kv_heads` KV heads of `HEAD_DIM = 256`.
    pub const fn kv_plane_bytes_per_token(self, kv_heads: KvHeads) -> u64 {
        let nkv = kv_heads.count() as u64;
        let d = HEAD_DIM as u64;
        match self {
            Self::Bf16 => nkv * d * 2,
            Self::Int8 => nkv * (d + 1),
            Self::Q4 => nkv * (d / 2 + (Q4_GROUPS_PER_HEAD as u64) * 4),
        }
    }

    /// Exact bytes of one 256-token page of K (or of V).
    pub const fn block_bytes(self, kv_heads: KvHeads) -> usize {
        BLOCK_TOKENS * (self.kv_plane_bytes_per_token(kv_heads) as usize)
    }
}

/// One attention layer's paged K and V caches in `fmt` (`Bf16`, `Int8`, or `Q4`).
#[derive(Debug)]
pub struct QfnPagedKv {
    pub k: DevBuf,
    pub v: DevBuf,
    pub n_blocks: usize,
    pub block_tokens: usize,
    pub kv_heads: KvHeads,
    pub shape: AttnShape,
    pub fmt: QfnKvFmt,
}

impl QfnPagedKv {
    pub fn with_shape_and_fmt(n_blocks: usize, shape: AttnShape, fmt: QfnKvFmt) -> Result<Self, CudaError> {
        let kv_heads = shape.kv_heads();
        if fmt != QfnKvFmt::Bf16 && !matches!(shape, AttnShape::Q16Kv2 | AttnShape::Q24Kv2) {
            return Err(CudaError(1));
        }
        let bytes = n_blocks * fmt.block_bytes(kv_heads);
        Ok(Self {
            k: DevBuf::alloc(bytes)?,
            v: DevBuf::alloc(bytes)?,
            n_blocks,
            block_tokens: BLOCK_TOKENS,
            kv_heads,
            shape,
            fmt,
        })
    }

    pub const fn block_bytes(&self) -> usize {
        self.fmt.block_bytes(self.kv_heads)
    }

    pub fn bytes(&self) -> usize {
        self.k.bytes() + self.v.bytes()
    }
}

fn need(b: &DevBuf, bytes: usize, what: &str) -> Result<(), CudaError> {
    if b.bytes() < bytes {
        eprintln!("{what}: buffer of {} bytes, launch needs {bytes}", b.bytes());
        return Err(CudaError(1));
    }
    Ok(())
}

/// The three bounds `attention::attn_prefill_rows` asserts on the bf16 path (`crates/cuda/src/attention.rs:1036-1039`),
/// applied to every format this module launches. The prefill kernels index `table[slot * max_blocks + tok / BLOCK_TOKENS]`
/// for `tok` in `pos0 .. pos0 + rows`, so a chunk past the table reads another slot's blocks or past the table's buffer
/// instead of failing: the checks the shipped bf16 path has always made are made here too, before the launch.
///
/// Split out from [`attn_prefill`] so the rules are unit-tested without a device.
fn check_prefill_bounds(rows: usize, slot: usize, pos0: usize, slots: usize, max_blocks: usize) -> Result<(), CudaError> {
    if rows > MAX_PREFILL_ROWS {
        eprintln!("qfn_kv attn_prefill: {rows} rows is more than MAX_PREFILL_ROWS ({MAX_PREFILL_ROWS})");
        return Err(CudaError(1));
    }
    if slot >= slots {
        eprintln!("qfn_kv attn_prefill: slot {slot} of {slots} slots in the block table");
        return Err(CudaError(1));
    }
    let end = pos0.saturating_add(rows);
    if end > max_blocks * BLOCK_TOKENS {
        eprintln!(
            "qfn_kv attn_prefill: chunk runs past the block table ({end} tokens > {} = {max_blocks} blocks)",
            max_blocks * BLOCK_TOKENS
        );
        return Err(CudaError(1));
    }
    Ok(())
}

mod ffi {
    use core::ffi::c_void;
    // The bf16 and fp16-KV launchers are `attention.rs`'s and `qsa.rs`'s: one declaration per symbol, in `crate::launchers!`, on the
    // same C functions this module used to redeclare. They are re-exported here so the `QfnKvFmt::Bf16` path calls exactly the
    // declarations the bf16 path has always used, and the two cannot drift.
    pub(crate) use crate::attention::ffi::{
        gb_attn_decode_kv2, gb_attn_decode_q16kv2, gb_attn_prefill_variant_kv2, gb_attn_prefill_variant_q16kv2, gb_kv_write_kv2,
        gb_kv_write_q16kv2,
    };
    pub(crate) use crate::qsa::ffi::{gb_qsa_attend, gb_qsa_attend_q16, gb_qsa_merge, gb_qsa_merge_q16};
    crate::launchers! {
        // Quantized kernels (csrc/qfn_kv_kernels.cu)
        pub fn gb_qfn_kv_write_i8(
            k: *const c_void, v: *const c_void, row_slot: *const i32, row_pos: *const i32,
            table: *const i32, max_blocks: i32, k_cache: *mut c_void, v_cache: *mut c_void,
            rows: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_qfn_kv_write_q4(
            k: *const c_void, v: *const c_void, row_slot: *const i32, row_pos: *const i32,
            table: *const i32, max_blocks: i32, k_cache: *mut c_void, v_cache: *mut c_void,
            rows: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_qfn_attn_decode_i8(
            q: *const c_void, kc: *const c_void, vc: *const c_void, table: *const i32, max_blocks: i32,
            row_slot: *const i32, row_pos: *const i32, rows: i32, nq: i32, nch: i32,
            part_o: *mut c_void, part_m: *mut c_void, part_l: *mut c_void, out: *mut c_void, stream: *mut c_void,
        ) -> i32;
        pub fn gb_qfn_attn_decode_q4(
            q: *const c_void, kc: *const c_void, vc: *const c_void, table: *const i32, max_blocks: i32,
            row_slot: *const i32, row_pos: *const i32, rows: i32, nq: i32, nch: i32,
            part_o: *mut c_void, part_m: *mut c_void, part_l: *mut c_void, out: *mut c_void, stream: *mut c_void,
        ) -> i32;
        pub fn gb_qfn_attn_prefill_i8(
            q: *const c_void, kc: *const c_void, vc: *const c_void, table: *const i32, max_blocks: i32,
            slot: i32, pos0: i32, rows: i32, nq: i32, out: *mut c_void, stream: *mut c_void,
        ) -> i32;
        pub fn gb_qfn_attn_prefill_q4(
            q: *const c_void, kc: *const c_void, vc: *const c_void, table: *const i32, max_blocks: i32,
            slot: i32, pos0: i32, rows: i32, nq: i32, out: *mut c_void, stream: *mut c_void,
        ) -> i32;
        pub fn gb_qfn_qsa_attend_i8(
            q: *const c_void, kc: *const c_void, vc: *const c_void, table: *const i32, max_blocks: i32,
            row_slot: *const i32, positions: *const i32, sel: *const i32, sel_n: *const i32,
            part_o: *mut c_void, part_m: *mut c_void, part_l: *mut c_void,
            rows: i32, nq: i32, parts: i32, stream: *mut c_void,
        ) -> i32;
        pub fn gb_qfn_qsa_attend_q4(
            q: *const c_void, kc: *const c_void, vc: *const c_void, table: *const i32, max_blocks: i32,
            row_slot: *const i32, positions: *const i32, sel: *const i32, sel_n: *const i32,
            part_o: *mut c_void, part_m: *mut c_void, part_l: *mut c_void,
            rows: i32, nq: i32, parts: i32, stream: *mut c_void,
        ) -> i32;
    }
}

pub fn kv_write(
    k: &DevBuf,
    v: &DevBuf,
    idx: &RowIndex,
    table: &BlockTable,
    kv: &mut QfnPagedKv,
    rows: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    assert!(rows <= idx.rows);
    let te = kv.kv_heads.token_elems();
    need(k, rows * te * 2, "qfn_kv kv_write k")?;
    need(v, rows * te * 2, "qfn_kv kv_write v")?;
    let rc = unsafe {
        match kv.fmt {
            QfnKvFmt::Bf16 => match kv.shape {
                AttnShape::Q16Kv2 => ffi::gb_kv_write_q16kv2(
                    k.ptr(),
                    v.ptr(),
                    idx.slot.ptr() as *const i32,
                    idx.pos.ptr() as *const i32,
                    table.buf.ptr() as *const i32,
                    table.max_blocks as i32,
                    kv.k.ptr(),
                    kv.v.ptr(),
                    rows as i32,
                    st.raw(),
                ),
                AttnShape::Q24Kv2 => ffi::gb_kv_write_kv2(
                    k.ptr(),
                    v.ptr(),
                    idx.slot.ptr() as *const i32,
                    idx.pos.ptr() as *const i32,
                    table.buf.ptr() as *const i32,
                    table.max_blocks as i32,
                    kv.k.ptr(),
                    kv.v.ptr(),
                    rows as i32,
                    st.raw(),
                ),
                _ => return Err(CudaError(1)),
            },
            QfnKvFmt::Int8 => ffi::gb_qfn_kv_write_i8(
                k.ptr(),
                v.ptr(),
                idx.slot.ptr() as *const i32,
                idx.pos.ptr() as *const i32,
                table.buf.ptr() as *const i32,
                table.max_blocks as i32,
                kv.k.ptr(),
                kv.v.ptr(),
                rows as i32,
                st.raw(),
            ),
            QfnKvFmt::Q4 => ffi::gb_qfn_kv_write_q4(
                k.ptr(),
                v.ptr(),
                idx.slot.ptr() as *const i32,
                idx.pos.ptr() as *const i32,
                table.buf.ptr() as *const i32,
                table.max_blocks as i32,
                kv.k.ptr(),
                kv.v.ptr(),
                rows as i32,
                st.raw(),
            ),
        }
    };
    CudaError::check(rc)
}

pub fn attn_decode(
    q: &DevBuf,
    kv: &QfnPagedKv,
    table: &BlockTable,
    idx: &RowIndex,
    rows: usize,
    max_context: usize,
    ws: &mut DevBuf,
    out: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    assert!((1..=MAX_DECODE_ROWS).contains(&rows) && rows <= idx.rows);
    let qn = rows * kv.shape.q_row_elems() * 2;
    need(q, qn, "qfn_kv attn_decode q")?;
    need(out, qn, "qfn_kv attn_decode out")?;
    assert!(max_context >= 1 && max_context <= table.max_blocks * BLOCK_TOKENS);
    let need_ws = crate::attention::decode_workspace_bytes_for(kv.shape, rows, max_context);
    need(ws, need_ws, "qfn_kv attn_decode ws")?;
    let nq = kv.shape.q_heads();
    let nch = max_context.div_ceil(CHUNK_KEYS).max(1);
    let pairs = rows * nq * nch;
    let align256 = |x: usize| x.div_ceil(256) * 256;
    let o_b = align256(pairs * HEAD_DIM * 4);
    let m_b = align256(pairs * 4);
    let base = ws.ptr() as *mut u8;
    let (po, pm, pl) = unsafe { (base, base.add(o_b), base.add(o_b + m_b)) };

    let rc = unsafe {
        match kv.fmt {
            QfnKvFmt::Bf16 => match kv.shape {
                AttnShape::Q16Kv2 => ffi::gb_attn_decode_q16kv2(
                    q.ptr(),
                    kv.k.ptr(),
                    kv.v.ptr(),
                    table.buf.ptr() as *const i32,
                    table.max_blocks as i32,
                    idx.slot.ptr() as *const i32,
                    idx.pos.ptr() as *const i32,
                    out.ptr(),
                    rows as i32,
                    max_context as i32,
                    ws.ptr(),
                    ws.bytes(),
                    st.raw(),
                ),
                AttnShape::Q24Kv2 => ffi::gb_attn_decode_kv2(
                    q.ptr(),
                    kv.k.ptr(),
                    kv.v.ptr(),
                    table.buf.ptr() as *const i32,
                    table.max_blocks as i32,
                    idx.slot.ptr() as *const i32,
                    idx.pos.ptr() as *const i32,
                    out.ptr(),
                    rows as i32,
                    max_context as i32,
                    ws.ptr(),
                    ws.bytes(),
                    st.raw(),
                ),
                _ => return Err(CudaError(1)),
            },
            QfnKvFmt::Int8 => ffi::gb_qfn_attn_decode_i8(
                q.ptr(),
                kv.k.ptr(),
                kv.v.ptr(),
                table.buf.ptr() as *const i32,
                table.max_blocks as i32,
                idx.slot.ptr() as *const i32,
                idx.pos.ptr() as *const i32,
                rows as i32,
                nq as i32,
                nch as i32,
                po as _,
                pm as _,
                pl as _,
                out.ptr(),
                st.raw(),
            ),
            QfnKvFmt::Q4 => ffi::gb_qfn_attn_decode_q4(
                q.ptr(),
                kv.k.ptr(),
                kv.v.ptr(),
                table.buf.ptr() as *const i32,
                table.max_blocks as i32,
                idx.slot.ptr() as *const i32,
                idx.pos.ptr() as *const i32,
                rows as i32,
                nq as i32,
                nch as i32,
                po as _,
                pm as _,
                pl as _,
                out.ptr(),
                st.raw(),
            ),
        }
    };
    CudaError::check(rc)
}

pub fn attn_prefill(
    q: &DevBuf,
    kv: &QfnPagedKv,
    table: &BlockTable,
    slot: usize,
    pos0: usize,
    rows: usize,
    out: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    let qn = rows * kv.shape.q_row_elems() * 2;
    need(q, qn, "qfn_kv attn_prefill q")?;
    need(out, qn, "qfn_kv attn_prefill out")?;
    check_prefill_bounds(rows, slot, pos0, table.slots, table.max_blocks)?;
    let nq = kv.shape.q_heads();
    let rc = unsafe {
        match kv.fmt {
            QfnKvFmt::Bf16 => match kv.shape {
                AttnShape::Q16Kv2 => ffi::gb_attn_prefill_variant_q16kv2(
                    q.ptr(),
                    kv.k.ptr(),
                    kv.v.ptr(),
                    table.buf.ptr() as *const i32,
                    table.max_blocks as i32,
                    slot as i32,
                    pos0 as i32,
                    rows as i32,
                    out.ptr(),
                    0,
                    st.raw(),
                ),
                AttnShape::Q24Kv2 => ffi::gb_attn_prefill_variant_kv2(
                    q.ptr(),
                    kv.k.ptr(),
                    kv.v.ptr(),
                    table.buf.ptr() as *const i32,
                    table.max_blocks as i32,
                    slot as i32,
                    pos0 as i32,
                    rows as i32,
                    out.ptr(),
                    0,
                    st.raw(),
                ),
                _ => return Err(CudaError(1)),
            },
            QfnKvFmt::Int8 => ffi::gb_qfn_attn_prefill_i8(
                q.ptr(),
                kv.k.ptr(),
                kv.v.ptr(),
                table.buf.ptr() as *const i32,
                table.max_blocks as i32,
                slot as i32,
                pos0 as i32,
                rows as i32,
                nq as i32,
                out.ptr(),
                st.raw(),
            ),
            QfnKvFmt::Q4 => ffi::gb_qfn_attn_prefill_q4(
                q.ptr(),
                kv.k.ptr(),
                kv.v.ptr(),
                table.buf.ptr() as *const i32,
                table.max_blocks as i32,
                slot as i32,
                pos0 as i32,
                rows as i32,
                nq as i32,
                out.ptr(),
                st.raw(),
            ),
        }
    };
    CudaError::check(rc)
}

pub fn qsa_attend(
    q: &DevBuf,
    kv: &QfnPagedKv,
    table: &BlockTable,
    row_slot: &DevBuf,
    positions: &DevBuf,
    sel: &DevBuf,
    sel_n: &DevBuf,
    ws: &mut DevBuf,
    out: &mut DevBuf,
    rows: usize,
    parts: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    let Some(q_heads) = qsa::attend_q_heads(kv.shape) else { return Err(CudaError(1)) };
    let qn = rows * q_heads * HEAD_DIM * 2;
    need(q, qn, "qfn_kv qsa_attend q")?;
    need(row_slot, rows * 4, "qfn_kv qsa_attend row_slot")?;
    need(positions, rows * 4, "qfn_kv qsa_attend positions")?;
    need(sel, rows * TOPK * 4, "qfn_kv qsa_attend sel")?;
    need(sel_n, rows * 4, "qfn_kv qsa_attend sel_n")?;
    assert!(parts >= 1);
    let ws_bytes = qsa::attend_workspace_bytes_of(q_heads, rows, parts);
    need(ws, ws_bytes, "qfn_kv qsa_attend ws")?;
    need(out, qn, "qfn_kv qsa_attend out")?;
    let base = ws.ptr() as *mut u8;
    let pairs = rows * q_heads * parts;
    let align256 = |x: usize| x.div_ceil(256) * 256;
    let o_b = align256(pairs * HEAD_DIM * 4);
    let m_b = align256(pairs * 4);
    let (po, pm, pl) = unsafe { (base, base.add(o_b), base.add(o_b + m_b)) };

    let rc = unsafe {
        match kv.fmt {
            QfnKvFmt::Bf16 => match q_heads {
                16 => ffi::gb_qsa_attend_q16(
                    q.ptr(),
                    kv.k.ptr(),
                    kv.v.ptr(),
                    table.buf.ptr(),
                    table.max_blocks as i32,
                    row_slot.ptr(),
                    positions.ptr(),
                    sel.ptr(),
                    sel_n.ptr(),
                    po as _,
                    pm as _,
                    pl as _,
                    rows as i32,
                    parts as i32,
                    st.raw(),
                ),
                _ => ffi::gb_qsa_attend(
                    q.ptr(),
                    kv.k.ptr(),
                    kv.v.ptr(),
                    table.buf.ptr(),
                    table.max_blocks as i32,
                    row_slot.ptr(),
                    positions.ptr(),
                    sel.ptr(),
                    sel_n.ptr(),
                    po as _,
                    pm as _,
                    pl as _,
                    rows as i32,
                    parts as i32,
                    st.raw(),
                ),
            },
            QfnKvFmt::Int8 => ffi::gb_qfn_qsa_attend_i8(
                q.ptr(),
                kv.k.ptr(),
                kv.v.ptr(),
                table.buf.ptr() as *const i32,
                table.max_blocks as i32,
                row_slot.ptr() as *const i32,
                positions.ptr() as *const i32,
                sel.ptr() as *const i32,
                sel_n.ptr() as *const i32,
                po as _,
                pm as _,
                pl as _,
                rows as i32,
                q_heads as i32,
                parts as i32,
                st.raw(),
            ),
            QfnKvFmt::Q4 => ffi::gb_qfn_qsa_attend_q4(
                q.ptr(),
                kv.k.ptr(),
                kv.v.ptr(),
                table.buf.ptr() as *const i32,
                table.max_blocks as i32,
                row_slot.ptr() as *const i32,
                positions.ptr() as *const i32,
                sel.ptr() as *const i32,
                sel_n.ptr() as *const i32,
                po as _,
                pm as _,
                pl as _,
                rows as i32,
                q_heads as i32,
                parts as i32,
                st.raw(),
            ),
        }
    };
    CudaError::check(rc)?;
    let rc_m = unsafe {
        match q_heads {
            16 => ffi::gb_qsa_merge_q16(po as _, pm as _, pl as _, out.ptr(), rows as i32, parts as i32, st.raw()),
            _ => ffi::gb_qsa_merge(po as _, pm as _, pl as _, out.ptr(), rows as i32, parts as i32, st.raw()),
        }
    };
    CudaError::check(rc_m)
}

// ---------------------------------------------------------------- CPU reference mirrors (for unit + GPU tests)

pub fn exponent_i8_cpu(amax: f32) -> i8 {
    if !(amax > 0.0) {
        return I8_EMIN as i8;
    }
    let b = amax.to_bits();
    let exp_f = ((b >> 23) & 0xff) as i32 - 127;
    let e = if (b & 0x7f_ffff) <= 0x7e_0000 { exp_f - 6 } else { exp_f - 5 };
    e.clamp(I8_EMIN, I8_EMAX) as i8
}

pub fn quant_dequant_row_i8_cpu(row: &[f32; HEAD_DIM]) -> ([i8; HEAD_DIM], i8, [f32; HEAD_DIM]) {
    // The row's maximum is `f32::max`, which ignores a NaN operand as `fmaxf` does, and the quantiser clamps with
    // `f32::max`/`f32::min` for the same reason, so this mirror absorbs NaN and inf exactly as the kernel does (see
    // `csrc/qfn_kv.cuh`): a NaN element stores -127 and an infinite row clamps to I8_EMAX. A plain `f32::clamp` would
    // pass NaN through and `as i8` would turn it into 0, which is not what the device stores.
    let amax = row.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let e = exponent_i8_cpu(amax);
    let inv = 2.0f32.powi(-(e as i32));
    let scale = 2.0f32.powi(e as i32);
    let mut qs = [0i8; HEAD_DIM];
    let mut dq = [0.0f32; HEAD_DIM];
    for i in 0..HEAD_DIM {
        let q = f32::min(f32::max((row[i] * inv).round_ties_even(), -127.0), 127.0) as i8;
        qs[i] = q;
        dq[i] = (q as f32) * scale;
    }
    (qs, e, dq)
}

pub fn quant_dequant_row_q4_cpu(row: &[f32; HEAD_DIM]) -> ([u8; HEAD_DIM / 2], [f32; Q4_GROUPS_PER_HEAD], [f32; HEAD_DIM]) {
    let mut packed = [0u8; HEAD_DIM / 2];
    let mut scales = [0.0f32; Q4_GROUPS_PER_HEAD];
    let mut dq = [0.0f32; HEAD_DIM];
    for g in 0..Q4_GROUPS_PER_HEAD {
        let base = g * Q4_GROUP_SIZE;
        let amax = row[base..base + Q4_GROUP_SIZE].iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let s = if amax > 0.0 { amax / 7.0 } else { 0.0 };
        let inv = if amax > 0.0 { 7.0 / amax } else { 0.0 };
        scales[g] = s;
        for j in (0..Q4_GROUP_SIZE).step_by(2) {
            // `f32::max`/`f32::min` clamp as `fmaxf`/`fminf` do, so a NaN element stores q = -7 (u = 1) on the device
            // and here; `f32::clamp` would pass NaN through and `as i32` would make it 0.
            let q0 = f32::min(f32::max((row[base + j] * inv).round_ties_even(), -7.0), 7.0) as i32;
            let q1 = f32::min(f32::max((row[base + j + 1] * inv).round_ties_even(), -7.0), 7.0) as i32;
            let u0 = (q0 + 8) as u8;
            let u1 = (q1 + 8) as u8;
            packed[(base + j) / 2] = (u0 & 0x0f) | ((u1 & 0x0f) << 4);
            dq[base + j] = (q0 as f32) * s;
            dq[base + j + 1] = (q1 as f32) * s;
        }
    }
    (packed, scales, dq)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_page_sizes_and_alignment() {
        assert_eq!(QfnKvFmt::Bf16.block_bytes(KvHeads::Two), 262_144);
        assert_eq!(QfnKvFmt::Int8.block_bytes(KvHeads::Two), 131_584);
        assert_eq!(QfnKvFmt::Q4.block_bytes(KvHeads::Two), 81_920);
        for fmt in [QfnKvFmt::Bf16, QfnKvFmt::Int8, QfnKvFmt::Q4] {
            assert_eq!(fmt.block_bytes(KvHeads::Two) % 16, 0);
        }
        assert_eq!(QfnKvFmt::Bf16.ffi_code(), 0);
        assert_eq!(QfnKvFmt::Int8.ffi_code(), 1);
        assert_eq!(QfnKvFmt::Q4.ffi_code(), 2);
    }

    #[test]
    fn parse_formats_and_refuse_fp8() {
        assert_eq!(QfnKvFmt::parse("bf16"), Ok(QfnKvFmt::Bf16));
        assert_eq!(QfnKvFmt::parse("int8"), Ok(QfnKvFmt::Int8));
        assert_eq!(QfnKvFmt::parse("q4"), Ok(QfnKvFmt::Q4));
        assert!(QfnKvFmt::parse("fp8").unwrap_err().contains("evaluated and rejected"));
        assert!(QfnKvFmt::parse("e4m3").unwrap_err().contains("evaluated and rejected"));
        assert!(QfnKvFmt::parse("fp16").is_err());
    }

    #[test]
    fn cpu_roundtrip_asymmetric_kv_ranges() {
        let mut k_row = [0.0f32; HEAD_DIM];
        let mut v_row = [0.0f32; HEAD_DIM];
        for i in 0..HEAD_DIM {
            k_row[i] = ((i as f32 * 0.13).sin()) * 0.45;
            v_row[i] = ((i as f32 * 0.29).cos()) * 48.0;
        }
        let (_, ek, k_i8) = quant_dequant_row_i8_cpu(&k_row);
        let (_, ev, v_i8) = quant_dequant_row_i8_cpu(&v_row);
        assert!(ev > ek + 4, "separate exponents for K ({ek}) vs V ({ev})");
        let k_max_err = k_row.iter().zip(&k_i8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let v_max_err = v_row.iter().zip(&v_i8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(k_max_err < 0.005, "k i8 err {k_max_err}");
        assert!(v_max_err < 0.5, "v i8 err {v_max_err}");

        let (_, sk, k_q4) = quant_dequant_row_q4_cpu(&k_row);
        let (_, sv, v_q4) = quant_dequant_row_q4_cpu(&v_row);
        assert!(sv[0] > sk[0] * 50.0, "separate FP32 scales for K vs V");
        let k_q4_err = k_row.iter().zip(&k_q4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let v_q4_err = v_row.iter().zip(&v_q4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(k_q4_err < 0.04, "k q4 err {k_q4_err}");
        assert!(v_q4_err < 4.0, "v q4 err {v_q4_err}");
    }

    /// The three checks `attention::attn_prefill_rows` asserts on the shipped bf16 path, here for every format: a chunk
    /// that is too long, a slot the table does not have, and a chunk running past the table are all refused, and a chunk
    /// that ends exactly on the table's last token is not.
    #[test]
    fn prefill_refuses_out_of_bounds_rows_slot_and_chunk_end() {
        let (slots, max_blocks) = (2usize, 3usize);
        let cap = max_blocks * BLOCK_TOKENS;
        assert_eq!(cap, 768);
        // the accepted shape: whole table, a split prefill in the middle, and a one-row chunk at the very end
        assert_eq!(check_prefill_bounds(cap, 0, 0, slots, max_blocks), Ok(()));
        assert_eq!(check_prefill_bounds(256, 1, 256, slots, max_blocks), Ok(()));
        assert_eq!(check_prefill_bounds(1, 1, cap - 1, slots, max_blocks), Ok(()));
        assert_eq!(check_prefill_bounds(0, 0, cap, slots, max_blocks), Ok(()), "an empty chunk launches nothing");
        assert_eq!(check_prefill_bounds(MAX_PREFILL_ROWS, 0, 0, 1, 64), Ok(()), "the largest chunk is accepted");
        // too many rows
        assert!(check_prefill_bounds(MAX_PREFILL_ROWS + 1, 0, 0, slots, max_blocks).is_err());
        assert_eq!(check_prefill_bounds(MAX_PREFILL_ROWS, 0, 0, 1, 16), Ok(()), "the table, not the cap, bounds it");
        // a slot the table does not have (slot >= slots, and the very large slot a bad index would give)
        assert!(check_prefill_bounds(1, slots, 0, slots, max_blocks).is_err());
        assert!(check_prefill_bounds(1, usize::MAX, 0, slots, max_blocks).is_err());
        // a chunk that runs past the block table, split or from the start
        assert!(check_prefill_bounds(256, 0, cap - 255, slots, max_blocks).is_err(), "one row past the end");
        assert!(check_prefill_bounds(1, 0, cap, slots, max_blocks).is_err(), "starts at the end");
        assert!(check_prefill_bounds(64, 0, usize::MAX - 8, slots, max_blocks).is_err(), "no overflow, refused");
    }

    /// The documented non-finite behaviour of the CPU mirrors (the kernels' own rule, `csrc/qfn_kv.cuh`): a NaN stores
    /// full negative scale and an infinite row does not panic — int8 clamps its exponent, q4 poisons the group.
    #[test]
    fn non_finite_values_are_absorbed_as_documented() {
        // int8: a NaN element below the maximum stores -127, and the mirror reports a finite exponent
        let mut row = [0.0f32; HEAD_DIM];
        for (i, v) in row.iter_mut().enumerate() {
            *v = (i as f32 * 0.05).sin() * 0.4;
        }
        row[7] = f32::NAN;
        let (qs, e, dq) = quant_dequant_row_i8_cpu(&row);
        assert_eq!(qs[7], -127, "a NaN element stores full negative scale");
        assert!(dq[7].is_finite() && e <= I8_EMAX as i8, "the row stays finite");
        // int8: an infinite row clamps to I8_EMAX instead of overflowing
        row[7] = f32::INFINITY;
        let (_, e_inf, dq_inf) = quant_dequant_row_i8_cpu(&row);
        assert_eq!(e_inf, I8_EMAX as i8);
        assert!(dq_inf.iter().all(|v| v.is_finite()));
        // q4: an infinite element makes its group's scale inf, so every finite element in it dequantises to 0 * inf = NaN
        // and the infinite one to -inf; the other groups are untouched.
        let mut q4_row = [0.0f32; HEAD_DIM];
        for (i, v) in q4_row.iter_mut().enumerate() {
            *v = (i as f32 * 0.03).cos() * 0.5;
        }
        q4_row[3] = f32::INFINITY;
        let (packed, scales, dq4) = quant_dequant_row_q4_cpu(&q4_row);
        assert!(scales[0].is_infinite(), "the poisoned group's scale is inf");
        assert_eq!(packed[1], 0x18, "the finite element's code is 0 (u = 8), the infinite one's is -7 (u = 1)");
        assert!(dq4[0..Q4_GROUP_SIZE].iter().all(|v| !v.is_finite()), "the whole group is NaN or -inf");
        assert!(dq4[Q4_GROUP_SIZE..].iter().all(|v| v.is_finite()), "the other groups are untouched");
    }
}
