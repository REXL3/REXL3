//! CUDA device weights, state, and scratch for HY4-Flash.

/// Split `[heads, 192 + 256, 512]` KV-B rows into absorbed UK and transposed UV.
pub fn pack_kv_b(rows: &[u16], heads: usize) -> (Vec<u16>, Vec<u16>) {
    assert_eq!(rows.len(), heads * 448 * 512);
    let mut uk = vec![0u16; heads * 192 * 512];
    let mut uvt = vec![0u16; heads * 512 * 256];
    for h in 0..heads {
        for d in 0..192 {
            let src = &rows[(h * 448 + d) * 512..][..512];
            uk[(h * 192 + d) * 512..(h * 192 + d + 1) * 512].copy_from_slice(src);
        }
        for n in 0..256 {
            for c in 0..512 {
                uvt[(h * 512 + c) * 256 + n] = rows[(h * 448 + 192 + n) * 512 + c];
            }
        }
    }
    (uk, uvt)
}

use super::config::HyV4FlashConfig;
use gb_cuda::arena::Arena;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::loader::{Loader, Options as LoaderOptions, Xform};
use gb_cuda::moe::{ExpertRegion, MoeDims, MoeExperts, MoeRouter, ProjOffsets};
use gb_cuda::rt::{CudaError, DevBuf, Stream};
use gb_exl3::checkpoint::{Checkpoint, Entry};
use std::sync::atomic::{AtomicBool, Ordering};

/// Rows at which a dense EXL3 linear takes the pinned tensor-core prefill GEMM instead of the chunked decode GEMV (G4.1).
const PINNED_PREFILL_MIN_ROWS: usize = 128;
static PINNED_FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);
static GLM_P2_FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);

/// Whether a prefill chunk of a dense EXL3 linear runs the fused `glm_p2` tensor-core GEMM: the chunk has at least
/// `PINNED_PREFILL_MIN_ROWS` rows, the layer is a shape/format `glm_p2::supported` takes, and the scratch holds the
/// rotated input (`workspace_bytes(rows, k)`). Otherwise the pinned/chunked path runs, so the scratch never overflows.
fn glm_p2_route(rows: usize, supported: bool, have: usize, need: usize) -> bool {
    rows >= PINNED_PREFILL_MIN_ROWS && supported && have >= need
}

fn warn_glm_p2_fallback(e: &CudaError) {
    if !GLM_P2_FALLBACK_WARNED.swap(true, Ordering::Relaxed) {
        eprintln!("hy4: fused glm_p2 EXL3 prefill failed ({e}); that chunk runs the pinned prefill path instead");
    }
}

/// Whether a chunk of a dense EXL3 linear runs the pinned prefill GEMM: the gate is on, the chunk has at least
/// `PINNED_PREFILL_MIN_ROWS` rows, and the scratch holds the pinned layout (`have` >= `need`, with `need` =
/// `Exl3Weights::prefill_scratch_bytes(rows)`). Otherwise the chunked path runs, so the scratch never overflows.
fn pinned_prefill_route(rows: usize, enabled: bool, have: usize, need: usize) -> bool {
    enabled && rows >= PINNED_PREFILL_MIN_ROWS && have >= need
}

fn warn_pinned_fallback(e: &CudaError) {
    if !PINNED_FALLBACK_WARNED.swap(true, Ordering::Relaxed) {
        eprintln!("hy4: pinned EXL3 prefill failed ({e}); that chunk runs the chunked decode GEMV instead");
    }
}

fn cuda(e: CudaError) -> String {
    e.to_string()
}
fn entry<'a>(ck: &'a Checkpoint, name: &str) -> Result<&'a Entry, String> {
    ck.plain.get(name).ok_or_else(|| format!("{name} is not in the pack"))
}
fn bytes(ck: &Checkpoint, name: &str) -> Result<Vec<u8>, String> {
    let e = entry(ck, name)?;
    ck.read_tensor(e).map_err(|e| format!("{name}: {e}"))
}
fn u16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect()
}
fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()
}
fn as_f32(ck: &Checkpoint, name: &str) -> Result<Vec<f32>, String> {
    let e = entry(ck, name)?;
    let b = ck.read_tensor(e).map_err(|e| e.to_string())?;
    Ok(match e.dtype.as_str() {
        "F32" => f32s(&b),
        "BF16" => u16s(&b).into_iter().map(super::engram::bf16_to_f32).collect(),
        "F16" => u16s(&b).into_iter().map(|v| gb_exl3::f16::f16_to_f64(v) as f32).collect(),
        d => return Err(format!("{name}: cannot widen {d} to F32")),
    })
}
fn as_f16(ck: &Checkpoint, name: &str) -> Result<Vec<u16>, String> {
    let e = entry(ck, name)?;
    let b = ck.read_tensor(e).map_err(|e| e.to_string())?;
    Ok(match e.dtype.as_str() {
        "F16" | "BF16" if e.dtype == "F16" => u16s(&b),
        "BF16" => u16s(&b).into_iter().map(|v| gb_exl3::f16::f64_to_f16(super::engram::bf16_to_f32(v) as f64)).collect(),
        d => return Err(format!("{name}: cannot convert {d} to F16")),
    })
}
fn dev_f32(ck: &Checkpoint, name: &str) -> Result<DevBuf, String> {
    let v = as_f32(ck, name)?;
    if let Some(arena) = gb_cuda::arena::current() {
        let mut b = arena.alloc(v.len() * 4).map_err(cuda)?;
        b.upload(&v).map_err(cuda)?;
        Ok(b)
    } else {
        DevBuf::from_slice(&v).map_err(cuda)
    }
}
fn dev_bf16(ck: &Checkpoint, name: &str) -> Result<DevBuf, String> {
    let v = u16s(&bytes(ck, name)?);
    if let Some(arena) = gb_cuda::arena::current() {
        let mut b = arena.alloc(v.len() * 2).map_err(cuda)?;
        b.upload(&v).map_err(cuda)?;
        Ok(b)
    } else {
        DevBuf::from_slice(&v).map_err(cuda)
    }
}
fn dev_f16(ck: &Checkpoint, name: &str) -> Result<DevBuf, String> {
    let v = as_f16(ck, name)?;
    if let Some(arena) = gb_cuda::arena::current() {
        let mut b = arena.alloc(v.len() * 2).map_err(cuda)?;
        b.upload(&v).map_err(cuda)?;
        Ok(b)
    } else {
        DevBuf::from_slice(&v).map_err(cuda)
    }
}

#[derive(Debug)]
pub enum Linear {
    Exl3(Exl3Weights),
    Fp8B300(gb_cuda::b300_fp8::B300Fp8Linear),
    Bf16(DevBuf),
}

pub enum Hy4MoeExperts {
    Exl3(MoeExperts),
    Fp8B300(gb_cuda::b300_fp8::B300Fp8Moe),
}
fn queue_entry(ck: &Checkpoint, e: &Entry, dst: &DevBuf, xform: Xform, loader: &mut Loader<'_>) -> Result<(), String> {
    let (path, off) = ck.tensor_location(e).map_err(|err| err.to_string())?;
    let file_id = loader.file(&path);
    loader.copy_file(dst, file_id, off, e.nbytes() as usize, xform).map_err(|err| err.to_string())
}

fn load_exl3_queued(ck: &Checkpoint, prefix: &str, arena: &Arena, loader: &mut Loader<'_>) -> Result<Exl3Weights, String> {
    let parts = ck.group_parts(prefix).map_err(|e| format!("{prefix}: {e}"))?;
    if parts.in_scales.dtype == "F16" && parts.out_scales.dtype == "F16" && parts.bias.is_none() {
        let trellis = arena.alloc(parts.trellis.nbytes() as usize).map_err(cuda)?;
        let suh = arena.alloc(parts.in_scales.nbytes() as usize).map_err(cuda)?;
        let svh = arena.alloc(parts.out_scales.nbytes() as usize).map_err(cuda)?;
        queue_entry(ck, parts.trellis, &trellis, Xform::None, loader)?;
        queue_entry(ck, parts.in_scales, &suh, Xform::CanonF16, loader)?;
        queue_entry(ck, parts.out_scales, &svh, Xform::CanonF16, loader)?;
        return Exl3Weights::from_parts(parts.group, trellis, suh, svh, None).map_err(cuda);
    }
    let loaded = ck.load_group(prefix).map_err(|e| format!("{prefix}: {e}"))?;
    Exl3Weights::from_loaded(&loaded).map_err(cuda)
}

fn load_bf16_queued(ck: &Checkpoint, name: &str, arena: &Arena, loader: &mut Loader<'_>) -> Result<DevBuf, String> {
    let e = entry(ck, name)?;
    if e.dtype == "BF16" {
        let buf = arena.alloc(e.nbytes() as usize).map_err(cuda)?;
        queue_entry(ck, e, &buf, Xform::None, loader)?;
        return Ok(buf);
    }
    dev_bf16(ck, name)
}

fn load_bf16_slice_n(ck: &Checkpoint, name: &str, n0: usize, n_local: usize, arena: &Arena) -> Result<DevBuf, String> {
    let e = entry(ck, name)?;
    if e.dtype != "BF16" || e.shape.len() != 2 {
        return Err(format!("{name}: expected 2D BF16 tensor for N-slice, got {} {:?}", e.dtype, e.shape));
    }
    let (n_full, k_full) = (e.shape[0] as usize, e.shape[1] as usize);
    if n0 + n_local > n_full {
        return Err(format!("{name}: N-slice {n0}..{} exceeds {n_full}", n0 + n_local));
    }
    let raw = bytes(ck, name)?;
    let row_bytes = k_full * 2;
    let slice = &raw[n0 * row_bytes..(n0 + n_local) * row_bytes];
    let mut buf = arena.alloc(slice.len()).map_err(cuda)?;
    buf.upload(slice).map_err(cuda)?;
    Ok(buf)
}

fn load_bf16_slice_k(ck: &Checkpoint, name: &str, k0: usize, k_local: usize, arena: &Arena) -> Result<DevBuf, String> {
    let e = entry(ck, name)?;
    if e.dtype != "BF16" || e.shape.len() != 2 {
        return Err(format!("{name}: expected 2D BF16 tensor for K-slice, got {} {:?}", e.dtype, e.shape));
    }
    let (n_full, k_full) = (e.shape[0] as usize, e.shape[1] as usize);
    if k0 + k_local > k_full {
        return Err(format!("{name}: K-slice {k0}..{} exceeds {k_full}", k0 + k_local));
    }
    let raw = bytes(ck, name)?;
    let mut out = Vec::with_capacity(n_full * k_local * 2);
    for r in 0..n_full {
        let row_off = r * k_full * 2;
        out.extend_from_slice(&raw[row_off + k0 * 2..row_off + (k0 + k_local) * 2]);
    }
    let mut buf = arena.alloc(out.len()).map_err(cuda)?;
    buf.upload(&out).map_err(cuda)?;
    Ok(buf)
}

fn queue_uniform_experts_into(
    ck: &Checkpoint,
    layer_prefix: &str,
    dims: MoeDims,
    alloc_region: impl FnOnce(usize) -> Result<DevBuf, String>,
    loader: &mut Loader<'_>,
) -> Result<Option<(DevBuf, ExpertRegion)>, String> {
    queue_uniform_experts_range(ck, layer_prefix, dims, 0, dims.experts, alloc_region, loader)
}

fn queue_uniform_experts_range(
    ck: &Checkpoint,
    layer_prefix: &str,
    dims: MoeDims,
    e_lo: usize,
    e_local: usize,
    alloc_region: impl FnOnce(usize) -> Result<DevBuf, String>,
    loader: &mut Loader<'_>,
) -> Result<Option<(DevBuf, ExpertRegion)>, String> {
    let e_cnt = e_local;
    if e_cnt == 0 {
        return Ok(None);
    }
    let p0g = ck.group_parts(&format!("{layer_prefix}.mlp.experts.{e_lo}.gate_proj")).map_err(|e| e.to_string())?;
    let p0u = ck.group_parts(&format!("{layer_prefix}.mlp.experts.{e_lo}.up_proj")).map_err(|e| e.to_string())?;
    let p0d = ck.group_parts(&format!("{layer_prefix}.mlp.experts.{e_lo}.down_proj")).map_err(|e| e.to_string())?;
    if p0g.group.bits != p0u.group.bits
        || p0g.group.bits.twice() % 2 != 0
        || p0d.group.bits.twice() % 2 != 0
        || p0g.group.codebook != p0u.group.codebook
        || p0g.group.codebook != p0d.group.codebook
    {
        return Ok(None);
    }
    let bits_gu = (p0g.group.bits.twice() / 2) as usize;
    let bits_d = (p0d.group.bits.twice() / 2) as usize;
    let codebook = p0g.group.codebook;
    let tg = p0g.trellis.nbytes() as usize;
    let td = p0d.trellis.nbytes() as usize;
    let mut g_parts = Vec::with_capacity(e_cnt);
    let mut u_parts = Vec::with_capacity(e_cnt);
    let mut d_parts = Vec::with_capacity(e_cnt);
    for e in e_lo..(e_lo + e_cnt) {
        let ep = format!("{layer_prefix}.mlp.experts.{e}");
        let gp = ck.group_parts(&format!("{ep}.gate_proj")).map_err(|err| err.to_string())?;
        let up = ck.group_parts(&format!("{ep}.up_proj")).map_err(|err| err.to_string())?;
        let dp = ck.group_parts(&format!("{ep}.down_proj")).map_err(|err| err.to_string())?;
        let ok = gp.group.bits == p0g.group.bits
            && up.group.bits == p0g.group.bits
            && dp.group.bits == p0d.group.bits
            && gp.group.codebook == codebook
            && up.group.codebook == codebook
            && dp.group.codebook == codebook
            && gp.in_scales.dtype == "F16"
            && gp.out_scales.dtype == "F16"
            && up.in_scales.dtype == "F16"
            && up.out_scales.dtype == "F16"
            && dp.in_scales.dtype == "F16"
            && dp.out_scales.dtype == "F16"
            && gp.bias.is_none()
            && up.bias.is_none()
            && dp.bias.is_none()
            && gp.trellis.nbytes() as usize == tg
            && up.trellis.nbytes() as usize == tg
            && dp.trellis.nbytes() as usize == td;
        if !ok {
            return Ok(None);
        }
        g_parts.push(gp);
        u_parts.push(up);
        d_parts.push(dp);
    }
    let align16 = |x: usize| (x + 15) & !15;
    let mut cur = 0usize;
    let mut place_proj = |stride: usize, k: usize, n: usize| -> ProjOffsets {
        let trellis = align16(cur);
        cur = trellis + e_cnt * stride;
        let suh = align16(cur);
        cur = suh + e_cnt * k * 2;
        let svh = align16(cur);
        cur = svh + e_cnt * n * 2;
        ProjOffsets { trellis, trellis_stride: stride, suh, svh }
    };
    let gate_off = place_proj(tg, dims.hidden, dims.inter);
    let up_off = place_proj(tg, dims.hidden, dims.inter);
    let down_off = place_proj(td, dims.inter, dims.hidden);
    let region = alloc_region(cur)?;
    let queue_proj = |parts: &[gb_exl3::checkpoint::GroupParts<'_>],
                      off: &ProjOffsets,
                      k: usize,
                      n: usize,
                      loader: &mut Loader<'_>|
     -> Result<(), String> {
        for (e, p) in parts.iter().enumerate() {
            let t_dst = region.subview(off.trellis + e * off.trellis_stride, off.trellis_stride);
            let su_dst = region.subview(off.suh + e * k * 2, k * 2);
            let sv_dst = region.subview(off.svh + e * n * 2, n * 2);
            queue_entry(ck, p.trellis, &t_dst, Xform::None, loader)?;
            queue_entry(ck, p.in_scales, &su_dst, Xform::CanonF16, loader)?;
            queue_entry(ck, p.out_scales, &sv_dst, Xform::CanonF16, loader)?;
        }
        Ok(())
    };
    queue_proj(&g_parts, &gate_off, dims.hidden, dims.inter, loader)?;
    queue_proj(&u_parts, &up_off, dims.hidden, dims.inter, loader)?;
    queue_proj(&d_parts, &down_off, dims.inter, dims.hidden, loader)?;
    let lay = ExpertRegion { gate: gate_off, up: up_off, down: down_off, bits_gu, bits_d, codebook };
    Ok(Some((region, lay)))
}

fn try_queue_uniform_experts(
    ck: &Checkpoint,
    layer_prefix: &str,
    dims: MoeDims,
    arena: &Arena,
    loader: &mut Loader<'_>,
) -> Result<Option<MoeExperts>, String> {
    match queue_uniform_experts_into(ck, layer_prefix, dims, |sz| arena.alloc(sz).map_err(cuda), loader)? {
        Some((region, lay)) => MoeExperts::from_region(region, &lay, dims).map(Some).map_err(cuda),
        None => Ok(None),
    }
}

impl Linear {
    fn load(ck: &Checkpoint, prefix: &str) -> Result<Self, String> {
        if ck.groups.contains_key(prefix) {
            let loaded = ck.load_group(prefix).map_err(|e| format!("{prefix}: {e}"))?;
            Exl3Weights::from_loaded(&loaded).map(Self::Exl3).map_err(cuda)
        } else {
            dev_bf16(ck, &format!("{prefix}.weight")).map(Self::Bf16)
        }
    }
    fn load_queued_split(
        ck: &Checkpoint,
        prefix: &str,
        bf16_arena: &Arena,
        exl3_arena: &Arena,
        loader: &mut Loader<'_>,
    ) -> Result<Self, String> {
        if ck.groups.contains_key(prefix) {
            load_exl3_queued(ck, prefix, exl3_arena, loader).map(Self::Exl3)
        } else {
            load_bf16_queued(ck, &format!("{prefix}.weight"), bf16_arena, loader).map(Self::Bf16)
        }
    }
    fn load_queued_split_n(
        ck: &Checkpoint,
        prefix: &str,
        n0: usize,
        n_local: usize,
        bf16_arena: &Arena,
        exl3_arena: &Arena,
        loader: &mut Loader<'_>,
    ) -> Result<Self, String> {
        if ck.groups.contains_key(prefix) {
            load_exl3_queued(ck, prefix, exl3_arena, loader).map(Self::Exl3)
        } else {
            load_bf16_slice_n(ck, &format!("{prefix}.weight"), n0, n_local, bf16_arena).map(Self::Bf16)
        }
    }
    fn load_queued_split_k(
        ck: &Checkpoint,
        prefix: &str,
        k0: usize,
        k_local: usize,
        bf16_arena: &Arena,
        exl3_arena: &Arena,
        loader: &mut Loader<'_>,
    ) -> Result<Self, String> {
        if ck.groups.contains_key(prefix) {
            load_exl3_queued(ck, prefix, exl3_arena, loader).map(Self::Exl3)
        } else {
            load_bf16_slice_k(ck, &format!("{prefix}.weight"), k0, k_local, bf16_arena).map(Self::Bf16)
        }
    }
    fn repack_b300_fp8(&mut self, ws: &mut DevBuf, st: &Stream, retired: &mut Vec<Exl3Weights>) -> Result<usize, String> {
        let fp8 = match self {
            Self::Exl3(w) if gb_cuda::b300_fp8::B300Fp8Linear::supported(w) => {
                gb_cuda::b300_fp8::B300Fp8Linear::from_exl3(w, ws, st).map_err(cuda)?
            }
            _ => return Ok(0),
        };
        let bytes = fp8.k * fp8.n + fp8.n * 4;
        if let Self::Exl3(old) = std::mem::replace(self, Self::Fp8B300(fp8)) {
            retired.push(old);
        }
        Ok(bytes)
    }
    fn repack_b300_fp8_slice_n(
        &mut self,
        n0: usize,
        n_local: usize,
        ws: &mut DevBuf,
        st: &Stream,
        retired: &mut Vec<Exl3Weights>,
    ) -> Result<usize, String> {
        let fp8 = match self {
            Self::Exl3(w) if gb_cuda::b300_fp8::B300Fp8Linear::supported(w) => {
                gb_cuda::b300_fp8::B300Fp8Linear::from_exl3_slice(w, n0, n_local, 0, w.k, ws, st).map_err(cuda)?
            }
            _ => return Ok(0),
        };
        let bytes = fp8.k * fp8.n + fp8.n * 4;
        if let Self::Exl3(old) = std::mem::replace(self, Self::Fp8B300(fp8)) {
            retired.push(old);
        }
        Ok(bytes)
    }
    fn repack_b300_fp8_slice_k(
        &mut self,
        k0: usize,
        k_local: usize,
        ws: &mut DevBuf,
        st: &Stream,
        retired: &mut Vec<Exl3Weights>,
    ) -> Result<usize, String> {
        let fp8 = match self {
            Self::Exl3(w) if gb_cuda::b300_fp8::B300Fp8Linear::supported(w) => {
                gb_cuda::b300_fp8::B300Fp8Linear::from_exl3_slice(w, 0, w.n, k0, k_local, ws, st).map_err(cuda)?
            }
            _ => return Ok(0),
        };
        let bytes = fp8.k * fp8.n + fp8.n * 4;
        if let Self::Exl3(old) = std::mem::replace(self, Self::Fp8B300(fp8)) {
            retired.push(old);
        }
        Ok(bytes)
    }
    pub fn k(&self) -> usize {
        match self {
            Self::Exl3(w) => w.k,
            Self::Fp8B300(w) => w.k,
            Self::Bf16(_) => 0,
        }
    }
    pub fn n(&self) -> usize {
        match self {
            Self::Exl3(w) => w.n,
            Self::Fp8B300(w) => w.n,
            Self::Bf16(_) => 0,
        }
    }
    pub fn forward(
        &self,
        x: &DevBuf,
        y: &mut DevBuf,
        rows: usize,
        k: usize,
        n: usize,
        f32_out: bool,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), String> {
        match self {
            Self::Exl3(w) => {
                if (w.k, w.n) != (k, n) {
                    return Err(format!("EXL3 shape {}x{} != {k}x{n}", w.k, w.n));
                }
                // Fused dense EXL3 prefill: one input-rotation kernel plus one tensor-core GEMM that decodes the trellis
                // straight into the MMA's B fragments, in the single-chain K order (`Variant::Chain`, bit-exact with the pinned
                // path). Shapes/formats outside `glm_p2` (e.g. `kv_a` N=576 or half-bit tensors) and chunks whose scratch
                // is too small fall through to the pinned/chunked path. The GEMM's epilogue stores F16, BF16 or F32, so an
                // f32 output takes the same path with `Dtype::F32` (bit-exact with the chunked path's f32 write-back).
                // On Datacenter Blackwell (sm_100 / sm_103), dequant + cuBLASLt algo 66 (tcgen05) is 1.2x-3.25x
                // faster than legacy mma.sync glm_p2 for rows >= 512 across every Hy4.1-Flash dense EXL3 shape.
                let prefer_pinned_sm10x = rows >= 512
                    && !f32_out
                    && !gb_cuda::rt::device_is_integrated()
                    && matches!(gb_cuda::rt::compute_capability(), Some((10, 0 | 3)));
                if prefer_pinned_sm10x && pinned_prefill_route(rows, true, ws.bytes(), w.prefill_scratch_bytes(rows)) {
                    match w.forward_prefill_pinned_any(x, y, rows, Dtype::F16, ws, st) {
                        Ok(()) => return Ok(()),
                        Err(e) => warn_pinned_fallback(&e),
                    }
                }
                if glm_p2_route(rows, gb_cuda::glm_p2::supported(w), ws.bytes(), gb_cuda::glm_p2::workspace_bytes(rows, w.k)) {
                    let out_dtype = if f32_out { Dtype::F32 } else { Dtype::F16 };
                    match gb_cuda::glm_p2::linear_variant(
                        w,
                        x,
                        y,
                        rows,
                        Dtype::F16,
                        out_dtype,
                        ws,
                        gb_cuda::glm_p2::Variant::Chain,
                        0,
                        st,
                    ) {
                        Ok(()) => return Ok(()),
                        Err(e) => warn_glm_p2_fallback(&e),
                    }
                }
                // G4.1: a prefill chunk runs the pinned cuBLASLt GEMM when its scratch fits `ws`; f32 outputs keep the chunked
                // path because the pinned entry takes one activation dtype for x and y. An error falls through to the chunked path.
                if !f32_out && pinned_prefill_route(rows, true, ws.bytes(), w.prefill_scratch_bytes(rows)) {
                    match w.forward_prefill_pinned_any(x, y, rows, Dtype::F16, ws, st) {
                        Ok(()) => return Ok(()),
                        Err(e) => warn_pinned_fallback(&e),
                    }
                }
                let dt = if f32_out { Dtype::F32 } else { Dtype::F16 };
                w.forward_chunked(x, y, rows, Dtype::F16, dt, ws, st).map_err(cuda)
            }
            Self::Fp8B300(w) => {
                if (w.k, w.n) != (k, n) {
                    return Err(format!("B300 FP8 shape {}x{} != {k}x{n}", w.k, w.n));
                }
                let dt = if f32_out { Dtype::F32 } else { Dtype::F16 };
                w.forward(x, Dtype::F16, y, dt, rows, ws, st).map_err(cuda)
            }
            Self::Bf16(w) => gb_cuda::bf16_linear::forward_gemv(x, w, y, rows, k, n, f32_out, st).map_err(cuda),
        }
    }
}

#[derive(Debug)]
pub struct GatedMlp {
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
    pub intermediate: usize,
}
impl GatedMlp {
    fn load(ck: &Checkpoint, prefix: &str, intermediate: usize) -> Result<Self, String> {
        Ok(Self {
            gate: Linear::load(ck, &format!("{prefix}.gate_proj"))?,
            up: Linear::load(ck, &format!("{prefix}.up_proj"))?,
            down: Linear::load(ck, &format!("{prefix}.down_proj"))?,
            intermediate,
        })
    }
    fn load_queued_split(
        ck: &Checkpoint,
        prefix: &str,
        intermediate: usize,
        bf16_arena: &Arena,
        exl3_arena: &Arena,
        loader: &mut Loader<'_>,
    ) -> Result<Self, String> {
        Ok(Self {
            gate: Linear::load_queued_split(ck, &format!("{prefix}.gate_proj"), bf16_arena, exl3_arena, loader)?,
            up: Linear::load_queued_split(ck, &format!("{prefix}.up_proj"), bf16_arena, exl3_arena, loader)?,
            down: Linear::load_queued_split(ck, &format!("{prefix}.down_proj"), bf16_arena, exl3_arena, loader)?,
            intermediate,
        })
    }
    fn load_queued_split_sharded(
        ck: &Checkpoint,
        prefix: &str,
        total_inter: usize,
        inter_range: std::ops::Range<usize>,
        bf16_arena: &Arena,
        exl3_arena: &Arena,
        loader: &mut Loader<'_>,
    ) -> Result<Self, String> {
        let i0 = inter_range.start;
        let i_local = inter_range.len();
        if i_local == total_inter {
            return Self::load_queued_split(ck, prefix, total_inter, bf16_arena, exl3_arena, loader);
        }
        Ok(Self {
            gate: Linear::load_queued_split_n(ck, &format!("{prefix}.gate_proj"), i0, i_local, bf16_arena, exl3_arena, loader)?,
            up: Linear::load_queued_split_n(ck, &format!("{prefix}.up_proj"), i0, i_local, bf16_arena, exl3_arena, loader)?,
            down: Linear::load_queued_split_k(ck, &format!("{prefix}.down_proj"), i0, i_local, bf16_arena, exl3_arena, loader)?,
            intermediate: i_local,
        })
    }
    fn repack_b300_fp8(&mut self, ws: &mut DevBuf, st: &Stream, retired: &mut Vec<Exl3Weights>) -> Result<usize, String> {
        Ok(self.gate.repack_b300_fp8(ws, st, retired)?
            + self.up.repack_b300_fp8(ws, st, retired)?
            + self.down.repack_b300_fp8(ws, st, retired)?)
    }
    fn repack_b300_fp8_sharded(
        &mut self,
        inter_range: std::ops::Range<usize>,
        total_inter: usize,
        ws: &mut DevBuf,
        st: &Stream,
        retired: &mut Vec<Exl3Weights>,
    ) -> Result<usize, String> {
        if inter_range.len() == total_inter {
            return self.repack_b300_fp8(ws, st, retired);
        }
        let (i0, i_local) = (inter_range.start, inter_range.len());
        Ok(self.gate.repack_b300_fp8_slice_n(i0, i_local, ws, st, retired)?
            + self.up.repack_b300_fp8_slice_n(i0, i_local, ws, st, retired)?
            + self.down.repack_b300_fp8_slice_k(i0, i_local, ws, st, retired)?)
    }
}

#[derive(Debug)]
pub struct HcWeights {
    pub fn_: DevBuf,
    pub base: DevBuf,
    pub scale: DevBuf,
    pub norm: DevBuf,
}
impl HcWeights {
    fn load(ck: &Checkpoint, prefix: &str, norm: &str) -> Result<Self, String> {
        Ok(Self {
            fn_: dev_f32(ck, &format!("{prefix}.hc_fn"))?,
            base: dev_f32(ck, &format!("{prefix}.hc_base"))?,
            scale: dev_f32(ck, &format!("{prefix}.hc_scale"))?,
            norm: dev_f32(ck, norm)?,
        })
    }
}

#[derive(Debug)]
pub struct IndexerWeights {
    pub query: DevBuf,
    pub token: DevBuf,
    pub token_norm: DevBuf,
    pub head: DevBuf,
    pub gate: DevBuf,
    pub value: DevBuf,
    pub key_norm: DevBuf,
    pub ape: DevBuf,
}
impl IndexerWeights {
    fn load(ck: &Checkpoint, prefix: &str) -> Result<Self, String> {
        Ok(Self {
            query: dev_f16(ck, &format!("{prefix}.query_projection.weight"))?,
            token: dev_f16(ck, &format!("{prefix}.token_key_projection.weight"))?,
            token_norm: dev_f16(ck, &format!("{prefix}.token_key_norm.weight"))?,
            head: dev_f16(ck, &format!("{prefix}.head_weight_projection.weight"))?,
            gate: dev_f32(ck, &format!("{prefix}.key_gate_projection.weight"))?,
            value: dev_f32(ck, &format!("{prefix}.key_value_projection.weight"))?,
            key_norm: dev_f32(ck, &format!("{prefix}.key_norm.weight"))?,
            ape: dev_f32(ck, &format!("{prefix}.intra_group_ape"))?,
        })
    }
}

#[derive(Debug)]
pub struct AttentionWeights {
    pub heads: usize,
    pub sparse: bool,
    pub q_a: Linear,
    pub q_a_norm: DevBuf,
    pub q_b: Linear,
    pub kv_a: Linear,
    pub kv_norm: DevBuf,
    pub uk: DevBuf,
    pub uvt: DevBuf,
    pub gate: Linear,
    pub o: Linear,
    pub sinks: DevBuf,
    pub post_norm: DevBuf,
    pub indexer: Option<IndexerWeights>,
}
impl AttentionWeights {
    fn load(
        ck: &Checkpoint,
        prefix: &str,
        heads: usize,
        sparse: bool,
        bf16_arena: &Arena,
        exl3_arena: &Arena,
        loader: &mut Loader<'_>,
    ) -> Result<Self, String> {
        let packed = u16s(&bytes(ck, &format!("{prefix}.kv_b_proj.weight"))?);
        let (uk, uvt) = pack_kv_b(&packed, heads);
        Ok(Self {
            heads,
            sparse,
            q_a: Linear::load_queued_split(ck, &format!("{prefix}.q_a_proj"), bf16_arena, exl3_arena, loader)?,
            q_a_norm: dev_f32(ck, &format!("{prefix}.q_a_layernorm.weight"))?,
            q_b: Linear::load_queued_split(ck, &format!("{prefix}.q_b_proj"), bf16_arena, exl3_arena, loader)?,
            kv_a: Linear::load_queued_split(ck, &format!("{prefix}.kv_a_proj_with_mqa"), bf16_arena, exl3_arena, loader)?,
            kv_norm: dev_f32(ck, &format!("{prefix}.kv_a_layernorm.weight"))?,
            uk: {
                let mut b = bf16_arena.alloc(uk.len() * 2).map_err(cuda)?;
                b.upload(&uk).map_err(cuda)?;
                b
            },
            uvt: {
                let mut b = bf16_arena.alloc(uvt.len() * 2).map_err(cuda)?;
                b.upload(&uvt).map_err(cuda)?;
                b
            },
            gate: Linear::load_queued_split(ck, &format!("{prefix}.linear_gate"), bf16_arena, exl3_arena, loader)?,
            o: Linear::load_queued_split(ck, &format!("{prefix}.o_proj"), bf16_arena, exl3_arena, loader)?,
            sinks: dev_f32(ck, &format!("{prefix}.learnable_sink_param"))?,
            post_norm: dev_f32(ck, &format!("{prefix}.post_proj_norm.weight"))?,
            indexer: sparse.then(|| IndexerWeights::load(ck, &format!("{prefix}.compressed_indexer"))).transpose()?,
        })
    }
    fn load_sharded(
        ck: &Checkpoint,
        prefix: &str,
        total_heads: usize,
        head_range: std::ops::Range<usize>,
        sparse: bool,
        bf16_arena: &Arena,
        exl3_arena: &Arena,
        loader: &mut Loader<'_>,
    ) -> Result<Self, String> {
        let h0 = head_range.start;
        let heads_local = head_range.len();
        if heads_local == total_heads {
            return Self::load(ck, prefix, total_heads, sparse, bf16_arena, exl3_arena, loader);
        }
        let packed = u16s(&bytes(ck, &format!("{prefix}.kv_b_proj.weight"))?);
        let head_elems = 448 * 512;
        let (uk, uvt) = pack_kv_b(&packed[h0 * head_elems..(h0 + heads_local) * head_elems], heads_local);
        let sinks_full = as_f32(ck, &format!("{prefix}.learnable_sink_param"))?;
        let sinks = DevBuf::from_slice(&sinks_full[h0..h0 + heads_local]).map_err(cuda)?;
        let q0 = h0 * 256;
        let q_local = heads_local * 256;
        Ok(Self {
            heads: heads_local,
            sparse,
            q_a: Linear::load_queued_split(ck, &format!("{prefix}.q_a_proj"), bf16_arena, exl3_arena, loader)?,
            q_a_norm: dev_f32(ck, &format!("{prefix}.q_a_layernorm.weight"))?,
            q_b: Linear::load_queued_split_n(ck, &format!("{prefix}.q_b_proj"), q0, q_local, bf16_arena, exl3_arena, loader)?,
            kv_a: Linear::load_queued_split(ck, &format!("{prefix}.kv_a_proj_with_mqa"), bf16_arena, exl3_arena, loader)?,
            kv_norm: dev_f32(ck, &format!("{prefix}.kv_a_layernorm.weight"))?,
            uk: {
                let mut b = bf16_arena.alloc(uk.len() * 2).map_err(cuda)?;
                b.upload(&uk).map_err(cuda)?;
                b
            },
            uvt: {
                let mut b = bf16_arena.alloc(uvt.len() * 2).map_err(cuda)?;
                b.upload(&uvt).map_err(cuda)?;
                b
            },
            gate: Linear::load_queued_split_n(ck, &format!("{prefix}.linear_gate"), q0, q_local, bf16_arena, exl3_arena, loader)?,
            o: Linear::load_queued_split_k(ck, &format!("{prefix}.o_proj"), q0, q_local, bf16_arena, exl3_arena, loader)?,
            sinks,
            post_norm: dev_f32(ck, &format!("{prefix}.post_proj_norm.weight"))?,
            indexer: sparse.then(|| IndexerWeights::load(ck, &format!("{prefix}.compressed_indexer"))).transpose()?,
        })
    }
    fn repack_b300_fp8(&mut self, ws: &mut DevBuf, st: &Stream, retired: &mut Vec<Exl3Weights>) -> Result<usize, String> {
        Ok(self.q_a.repack_b300_fp8(ws, st, retired)?
            + self.q_b.repack_b300_fp8(ws, st, retired)?
            + self.kv_a.repack_b300_fp8(ws, st, retired)?
            + self.gate.repack_b300_fp8(ws, st, retired)?
            + self.o.repack_b300_fp8(ws, st, retired)?)
    }
    fn repack_b300_fp8_sharded(
        &mut self,
        head_range: std::ops::Range<usize>,
        total_heads: usize,
        ws: &mut DevBuf,
        st: &Stream,
        retired: &mut Vec<Exl3Weights>,
    ) -> Result<usize, String> {
        if head_range.len() == total_heads {
            return self.repack_b300_fp8(ws, st, retired);
        }
        let q0 = head_range.start * 256;
        let q_local = head_range.len() * 256;
        Ok(self.q_a.repack_b300_fp8(ws, st, retired)?
            + self.q_b.repack_b300_fp8_slice_n(q0, q_local, ws, st, retired)?
            + self.kv_a.repack_b300_fp8(ws, st, retired)?
            + self.gate.repack_b300_fp8_slice_n(q0, q_local, ws, st, retired)?
            + self.o.repack_b300_fp8_slice_k(q0, q_local, ws, st, retired)?)
    }
}

#[derive(Debug)]
pub struct EngramWeights {
    pub key: DevBuf,
    pub key_bias: DevBuf,
    pub value: DevBuf,
    pub value_bias: DevBuf,
    pub norm_key: DevBuf,
    pub norm_query: DevBuf,
    pub pre: DevBuf,
    pub per: DevBuf,
    pub lookup: Vec<i32>,
    pub lookup_norms: Box<[[f32; 96]; 16]>,
    pub lookup_norms_dev: DevBuf,
}
impl EngramWeights {
    fn load(ck: &Checkpoint, prefix: &str) -> Result<Self, String> {
        let mut key = Vec::new();
        let mut key_bias = Vec::new();
        let mut nk = Vec::new();
        let mut nq = Vec::new();
        let mut per = Vec::new();
        for c in 0..4 {
            key.extend(bytes(ck, &format!("{prefix}.key_projs.{c}.weight"))?);
            key_bias.extend(bytes(ck, &format!("{prefix}.key_projs.{c}.bias"))?);
            nk.extend(as_f32(ck, &format!("{prefix}.norm_key.{c}.weight"))?);
            nq.extend(as_f32(ck, &format!("{prefix}.norm_query.{c}.weight"))?);
            per.extend(bytes(ck, &format!("{prefix}.unified_per_hc_scales.{c}"))?);
        }
        let mut lookup_norms = Box::new([[0.0f32; 96]; 16]);
        for h in 0..16 {
            lookup_norms[h].copy_from_slice(&as_f32(ck, &format!("{prefix}.lookup_per_head_norms.{h}.weight"))?);
        }
        let raw = bytes(ck, &format!("{prefix}.lookup_table"))?;
        let lookup = raw.chunks_exact(4).map(|x| i32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
        Ok(Self {
            key: DevBuf::from_slice(&u16s(&key)).map_err(cuda)?,
            key_bias: DevBuf::from_slice(&u16s(&key_bias)).map_err(cuda)?,
            value: dev_bf16(ck, &format!("{prefix}.value_proj.weight"))?,
            value_bias: dev_bf16(ck, &format!("{prefix}.value_proj.bias"))?,
            norm_key: DevBuf::from_slice(&nk).map_err(cuda)?,
            norm_query: DevBuf::from_slice(&nq).map_err(cuda)?,
            pre: dev_bf16(ck, &format!("{prefix}.unified_pre_gamma"))?,
            per: DevBuf::from_slice(&u16s(&per)).map_err(cuda)?,
            lookup_norms_dev: {
                let flat: Vec<f32> = lookup_norms.iter().flat_map(|row| row.iter().copied()).collect();
                DevBuf::from_slice(&flat).map_err(cuda)?
            },
            lookup,
            lookup_norms,
        })
    }
}

pub enum FfnWeights {
    Dense {
        mlp: GatedMlp,
        post_norm: DevBuf,
    },
    Moe {
        router: MoeRouter,
        router_bias: DevBuf,
        experts: Hy4MoeExperts,
        shared: GatedMlp,
        latent_down: Linear,
        latent_up: Linear,
        combine_norm: DevBuf,
    },
}

pub struct LayerWeights {
    pub attn_hc: HcWeights,
    pub mlp_hc: HcWeights,
    pub attention: AttentionWeights,
    pub ffn: FfnWeights,
    pub engram: Option<EngramWeights>,
}

#[derive(Debug)]
pub struct DflyLayer {
    pub input_norm: DevBuf,
    pub post_norm: DevBuf,
    pub attention: AttentionWeights,
    pub mlp: GatedMlp,
}
/// The DFly confidence head (`model.dfly_layers.confidence_head.proj`): `sigmoid(weight . h + bias)` over one trunk row, both
/// bf16. Optional: a checkpoint without it drafts without confidences.
#[derive(Debug)]
pub struct ConfidenceHead {
    pub weight: DevBuf,
    pub bias: DevBuf,
}

/// The DFly correction head: DFly2.0 (`Hy4.0`) corrects each draft's hidden state before the shared `lm_head`,
/// while DFly2.1 (`Hy4.1-flash`) adds a low-rank logit correction to the `lm_head` logits instead.
#[derive(Debug)]
pub enum DraftCorrection {
    Hidden {
        hidden_norm: DevBuf,
        embed_norm: DevBuf,
        correction: GatedMlp,
    },
    Logit {
        hidden_norm: DevBuf,
        embed_norm: DevBuf,
        gate_proj: Linear,
        up_proj: Linear,
        down_proj: Linear,
        out_proj: Linear,
        slot_scale: DevBuf,
        rank: usize,
        intermediate: usize,
        num_slots: usize,
    },
}

#[derive(Debug)]
pub struct DflyWeights {
    pub layers: Vec<DflyLayer>,
    pub final_norm: DevBuf,
    pub enorm: DevBuf,
    pub hnorm: DevBuf,
    pub eh: Linear,
    pub fusion_gate: DevBuf,
    pub fusion_gate1: Option<DevBuf>,
    pub fusion_gate2: Option<DevBuf>,
    pub correction: DraftCorrection,
    pub confidence: Option<ConfidenceHead>,
}

/// Whether the confidence head's entries have the layout the kernel reads: a bf16 `[1, hidden]` weight and a bf16 `[1]` bias.
fn confidence_head_layout_ok(weight: &Entry, bias: &Entry, hidden: usize) -> bool {
    weight.dtype == "BF16" && weight.shape == [1, hidden] && bias.dtype == "BF16" && bias.shape == [1]
}

/// The confidence head, when the checkpoint carries it. Half a head, or one with the wrong layout, is an error and never a
/// silent drop. `input_width` is `hidden` for DFly2.0 or `hidden + logit_correction_rank` when the head also reads the
/// low-rank logit-correction vector (DFly2.1 `confidence_head_with_lc`).
fn load_confidence_head(ck: &Checkpoint, input_width: usize) -> Result<Option<ConfidenceHead>, String> {
    const WEIGHT: &str = "model.dfly_layers.confidence_head.proj.weight";
    const BIAS: &str = "model.dfly_layers.confidence_head.proj.bias";
    match (ck.plain.get(WEIGHT), ck.plain.get(BIAS)) {
        (None, None) => Ok(None),
        (Some(w), Some(b)) if confidence_head_layout_ok(w, b, input_width) => {
            Ok(Some(ConfidenceHead { weight: dev_bf16(ck, WEIGHT)?, bias: dev_bf16(ck, BIAS)? }))
        }
        (w, b) => Err(format!(
            "{WEIGHT} and {BIAS} must be a bf16 [1, {input_width}] weight and a bf16 [1] bias; the pack has {:?} and {:?}",
            w.map(|e| (e.dtype.clone(), e.shape.clone())),
            b.map(|e| (e.dtype.clone(), e.shape.clone()))
        )),
    }
}

/// A plain bf16 draft vector (`mtp_fusion.gate1` / `gate2`) validated against the hidden width.
fn load_draft_gate(ck: &Checkpoint, name: &str, hidden: usize) -> Result<DevBuf, String> {
    let e = entry(ck, name)?;
    if e.dtype != "BF16" || e.shape != [hidden] {
        return Err(format!("{name} must be BF16 [{hidden}], got {} {:?}", e.dtype, e.shape));
    }
    dev_bf16(ck, name)
}

/// Whether the logit-correction slot scales have the layout the kernel reads: a bf16 vector of one entry per slot.
fn slot_scale_layout_ok(entry: &Entry, slots: usize) -> bool {
    entry.dtype == "BF16" && entry.shape == [slots]
}

/// The logit-correction slot scales (`model.dfly_layers.logit_correction.slot_scale`), validated before loading: the kernel
/// indexes one bf16 scale per draft slot, so a wrong dtype or length is an error naming the tensor, never a silent read.
fn load_slot_scale(ck: &Checkpoint, name: &str, slots: usize) -> Result<DevBuf, String> {
    let e = entry(ck, name)?;
    if !slot_scale_layout_ok(e, slots) {
        return Err(format!("{name} must be BF16 [{slots}], got {} {:?}", e.dtype, e.shape));
    }
    dev_bf16(ck, name)
}

/// Restores the thread-local weight arena when a model load returns, normally or through an early `?` error.
struct CurrentArenaGuard {
    previous: Option<std::sync::Arc<gb_cuda::arena::Arena>>,
}

impl CurrentArenaGuard {
    fn install(arena: std::sync::Arc<gb_cuda::arena::Arena>) -> Self {
        let previous = gb_cuda::arena::current();
        gb_cuda::arena::set_current(Some(arena));
        Self { previous }
    }
}

impl Drop for CurrentArenaGuard {
    fn drop(&mut self) {
        gb_cuda::arena::set_current(self.previous.take());
    }
}

pub struct DeviceWeights {
    pub embed: DevBuf,
    pub final_norm: DevBuf,
    pub hc_fn: DevBuf,
    pub hc_base: DevBuf,
    pub hc_scale: DevBuf,
    pub lm_head: Linear,
    pub layers: Vec<LayerWeights>,
    pub dfly: DflyWeights,
}

impl DeviceWeights {
    pub fn load(model_dir: &std::path::Path, ck: &Checkpoint, cfg: &HyV4FlashConfig) -> Result<Self, String> {
        Self::load_sharded(model_dir, ck, cfg, None)
    }

    pub fn load_sharded(
        model_dir: &std::path::Path,
        ck: &Checkpoint,
        cfg: &HyV4FlashConfig,
        shard: Option<&super::tp::Hy4ShardTable>,
    ) -> Result<Self, String> {
        let integrated = gb_cuda::rt::device_is_integrated();
        let use_fp8 = gb_cuda::b300_fp8::enabled();
        gb_cuda::exl3_linear::prefill_init().map_err(cuda)?;
        if integrated {
            evict_safetensors_page_cache(model_dir);
        }
        let arena = gb_cuda::arena::Arena::new(64 << 20);
        let _arena_guard = CurrentArenaGuard::install(arena.clone());
        // When B300 FP8 is active, dense EXL3 weights stage into a temporary arena that drops immediately after GPU
        // repacking, and MoE layers stream in 8-layer batches so peak VRAM stays well below B300's 275 GiB HBM3e.
        let temp_exl3_arena = use_fp8.then(|| gb_cuda::arena::Arena::new(64 << 20));
        let exl3_arena: &Arena = temp_exl3_arena.as_deref().unwrap_or(&arena);

        let mut loader = Loader::new();
        let embed = load_bf16_queued(ck, "model.embed_tokens.weight", &arena, &mut loader)?;
        let final_norm = dev_f32(ck, "model.norm.weight")?;
        let mut lm_head = Linear::Exl3(load_exl3_queued(ck, "lm_head", exl3_arena, &mut loader)?);

        enum PendingFfn {
            Dense {
                mlp: GatedMlp,
                post_norm: DevBuf,
            },
            Moe {
                router: MoeRouter,
                router_bias: DevBuf,
                experts: Option<Hy4MoeExperts>,
                dims: MoeDims,
                prefix: String,
                shared: GatedMlp,
                latent_down: Linear,
                latent_up: Linear,
                combine_norm: DevBuf,
            },
        }
        struct PendingLayer {
            attn_hc: HcWeights,
            mlp_hc: HcWeights,
            attention: AttentionWeights,
            ffn: PendingFfn,
            engram: Option<EngramWeights>,
        }

        let mut pending_layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("model.layers.{l}");
            let sparse = cfg.layer_types[l] == "deepseek_sparse_attention";
            let heads = if sparse { cfg.heads } else { cfg.swa_heads };
            let head_range = shard.map_or(0..heads, |s| s.head_range(sparse));
            let attention = AttentionWeights::load_sharded(
                ck,
                &format!("{p}.self_attn"),
                heads,
                head_range,
                sparse,
                &arena,
                exl3_arena,
                &mut loader,
            )?;
            let ffn = if l == 0 {
                let inter_range = shard.map_or(0..cfg.dense_intermediate, |s| s.dense_inter.clone());
                PendingFfn::Dense {
                    mlp: GatedMlp::load_queued_split_sharded(
                        ck,
                        &format!("{p}.mlp"),
                        cfg.dense_intermediate,
                        inter_range,
                        &arena,
                        exl3_arena,
                        &mut loader,
                    )?,
                    post_norm: dev_f32(ck, &format!("{p}.mlp.post_fc2_norm.weight"))?,
                }
            } else {
                let dims = MoeDims {
                    hidden: cfg.moe.latent,
                    inter: cfg.moe.intermediate,
                    experts: cfg.moe.experts,
                    topk: cfg.moe.top_k,
                    scale: cfg.moe.scaling as f32,
                    limit: cfg.moe.swiglu_limit as f32,
                };
                let gate = as_f16(ck, &format!("{p}.mlp.gate.weight"))?;
                let bias = as_f32(ck, &format!("{p}.mlp.gate.e_score_correction_bias"))?;
                let router = MoeRouter::new(&gate, &bias, cfg.hidden, cfg.moe.top_k, cfg.moe.scaling as f32).map_err(cuda)?;
                let router_bias = DevBuf::from_slice(&bias).map_err(cuda)?;
                let experts = if use_fp8 {
                    None // Stream-loaded and repacked in 8-layer batches below
                } else {
                    let ex = match try_queue_uniform_experts(ck, &p, dims, &arena, &mut loader)? {
                        Some(ex) => ex,
                        None => {
                            let mut gs = Vec::with_capacity(cfg.moe.experts);
                            let mut us = Vec::with_capacity(cfg.moe.experts);
                            let mut ds = Vec::with_capacity(cfg.moe.experts);
                            for e in 0..cfg.moe.experts {
                                let ep = format!("{p}.mlp.experts.{e}");
                                gs.push(ck.load_group(&format!("{ep}.gate_proj")).map_err(|e| e.to_string())?);
                                us.push(ck.load_group(&format!("{ep}.up_proj")).map_err(|e| e.to_string())?);
                                ds.push(ck.load_group(&format!("{ep}.down_proj")).map_err(|e| e.to_string())?);
                            }
                            MoeExperts::from_groups(&gs, &us, &ds, dims).map_err(cuda)?
                        }
                    };
                    Some(Hy4MoeExperts::Exl3(ex))
                };
                PendingFfn::Moe {
                    router,
                    router_bias,
                    experts,
                    dims,
                    prefix: p.clone(),
                    shared: GatedMlp::load_queued_split(
                        ck,
                        &format!("{p}.mlp.shared_experts"),
                        cfg.moe.intermediate,
                        &arena,
                        exl3_arena,
                        &mut loader,
                    )?,
                    latent_down: Linear::load_queued_split(
                        ck,
                        &format!("{p}.mlp.routed_expert_down_proj"),
                        &arena,
                        exl3_arena,
                        &mut loader,
                    )?,
                    latent_up: Linear::load_queued_split(
                        ck,
                        &format!("{p}.mlp.routed_expert_up_proj"),
                        &arena,
                        exl3_arena,
                        &mut loader,
                    )?,
                    combine_norm: dev_f32(ck, &format!("{p}.mlp.combine_output_norm.weight"))?,
                }
            };
            let engram = cfg
                .engram
                .zero_based_layers()
                .contains(&l)
                .then(|| EngramWeights::load(ck, &format!("{p}.engram_layer")))
                .transpose()?;
            pending_layers.push(PendingLayer {
                attn_hc: HcWeights::load(ck, &format!("{p}.hc_attn_layer.hc_pre"), &format!("{p}.input_layernorm.weight"))?,
                mlp_hc: HcWeights::load(
                    ck,
                    &format!("{p}.hc_mlp_layer.hc_pre"),
                    &format!("{p}.post_attention_layernorm.weight"),
                )?,
                attention,
                ffn,
                engram,
            });
            if integrated {
                evict_safetensors_page_cache(model_dir);
                #[cfg(target_os = "linux")]
                unsafe {
                    libc::malloc_trim(0);
                }
                if let Some(host) = crate::hostmem::MemInfo::read() {
                    let host_avail = host.available as f64 / (1024.0 * 1024.0 * 1024.0);
                    eprintln!("hy4 load layer {l}/42: host_avail={:.2} GiB", host_avail);
                    if host.available < super::memory::MEM_AVAILABLE_FLOOR_BYTES {
                        return Err(format!("Unified memory safety floor reached at layer {l}: only {:.2} GiB available (< 2.50 GiB floor); stop unrelated GPU/TTS services or reduce max_model_len", host_avail));
                    }
                } else {
                    eprintln!("hy4 load layer {l}/42: host_avail=0.00 GiB");
                }
            }
        }
        let mut draft = Vec::new();
        for j in 0..cfg.dfly.layers {
            let p = format!("model.dfly_layers.{j}");
            let mut attention =
                AttentionWeights::load(ck, &format!("{p}.self_attn"), cfg.heads, false, &arena, exl3_arena, &mut loader)?;
            attention.sparse = true; // aliases the target's sparse Q4 cache; has no indexer of its own
            draft.push(DflyLayer {
                input_norm: dev_f32(ck, &format!("{p}.input_layernorm.weight"))?,
                post_norm: dev_f32(ck, &format!("{p}.post_attention_layernorm.weight"))?,
                attention,
                mlp: GatedMlp::load_queued_split(ck, &format!("{p}.mlp"), 3 * cfg.hidden, &arena, exl3_arena, &mut loader)?,
            });
        }
        let (fusion_gate1, fusion_gate2) = if cfg.dfly.has_fuse012() {
            (
                Some(load_draft_gate(ck, "model.dfly_layers.mtp_fusion.gate1", cfg.hidden)?),
                Some(load_draft_gate(ck, "model.dfly_layers.mtp_fusion.gate2", cfg.hidden)?),
            )
        } else {
            (None, None)
        };
        let correction = if cfg.dfly.enable_logit_correction {
            let p = "model.dfly_layers.logit_correction";
            DraftCorrection::Logit {
                hidden_norm: dev_f32(ck, &format!("{p}.hidden_norm.weight"))?,
                embed_norm: dev_f32(ck, &format!("{p}.embed_norm.weight"))?,
                gate_proj: Linear::load(ck, &format!("{p}.gate_proj"))?,
                up_proj: Linear::load(ck, &format!("{p}.up_proj"))?,
                down_proj: Linear::load(ck, &format!("{p}.down_proj"))?,
                out_proj: Linear::load(ck, &format!("{p}.out_proj"))?,
                slot_scale: load_slot_scale(ck, &format!("{p}.slot_scale"), cfg.dfly.logit_correction_num_slots)?,
                rank: cfg.dfly.logit_correction_rank,
                intermediate: cfg.dfly.logit_correction_intermediate_size,
                num_slots: cfg.dfly.logit_correction_num_slots,
            }
        } else {
            DraftCorrection::Hidden {
                hidden_norm: dev_f32(ck, "model.dfly_layers.hidden_correction.hidden_norm.weight")?,
                embed_norm: dev_f32(ck, "model.dfly_layers.hidden_correction.embed_norm.weight")?,
                correction: GatedMlp::load(ck, "model.dfly_layers.hidden_correction", cfg.hidden)?,
            }
        };
        let conf_input = if cfg.dfly.confidence_head_with_lc { cfg.hidden + cfg.dfly.logit_correction_rank } else { cfg.hidden };
        let mut dfly = DflyWeights {
            layers: draft,
            final_norm: dev_f32(ck, "model.dfly_layers.final_norm.weight")?,
            enorm: dev_f32(ck, "model.dfly_layers.mtp_fusion.enorm.weight")?,
            hnorm: dev_f32(ck, "model.dfly_layers.mtp_fusion.hnorm.weight")?,
            eh: Linear::load(ck, "model.dfly_layers.mtp_fusion.eh_proj")?,
            fusion_gate: dev_bf16(ck, "model.dfly_layers.mtp_fusion.gate")?,
            fusion_gate1,
            fusion_gate2,
            correction,
            confidence: load_confidence_head(ck, conf_input)?,
        };
        let hc_fn = dev_f32(ck, "model.hc_head.hc_head_fn")?;
        let hc_base = dev_f32(ck, "model.hc_head.hc_head_base")?;
        let hc_scale = dev_f32(ck, "model.hc_head.hc_head_scale")?;
        let rep = loader.run(&LoaderOptions::from_env()).map_err(|e| format!("hy4 parallel loader: {e}"))?;
        let gib = rep.bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let gbps = if rep.seconds > 0.0 { (rep.bytes as f64 / 1e9) / rep.seconds } else { 0.0 };
        eprintln!(
            "hy4 loader: {:.2} GiB ({} jobs, {} spans) in {:.2}s ({:.1} GB/s, {} workers)",
            gib, rep.jobs, rep.spans, rep.seconds, gbps, rep.workers
        );

        if use_fp8 {
            let t_fp8 = std::time::Instant::now();
            let repack_st = Stream::new_nonblocking().map_err(cuda)?;
            let mut retired: Vec<Exl3Weights> = Vec::new();
            let mut max_ws = gb_cuda::b300_fp8::B300Fp8Linear::repack_ws_bytes(cfg.hidden, cfg.vocab);
            for pl in &pending_layers {
                for lin in [&pl.attention.q_a, &pl.attention.q_b, &pl.attention.kv_a, &pl.attention.gate, &pl.attention.o] {
                    if let Linear::Exl3(w) = lin {
                        max_ws = max_ws.max(gb_cuda::b300_fp8::B300Fp8Linear::repack_ws_bytes(w.k, w.n));
                    }
                }
                match &pl.ffn {
                    PendingFfn::Dense { mlp, .. } => {
                        for lin in [&mlp.gate, &mlp.up, &mlp.down] {
                            if let Linear::Exl3(w) = lin {
                                max_ws = max_ws.max(gb_cuda::b300_fp8::B300Fp8Linear::repack_ws_bytes(w.k, w.n));
                            }
                        }
                    }
                    PendingFfn::Moe { shared, latent_down, latent_up, .. } => {
                        for lin in [&shared.gate, &shared.up, &shared.down, latent_down, latent_up] {
                            if let Linear::Exl3(w) = lin {
                                max_ws = max_ws.max(gb_cuda::b300_fp8::B300Fp8Linear::repack_ws_bytes(w.k, w.n));
                            }
                        }
                    }
                }
            }
            let mut dense_ws = DevBuf::alloc(max_ws).map_err(cuda)?;
            let mut dense_fp8_bytes = 0usize;
            dense_fp8_bytes += lm_head.repack_b300_fp8(&mut dense_ws, &repack_st, &mut retired)?;
            for (l, pl) in pending_layers.iter_mut().enumerate() {
                let sparse = cfg.layer_types[l] == "deepseek_sparse_attention";
                let total_heads = if sparse { cfg.heads } else { cfg.swa_heads };
                let head_range = shard.map_or(0..total_heads, |s| s.head_range(sparse));
                dense_fp8_bytes +=
                    pl.attention.repack_b300_fp8_sharded(head_range, total_heads, &mut dense_ws, &repack_st, &mut retired)?;
                match &mut pl.ffn {
                    PendingFfn::Dense { mlp, .. } => {
                        let inter_range = shard.map_or(0..cfg.dense_intermediate, |s| s.dense_inter.clone());
                        dense_fp8_bytes += mlp.repack_b300_fp8_sharded(
                            inter_range,
                            cfg.dense_intermediate,
                            &mut dense_ws,
                            &repack_st,
                            &mut retired,
                        )?;
                    }
                    PendingFfn::Moe { shared, latent_down, latent_up, .. } => {
                        dense_fp8_bytes += shared.repack_b300_fp8(&mut dense_ws, &repack_st, &mut retired)?;
                        dense_fp8_bytes += latent_down.repack_b300_fp8(&mut dense_ws, &repack_st, &mut retired)?;
                        dense_fp8_bytes += latent_up.repack_b300_fp8(&mut dense_ws, &repack_st, &mut retired)?;
                    }
                }
            }
            for dl in &mut dfly.layers {
                dense_fp8_bytes += dl.attention.repack_b300_fp8(&mut dense_ws, &repack_st, &mut retired)?;
                dense_fp8_bytes += dl.mlp.repack_b300_fp8(&mut dense_ws, &repack_st, &mut retired)?;
            }
            dense_fp8_bytes += dfly.eh.repack_b300_fp8(&mut dense_ws, &repack_st, &mut retired)?;
            match &mut dfly.correction {
                DraftCorrection::Hidden { correction, .. } => {
                    dense_fp8_bytes += correction.repack_b300_fp8(&mut dense_ws, &repack_st, &mut retired)?;
                }
                DraftCorrection::Logit { gate_proj, up_proj, down_proj, out_proj, .. } => {
                    dense_fp8_bytes += gate_proj.repack_b300_fp8(&mut dense_ws, &repack_st, &mut retired)?;
                    dense_fp8_bytes += up_proj.repack_b300_fp8(&mut dense_ws, &repack_st, &mut retired)?;
                    dense_fp8_bytes += down_proj.repack_b300_fp8(&mut dense_ws, &repack_st, &mut retired)?;
                    dense_fp8_bytes += out_proj.repack_b300_fp8(&mut dense_ws, &repack_st, &mut retired)?;
                }
            }
            repack_st.sync().map_err(cuda)?;
            drop(retired);
            drop(dense_ws);
            drop(temp_exl3_arena);

            // Stream MoE layers in batches of 8 (~17.4 GiB peak temp EXL3) -> permanent FP8 (~3.38 GiB/layer)
            let moe_indices: Vec<usize> = pending_layers
                .iter()
                .enumerate()
                .filter_map(|(i, pl)| matches!(pl.ffn, PendingFfn::Moe { .. }).then_some(i))
                .collect();
            let moe_ws_bytes = gb_cuda::b300_fp8::B300Fp8Linear::repack_ws_bytes(cfg.moe.latent, cfg.moe.intermediate)
                .max(gb_cuda::b300_fp8::B300Fp8Linear::repack_ws_bytes(cfg.moe.intermediate, cfg.moe.latent));
            let mut moe_ws = DevBuf::alloc(moe_ws_bytes).map_err(cuda)?;
            let mut moe_io_bytes = 0u64;
            let mut moe_io_secs = 0.0f64;
            let mut moe_fp8_bytes = 0usize;
            let mut moe_fp8_layers = 0usize;
            let inter_range = shard.map_or(0..cfg.moe.intermediate, |s| s.moe_inter.clone());
            let (i0, i_local) = (inter_range.start, inter_range.len());
            let e_range = shard.map_or(0..cfg.moe.experts, |s| s.experts.clone());
            let (e_lo, e_local) = (e_range.start, e_range.len());
            let tp_moe = i_local < cfg.moe.intermediate;
            let batch_layers = if tp_moe { 4 } else { 8 };
            for chunk_idxs in moe_indices.chunks(batch_layers) {
                let mut batch_loader = Loader::new();
                let mut staged: Vec<(usize, MoeDims, Option<(DevBuf, ExpertRegion)>)> = Vec::with_capacity(chunk_idxs.len());
                for &idx in chunk_idxs {
                    let (prefix, dims) = match &pending_layers[idx].ffn {
                        PendingFfn::Moe { prefix, dims, .. } => (prefix.clone(), *dims),
                        _ => unreachable!(),
                    };
                    let uniform = queue_uniform_experts_range(
                        ck,
                        &prefix,
                        dims,
                        e_lo,
                        e_local,
                        |sz| gb_cuda::rt::Block::alloc(sz).map(|b| DevBuf::view(&std::sync::Arc::new(b), 0, sz)).map_err(cuda),
                        &mut batch_loader,
                    )?;
                    staged.push((idx, dims, uniform));
                }
                let brep =
                    batch_loader.run(&LoaderOptions::from_env()).map_err(|e| format!("hy4 b300_fp8 moe batch loader: {e}"))?;
                moe_io_bytes += brep.bytes;
                moe_io_secs += brep.seconds;
                for (idx, dims, uniform) in &staged {
                    let ex = match uniform {
                        Some((region, lay)) => {
                            let fp8 = if tp_moe {
                                gb_cuda::b300_fp8::B300Fp8Moe::from_exl3_region_tp(
                                    region,
                                    lay,
                                    *dims,
                                    i0,
                                    i_local,
                                    &mut moe_ws,
                                    &repack_st,
                                )
                                .map_err(cuda)?
                            } else {
                                gb_cuda::b300_fp8::B300Fp8Moe::from_exl3_region_range(
                                    region,
                                    lay,
                                    *dims,
                                    e_lo,
                                    e_local,
                                    &mut moe_ws,
                                    &repack_st,
                                )
                                .map_err(cuda)?
                            };
                            moe_fp8_bytes += fp8.wg.bytes()
                                + fp8.sg.bytes()
                                + fp8.wu.bytes()
                                + fp8.su.bytes()
                                + fp8.wd.bytes()
                                + fp8.sd.bytes();
                            moe_fp8_layers += 1;
                            Hy4MoeExperts::Fp8B300(fp8)
                        }
                        None => {
                            let p = match &pending_layers[*idx].ffn {
                                PendingFfn::Moe { prefix, .. } => prefix.clone(),
                                _ => unreachable!(),
                            };
                            let mut gs = Vec::with_capacity(dims.experts);
                            let mut us = Vec::with_capacity(dims.experts);
                            let mut ds = Vec::with_capacity(dims.experts);
                            for e in 0..dims.experts {
                                let ep = format!("{p}.mlp.experts.{e}");
                                gs.push(ck.load_group(&format!("{ep}.gate_proj")).map_err(|e| e.to_string())?);
                                us.push(ck.load_group(&format!("{ep}.up_proj")).map_err(|e| e.to_string())?);
                                ds.push(ck.load_group(&format!("{ep}.down_proj")).map_err(|e| e.to_string())?);
                            }
                            Hy4MoeExperts::Exl3(MoeExperts::from_groups(&gs, &us, &ds, *dims).map_err(cuda)?)
                        }
                    };
                    if let PendingFfn::Moe { experts, .. } = &mut pending_layers[*idx].ffn {
                        *experts = Some(ex);
                    }
                }
                repack_st.sync().map_err(cuda)?;
                drop(staged); // Frees this 8-layer temp EXL3 batch (~17.4 GiB) immediately!
            }
            drop(moe_ws);
            let total_s = t_fp8.elapsed().as_secs_f64();
            let moe_gib = moe_io_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let moe_gbps = if moe_io_secs > 0.0 { (moe_io_bytes as f64 / 1e9) / moe_io_secs } else { 0.0 };
            eprintln!(
                "hy4 b300_fp8: dense={:.2} GiB + moe={}L {:.2} GiB (loaded {:.2} GiB EXL3 at {:.1} GB/s) repacked in {:.2}s",
                dense_fp8_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                moe_fp8_layers,
                moe_fp8_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                moe_gib,
                moe_gbps,
                total_s
            );
        } else {
            drop(temp_exl3_arena);
        }

        let layers: Vec<LayerWeights> = pending_layers
            .into_iter()
            .map(|pl| LayerWeights {
                attn_hc: pl.attn_hc,
                mlp_hc: pl.mlp_hc,
                attention: pl.attention,
                ffn: match pl.ffn {
                    PendingFfn::Dense { mlp, post_norm } => FfnWeights::Dense { mlp, post_norm },
                    PendingFfn::Moe { router, router_bias, experts, shared, latent_down, latent_up, combine_norm, .. } => {
                        FfnWeights::Moe {
                            router,
                            router_bias,
                            experts: experts.expect("MoE experts loaded"),
                            shared,
                            latent_down,
                            latent_up,
                            combine_norm,
                        }
                    }
                },
                engram: pl.engram,
            })
            .collect();

        Ok(Self { embed, final_norm, hc_fn, hc_base, hc_scale, lm_head, layers, dfly })
    }
}

#[cfg(target_os = "linux")]
fn evict_safetensors_page_cache(model_dir: &std::path::Path) {
    use std::fs::File;
    use std::os::unix::io::AsRawFd;
    if let Ok(rd) = std::fs::read_dir(model_dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s.ends_with(".safetensors") {
                if let Ok(f) = File::open(&path) {
                    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
                    unsafe {
                        if len > 0 {
                            let ptr = libc::mmap(
                                std::ptr::null_mut(),
                                len as usize,
                                libc::PROT_READ,
                                libc::MAP_PRIVATE,
                                f.as_raw_fd(),
                                0,
                            );
                            if ptr != libc::MAP_FAILED {
                                libc::madvise(ptr, len as usize, libc::MADV_DONTNEED);
                                libc::munmap(ptr, len as usize);
                            }
                        }
                        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                    }
                }
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn evict_safetensors_page_cache(_model_dir: &std::path::Path) {}
#[cfg(test)]
mod tests {
    #[test]
    fn pinned_prefill_route_needs_128_rows_the_gate_and_a_fitting_scratch() {
        use super::pinned_prefill_route;
        assert!(pinned_prefill_route(128, true, 64 << 20, 40 << 20));
        assert!(pinned_prefill_route(512, true, 64 << 20, 64 << 20), "an exact fit is a fit");
        assert!(!pinned_prefill_route(127, true, 64 << 20, 40 << 20), "decode-sized chunks keep the GEMV");
        assert!(!pinned_prefill_route(512, false, 64 << 20, 40 << 20), "a disabled gate keeps the GEMV");
        assert!(!pinned_prefill_route(512, true, 64 << 20, (64 << 20) + 1), "a scratch that would overflow keeps the GEMV");
    }

    #[test]
    fn glm_p2_route_gates_on_128_rows_support_and_scratch() {
        use super::glm_p2_route;
        assert!(glm_p2_route(128, true, 1 << 20, 1 << 20));
        assert!(!glm_p2_route(127, true, 1 << 20, 1 << 20), "decode-sized chunks keep the GEMV");
        assert!(!glm_p2_route(512, false, 1 << 20, 1 << 20), "an unsupported shape (kv_a N=576, odd k2) falls through");
        assert!(!glm_p2_route(512, true, (1 << 20) - 1, 1 << 20), "a short scratch falls through");
    }

    #[test]
    fn confidence_head_layout_is_a_bf16_row_and_a_bf16_bias() {
        use super::confidence_head_layout_ok;
        use gb_exl3::checkpoint::Entry;
        let e = |dtype: &str, shape: &[usize]| Entry {
            file: String::new(),
            dtype: dtype.into(),
            shape: shape.to_vec(),
            offsets: (0, 0),
        };
        assert!(confidence_head_layout_ok(&e("BF16", &[1, 3072]), &e("BF16", &[1]), 3072));
        assert!(!confidence_head_layout_ok(&e("F32", &[1, 3072]), &e("BF16", &[1]), 3072), "the kernel reads a bf16 row");
        assert!(
            !confidence_head_layout_ok(&e("BF16", &[1, 3071]), &e("BF16", &[1]), 3072),
            "a short row is not the hidden width"
        );
        assert!(!confidence_head_layout_ok(&e("BF16", &[1, 3072]), &e("BF16", &[2]), 3072), "a two-entry bias is not the head");
    }

    #[test]
    fn slot_scale_layout_is_a_bf16_vector_of_one_entry_per_slot() {
        use super::slot_scale_layout_ok;
        use gb_exl3::checkpoint::Entry;
        let e = |dtype: &str, shape: &[usize]| Entry {
            file: String::new(),
            dtype: dtype.into(),
            shape: shape.to_vec(),
            offsets: (0, 0),
        };
        assert!(slot_scale_layout_ok(&e("BF16", &[7]), 7));
        assert!(!slot_scale_layout_ok(&e("F32", &[7]), 7), "the kernel reads bf16 scales");
        assert!(!slot_scale_layout_ok(&e("BF16", &[6]), 7), "a short vector misses the last slot");
        assert!(!slot_scale_layout_ok(&e("BF16", &[7, 1]), 7), "the kernel reads one flat vector of slots");
    }

    #[test]
    fn current_arena_guard_clears_the_tls_arena_on_return_and_on_early_error() {
        use super::CurrentArenaGuard;
        gb_cuda::arena::set_current(None);
        let guard = CurrentArenaGuard::install(gb_cuda::arena::Arena::new(1 << 20));
        assert!(gb_cuda::arena::current().is_some(), "install sets the thread-local arena");
        drop(guard);
        assert!(gb_cuda::arena::current().is_none(), "dropping the guard clears the arena");

        fn fails(arena: std::sync::Arc<gb_cuda::arena::Arena>) -> Result<(), String> {
            let _guard = CurrentArenaGuard::install(arena);
            Err("early error".to_string())?;
            Ok(())
        }
        assert_eq!(fails(gb_cuda::arena::Arena::new(1 << 20)).unwrap_err(), "early error");
        assert!(gb_cuda::arena::current().is_none(), "an early `?` return clears the arena too");
    }

    #[test]
    fn kv_b_packing_preserves_every_sparse_and_swa_value() {
        for heads in [32usize, 64] {
            let rows: Vec<u16> = (0..heads * 448 * 512).map(|i| i as u16).collect();
            let (uk, uvt) = super::pack_kv_b(&rows, heads);
            assert_eq!(uk.len(), heads * 192 * 512);
            assert_eq!(uvt.len(), heads * 512 * 256);
            for h in [0, heads - 1] {
                for (d, c) in [(0, 0), (191, 511)] {
                    assert_eq!(uk[(h * 192 + d) * 512 + c], rows[(h * 448 + d) * 512 + c]);
                }
                for (n, c) in [(0, 0), (255, 511)] {
                    assert_eq!(uvt[(h * 512 + c) * 256 + n], rows[(h * 448 + 192 + n) * 512 + c]);
                }
            }
        }
    }
}
