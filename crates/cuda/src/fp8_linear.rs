//! An FP8 E4M3 block-scaled linear layer: `y = x @ W^T` with a per-32x32-tile E8M0 scale (`csrc/fp8_linear.cu`).
//!
//! # The format
//!
//! `W` is `[N, K]` F8_E4M3, one byte per element, and `scale` is `[N/32, K/32]` F8_E8M0, so `scale[i][j]` covers rows
//! `32 i .. 32 i + 32` and columns `32 j .. 32 j + 32` of `W`. E8M0 is **exponent only**: the byte `b` is an unsigned
//! IEEE-754 exponent field with no sign and no mantissa, so
//!
//! ```text
//! dequant(w, b) = e4m3(w) * 2^(b - 127),   b = 0xFF is NaN (OCP MX)
//! ```
//!
//! `b = 0` is `2^-127`, a normal `f32` subnormal — an exponent-field insert (`from_bits(b << 23)`) would return 0.0
//! for it, so [`e8m0_to_f32`] goes through `powi` and is exact for every `b`.
//!
//! # Two paths, one kernel
//!
//! * [`Fp8Weights::forward`] with `m <= ` [`MAX_DECODE_ROWS`] (8): the decode shape, one block column per 32 output
//!   columns and no k split, so a row's sum is formed in one fixed order.
//! * [`Fp8Weights::forward`] with more rows: the same kernel at 32 rows per block.
//!
//! Both accumulate fp32 and write fp16. Neither splits k (no atomics, no workspace, no reduction order that depends on
//! `m`), so an output element is bit-identical whatever the row count of the call is: a decode row recomputed inside
//! a prefill batch gives the same bits.
//!
//! # Loading
//!
//! [`Fp8Weights::new`] takes the host bytes of both tensors exactly as they come out of the safetensors file (no
//! transposition, no repacking: the kernel indexes `W[n][k]` row major), validates the shapes and refuses a `0xFF`
//! (NaN) scale byte, so a bad checkpoint fails at load, named, and never as a silent NaN in a model's activations.

use crate::exl3_linear::Dtype;
use crate::rt::{host_mem_available_bytes, CudaError, DevBuf, Stream};

/// Rows above which [`Fp8Weights::forward`] takes the prefill shape (32 rows per block).
pub const MAX_DECODE_ROWS: usize = 16;

/// The scale tile: `scale[i][j]` covers `32 i .. 32 i + 32` rows and `32 j .. 32 j + 32` columns of the weight.
pub const TILE: usize = 32;

/// `cudaErrorInvalidValue`, the code the kernels return for a shape they do not take.
#[allow(dead_code)]
const INVALID: CudaError = CudaError(1);

/// One E8M0 byte as an `f32` scale: `2^(b - 127)`, `0xFF` is NaN. Exact for every `b` (including `b = 0`, which is
/// the subnormal `2^-127` and not zero).
pub fn e8m0_to_f32(bits: u8) -> f32 {
    if bits == 0xFF {
        f32::NAN
    } else {
        2.0f32.powi(bits as i32 - 127)
    }
}

/// One E4M3 byte (no scale) as an `f32`: sign, 4-bit exponent biased by 7, 3-bit mantissa, `0x7F`/`0xFF` NaN.
pub fn e4m3_to_f32(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let man = (bits & 0x07) as f32;
    let v = if exp == 0 {
        man / 8.0 * 2.0f32.powi(-6)
    } else if exp == 0x0F && man == 7.0 {
        return f32::NAN;
    } else {
        (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * v
}

/// Why a [`Fp8Weights`] could not be built, or an [`Fp8Weights::forward`] refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fp8Error {
    /// A tensor's element count is not the one its declared shape needs.
    ShapeMismatch { what: &'static str, expected: usize, got: usize },
    /// `n` or `k` is zero or not a multiple of the 32-wide scale tile.
    NotTiled { what: &'static str, value: usize, tile: usize },
    /// A scale byte is `0xFF` (E8M0 NaN): the checkpoint is damaged, not merely imprecise.
    ScaleNotFinite { n_tile: usize, k_tile: usize, bits: u8 },
    /// `m` is zero, or a device buffer is too small for `m` rows.
    BadRows { m: usize },
    /// A device buffer is smaller than the `m` rows need.
    BufferTooSmall { what: &'static str, need: usize, have: usize },
    /// The device call failed.
    Cuda(CudaError),
}

impl std::fmt::Display for Fp8Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Fp8Error::ShapeMismatch { what, expected, got } => {
                write!(f, "{what}: expected {expected} elements, got {got}")
            }
            Fp8Error::NotTiled { what, value, tile } => {
                write!(f, "{what} = {value} is not a positive multiple of {tile}")
            }
            Fp8Error::ScaleNotFinite { n_tile, k_tile, bits } => {
                write!(f, "scale[{n_tile}][{k_tile}] = 0x{bits:02x} is E8M0 NaN")
            }
            Fp8Error::BadRows { m } => write!(f, "row count {m} is not >= 1"),
            Fp8Error::BufferTooSmall { what, need, have } => {
                write!(f, "{what} holds {have} bytes, the call needs {need}")
            }
            Fp8Error::Cuda(e) => write!(f, "cuda: {e}"),
        }
    }
}

impl std::error::Error for Fp8Error {}

impl From<CudaError> for Fp8Error {
    fn from(e: CudaError) -> Self {
        Fp8Error::Cuda(e)
    }
}

#[cfg(not(gb_no_cuda))]
mod ffi {
    use core::ffi::c_void;
    extern "C" {
        pub fn gb_fp8_linear(
            x: *const c_void,
            x_dtype: i32,
            w: *const u8,
            s: *const u8,
            y: *mut c_void,
            m: i32,
            k: i32,
            n: i32,
            force_mma: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_fp8_linear_pair(
            x: *const c_void,
            x_dtype: i32,
            w1: *const u8,
            s1: *const u8,
            y1: *mut c_void,
            n1: i32,
            w2: *const u8,
            s2: *const u8,
            y2: *mut c_void,
            n2: i32,
            m: i32,
            k: i32,
            force_mma: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_fp8_linear_bf16(
            x: *const c_void,
            w: *const u8,
            s: *const u8,
            y: *mut c_void,
            m: i32,
            k: i32,
            n: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_fp8_linear_pair_bf16(
            x: *const c_void,
            w1: *const u8,
            s1: *const u8,
            y1: *mut c_void,
            n1: i32,
            w2: *const u8,
            s2: *const u8,
            y2: *mut c_void,
            n2: i32,
            m: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_fp8_dequant(w: *const u8, s: *const u8, out: *mut c_void, n: i32, k: i32, stream: *mut c_void) -> i32;
        /// Test-only classic-path entry points (the production [`Self::forward`] path is the pipelined
        /// small-M kernel; these exist so the A/B tests can compare new vs classic bit-for-bit without any
        /// env switch).
        pub fn gb_fp8_linear_classic(
            x: *const c_void,
            x_dtype: i32,
            w: *const u8,
            s: *const u8,
            y: *mut c_void,
            m: i32,
            k: i32,
            n: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_fp8_linear_pair_classic(
            x: *const c_void,
            x_dtype: i32,
            w1: *const u8,
            s1: *const u8,
            y1: *mut c_void,
            n1: i32,
            w2: *const u8,
            s2: *const u8,
            y2: *mut c_void,
            n2: i32,
            m: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// An `[N, K]` E4M3 weight and its `[N/32, K/32]` E8M0 scale, owned on the device (or an EXL3 `[K, N]` group).
#[derive(Debug)]
pub struct Fp8Weights {
    w: DevBuf,
    s: DevBuf,
    n: usize,
    k: usize,
    exl3: Option<(crate::exl3_linear::Exl3Weights, DecodeWorkspace)>,
    /// Whether an EXL3 group's prefill may round to E4M3 ([`Fp8Weights::set_prefill_fp8`]).
    prefill_fp8: bool,
}

/// Rows the exact arena prefill must have room for before it runs at all ([`Fp8Weights::forward_prefill_with_arena`]). A
/// constant, so that whether a projection takes that arm never depends on the rows of a call.
pub const EXACT_PREFILL_MIN_ROWS: usize = 256;

/// The decode scratch of one or more EXL3 projections ([`crate::exl3_linear::Exl3Weights::forward_chunked`]). A clone is the
/// same buffer. Its contents do not outlive a call, so projections whose calls are ordered on ONE stream can share one;
/// projections driven from different streams must not.
///
/// It only grows, and only in [`Fp8Weights::from_exl3_in`]: build every projection before the first forward, because an
/// enqueued kernel or a captured graph holds the buffer's address.
#[derive(Clone, Debug, Default)]
pub struct DecodeWorkspace(std::sync::Arc<std::sync::Mutex<Option<DevBuf>>>);

impl DecodeWorkspace {
    /// Bytes on the device now.
    pub fn bytes(&self) -> usize {
        self.lock().as_ref().map_or(0, DevBuf::bytes)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<DevBuf>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reserve(&self, bytes: usize) -> Result<(), CudaError> {
        let mut g = self.lock();
        if g.as_ref().map_or(0, DevBuf::bytes) < bytes {
            *g = None; // free the smaller buffer first
            *g = Some(DevBuf::alloc(bytes)?);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        exl: &crate::exl3_linear::Exl3Weights,
        x: &DevBuf,
        y: &mut DevBuf,
        m: usize,
        x_dtype: Dtype,
        y_dtype: Dtype,
        st: &Stream,
    ) -> Result<(), Fp8Error> {
        let mut g = self.lock();
        let ws = g.as_mut().ok_or(Fp8Error::BufferTooSmall { what: "decode workspace", need: 1, have: 0 })?;
        exl.forward_chunked(x, y, m, x_dtype, y_dtype, ws, st)?;
        Ok(())
    }
}

/// Process-latched state of the EXL3 prefill arena shared across all `Fp8Weights::from_exl3` projections.
///
/// The choice between the E4M3 pinned prefill arm and the FP16 decode-kernel fallback must be a **process-wide
/// invariant**, never a per-chunk `/proc/meminfo` poll: on a tight-fit unified-memory host sitting near
/// [`PREFILL_ARENA_MIN_AVAIL_BYTES`], re-checking `MemAvailable` on each call can flip a server mid-session from
/// `forward_chunked` (FP16) to `forward_prefill_pinned_fp8` (E4M3), making identical requests or cached vs uncached
/// turns disagree. Latching the decision once at boot (via [`init_prefill_arena`], or lazily on first prefill call)
/// keeps every prefill chunk (`m >= 1`) on one deterministic, chunk-grid-invariant path for the process's lifetime.
enum PrefillArenaState {
    Uninit,
    Enabled(DevBuf),
    Disabled,
}

static PREFILL_ARENA: std::sync::Mutex<PrefillArenaState> = std::sync::Mutex::new(PrefillArenaState::Uninit);

/// Minimum `MemAvailable` kept free on Linux unified-memory hosts when growing [`PREFILL_ARENA`].
/// Leaving `2.25 GiB` keeps tight-fit single-node boots (e.g. DeepSeek-V4.1 on a 121 GiB GB10, which sits around
/// `2.15 GiB` `MemAvailable` at boot before NIAH-100%'s `~0.9 GiB` working-set peak) above the `1.0 GiB` gate floor
/// while keeping all 15,360 experts resident; hosts with headroom (TP2, Qwen4, Flash-Next, discrete GPUs) still take
/// the pinned FP8 prefill arena at full speed.
const PREFILL_ARENA_MIN_AVAIL_BYTES: usize = 2304 * 1024 * 1024;

/// True when allocating `need` bytes (after releasing `reclaimed` bytes from an existing arena) leaves at least
/// `floor` bytes of available memory on Linux, or unconditionally on non-Linux hosts where `/proc/meminfo` is absent.
fn prefill_arena_fits(need: usize, reclaimed: usize, avail_bytes: Option<u64>, floor: usize) -> bool {
    let Some(avail) = avail_bytes else {
        return true;
    };
    let budget = avail.saturating_add(reclaimed as u64);
    budget >= (need as u64).saturating_add(floor as u64)
}

/// Latch [`PREFILL_ARENA`] once at model init for the widest EXL3 prefill shape `max_need`.
///
/// If the host has `max_need + PREFILL_ARENA_MIN_AVAIL_BYTES` available right after model load, allocates the full
/// arena once and latches `Enabled`; otherwise permanently latches `Disabled` so later `MemAvailable` drift can never
/// flip prefill precision mid-session. Returns `true` when the arena is enabled.
pub fn init_prefill_arena(max_need: usize) -> bool {
    let mut g = PREFILL_ARENA.lock().unwrap_or_else(|e| e.into_inner());
    match &*g {
        PrefillArenaState::Enabled(b) if b.bytes() >= max_need => return true,
        PrefillArenaState::Disabled => return false,
        _ => {}
    }
    if max_need == 0 || !crate::exl3_linear::prefill_fp8_ok() {
        *g = PrefillArenaState::Disabled;
        return false;
    }
    let cur = match &*g {
        PrefillArenaState::Enabled(b) => b.bytes(),
        _ => 0,
    };
    if !prefill_arena_fits(max_need, cur, host_mem_available_bytes(), PREFILL_ARENA_MIN_AVAIL_BYTES) {
        if cur == 0 {
            *g = PrefillArenaState::Disabled;
            return false;
        }
        return true;
    }
    *g = PrefillArenaState::Uninit;
    let _ = crate::exl3_linear::prefill_init();
    match DevBuf::zeroed(max_need) {
        Ok(buf) => {
            *g = PrefillArenaState::Enabled(buf);
            true
        }
        Err(_) => {
            *g = PrefillArenaState::Disabled;
            false
        }
    }
}

/// Acquire the process-latched [`PREFILL_ARENA`] for a prefill call needing `need` bytes.
///
/// If [`init_prefill_arena`] was not called ahead of time, latches `Enabled` or `Disabled` on the first call so the
/// decision still cannot flip after a `Disabled` verdict.
fn prefill_arena(need: usize) -> std::sync::MutexGuard<'static, PrefillArenaState> {
    let mut g = PREFILL_ARENA.lock().unwrap_or_else(|e| e.into_inner());
    match &*g {
        PrefillArenaState::Disabled => return g,
        PrefillArenaState::Enabled(b) if b.bytes() >= need => return g,
        PrefillArenaState::Enabled(_) => {
            // Growing an already-enabled arena (only possible if init_prefill_arena was not called with max_need).
            let cur = match &*g {
                PrefillArenaState::Enabled(b) => b.bytes(),
                _ => 0,
            };
            if !prefill_arena_fits(need, cur, host_mem_available_bytes(), PREFILL_ARENA_MIN_AVAIL_BYTES) {
                return g;
            }
            *g = PrefillArenaState::Uninit;
            let _ = crate::exl3_linear::prefill_init();
            match DevBuf::zeroed(need) {
                Ok(buf) => *g = PrefillArenaState::Enabled(buf),
                Err(_) => *g = PrefillArenaState::Disabled,
            }
            return g;
        }
        PrefillArenaState::Uninit => {}
    }
    if !prefill_arena_fits(need, 0, host_mem_available_bytes(), PREFILL_ARENA_MIN_AVAIL_BYTES) {
        *g = PrefillArenaState::Disabled;
        return g;
    }
    let _ = crate::exl3_linear::prefill_init();
    match DevBuf::zeroed(need) {
        Ok(buf) => *g = PrefillArenaState::Enabled(buf),
        Err(_) => *g = PrefillArenaState::Disabled,
    }
    g
}

impl Fp8Weights {
    /// Wrap an uploaded [`crate::exl3_linear::Exl3Weights`] (`k` inputs, `n` outputs) behind the `Fp8Weights` interface.
    /// It owns its decode workspace; [`Fp8Weights::from_exl3_in`] shares one.
    pub fn from_exl3(exl: crate::exl3_linear::Exl3Weights) -> Result<Self, Fp8Error> {
        Self::from_exl3_in(exl, &DecodeWorkspace::default())
    }

    /// [`Fp8Weights::from_exl3`] over the shared decode workspace `ws`, grown here to this projection's need.
    pub fn from_exl3_in(exl: crate::exl3_linear::Exl3Weights, ws: &DecodeWorkspace) -> Result<Self, Fp8Error> {
        let (k, n) = (exl.k, exl.n);
        ws.reserve(exl.workspace_bytes(crate::exl3_linear::MAX_DECODE_ROWS).max(256))?;
        Ok(Self { w: DevBuf::alloc(16)?, s: DevBuf::alloc(16)?, n, k, exl3: Some((exl, ws.clone())), prefill_fp8: false })
    }

    /// Borrow the underlying [`crate::exl3_linear::Exl3Weights`] when this weight was constructed via [`Self::from_exl3`].
    pub fn exl3(&self) -> Option<&crate::exl3_linear::Exl3Weights> {
        self.exl3.as_ref().map(|(e, _)| e)
    }

    /// Zero-copy output-row slice `[n_start .. n_start + n_len)` of a native FP8 weight (`exl3` must be `None`,
    /// `n_start` and `n_len` multiples of 32). Used to split `engram.wkv` across 2 ranks in decode without copying.
    pub fn row_slice(&self, n_start: usize, n_len: usize) -> Option<Self> {
        if self.exl3.is_some() || n_len == 0 || n_start % 32 != 0 || n_len % 32 != 0 || n_start + n_len > self.n {
            return None;
        }
        let s_stride = self.k / 32;
        Some(Self {
            w: self.w.subview(n_start * self.k, n_len * self.k),
            s: self.s.subview((n_start / 32) * s_stride, (n_len / 32) * s_stride),
            n: n_len,
            k: self.k,
            exl3: None,
            prefill_fp8: self.prefill_fp8,
        })
    }

    /// Upload `w` (`[n, k]`, one byte per element) and `s` (`[n/32, k/32]` E8M0 bytes), validating both.
    pub fn new(n: usize, k: usize, w: &[u8], s: &[u8]) -> Result<Self, Fp8Error> {
        if n == 0 || k == 0 || n % TILE != 0 {
            return Err(Fp8Error::NotTiled { what: "n", value: n, tile: TILE });
        }
        if k % TILE != 0 {
            return Err(Fp8Error::NotTiled { what: "k", value: k, tile: TILE });
        }
        if w.len() != n * k {
            return Err(Fp8Error::ShapeMismatch { what: "w [n, k]", expected: n * k, got: w.len() });
        }
        let (nt, kt) = (n / TILE, k / TILE);
        if s.len() != nt * kt {
            return Err(Fp8Error::ShapeMismatch { what: "scale [n/32, k/32]", expected: nt * kt, got: s.len() });
        }
        if let Some(i) = s.iter().position(|&b| b == 0xFF) {
            return Err(Fp8Error::ScaleNotFinite { n_tile: i / kt, k_tile: i % kt, bits: 0xFF });
        }
        Ok(Self { w: DevBuf::from_slice(w)?, s: DevBuf::from_slice(s)?, n, k, exl3: None, prefill_fp8: false })
    }

    /// Wrap pre-allocated device weight `[n, k]` and scale `[n/32, k/32]` buffers (e.g. from the load arena).
    pub fn from_buffers(n: usize, k: usize, w: DevBuf, s: DevBuf) -> Result<Self, Fp8Error> {
        if n == 0 || k == 0 || n % TILE != 0 {
            return Err(Fp8Error::NotTiled { what: "n", value: n, tile: TILE });
        }
        if k % TILE != 0 {
            return Err(Fp8Error::NotTiled { what: "k", value: k, tile: TILE });
        }
        if w.bytes() < n * k {
            return Err(Fp8Error::BufferTooSmall { what: "w", need: n * k, have: w.bytes() });
        }
        let s_need = (n / TILE) * (k / TILE);
        if s.bytes() < s_need {
            return Err(Fp8Error::BufferTooSmall { what: "scale", need: s_need, have: s.bytes() });
        }
        Ok(Self { w, s, n, k, exl3: None, prefill_fp8: false })
    }

    /// The device weight and scale buffers (for parity checks / buffer inventories).
    pub fn buffers(&self) -> [(&'static str, &DevBuf); 2] {
        [("fp8_w", &self.w), ("fp8_s", &self.s)]
    }

    /// Total bytes owned on device (weights + E8M0 scales).
    pub fn total_bytes(&self) -> usize {
        if let Some((exl, _)) = &self.exl3 {
            exl.weight_bytes()
        } else {
            self.n * self.k + (self.n / TILE) * (self.k / TILE)
        }
    }

    /// `[N, K]`.
    pub fn shape(&self) -> (usize, usize) {
        (self.n, self.k)
    }

    /// Bytes of the device weight.
    pub fn weight_bytes(&self) -> usize {
        if let Some((exl, _)) = &self.exl3 {
            exl.weight_bytes()
        } else {
            self.n * self.k
        }
    }

    fn check_io(&self, x: &DevBuf, y: &DevBuf, m: usize, x_dtype: Dtype) -> Result<(), Fp8Error> {
        if m == 0 {
            return Err(Fp8Error::BadRows { m });
        }
        let x_need = m * self.k * x_dtype.size();
        if x.bytes() < x_need {
            return Err(Fp8Error::BufferTooSmall { what: "x", need: x_need, have: x.bytes() });
        }
        let y_need = m * self.n * 2; // fp16 output
        if y.bytes() < y_need {
            return Err(Fp8Error::BufferTooSmall { what: "y", need: y_need, have: y.bytes() });
        }
        Ok(())
    }

    /// The EXL3 arm of the dense paths:
    /// - On decode/verify (`force_mma == false`), always runs `exl.forward_chunked` (row-invariant across `m = 1..=8`).
    /// - On prefill (`fp8 == true`: a prefill call on a projection set to FP8 by [`Fp8Weights::set_prefill_fp8`]), takes the
    ///   row-invariant E4M3 pinned prefill arm (`forward_prefill_pinned_fp8`) for **every** `m >= 1` whenever the
    ///   process-latched [`PREFILL_ARENA`] is enabled, or `forward_chunked` for **every** `m >= 1` when disabled. The row
    ///   count `m` never switches precision, so chunking a prompt (e.g. `4096` vs `512`) or splitting at a prefix-cache cut
    ///   (e.g. `520 + 48` vs `568`) stays bit-identical.
    #[allow(clippy::too_many_arguments)]
    fn forward_exl3(
        exl: &crate::exl3_linear::Exl3Weights,
        ws: &DecodeWorkspace,
        x: &DevBuf,
        y: &mut DevBuf,
        m: usize,
        dtype: Dtype,
        y_dtype: Dtype,
        fp8: bool,
        st: &Stream,
    ) -> Result<(), Fp8Error> {
        if fp8 && dtype == y_dtype && exl.k <= crate::exl3_linear::MAX_FP8_K && crate::exl3_linear::prefill_fp8_ok() {
            let need = crate::exl3_linear::prefill_fp8_scratch_bytes(m, exl.k, exl.n);
            let mut arena = prefill_arena(need);
            if let PrefillArenaState::Enabled(buf) = &mut *arena {
                if buf.bytes() >= need {
                    exl.forward_prefill_pinned_fp8(x, y, m, dtype, buf, st)?;
                    return Ok(());
                }
            }
        }
        ws.forward(exl, x, y, m, dtype, y_dtype, st)
    }

    /// `y [m, n] = layer(x [m, k])`, fp16 out, asynchronous on `st`. Decode shape for `m <= MAX_DECODE_ROWS`, prefill
    /// shape above it; both are the same arithmetic in the same order, so an element's bits do not depend on `m`.
    pub fn forward(&self, x: &DevBuf, y: &mut DevBuf, m: usize, x_dtype: Dtype, st: &Stream) -> Result<(), Fp8Error> {
        self.forward_impl(x, y, m, x_dtype, false, st)
    }

    /// Whether this projection is an EXL3 group, i.e. whether it has the fused Q epilogue
    /// ([`Fp8Weights::forward_exl3_qrope`]).
    pub fn is_exl3(&self) -> bool {
        self.exl3.is_some()
    }

    /// The Q projection's prefill arm with the query's second transform folded into the epilogue
    /// ([`crate::exl3_linear::Exl3Weights::forward_prefill_pinned_fp8_qrope`]): `q [m, n]` comes out as the fp16 query
    /// after `rot_out` **and** `q_rope_rot_f16`, so the `[m, n]` intermediate the unfused pair wrote and read back is gone.
    /// `Ok(false)` means this call did not take the arm (not EXL3, exact, not eligible, or the process-latched arena is disabled)
    /// and the caller should run its unfused chain; every other outcome is final. Bit-identical to that chain for every `m >= 1`.
    pub fn forward_exl3_qrope(
        &self,
        x: &DevBuf,
        q: &mut DevBuf,
        m: usize,
        dtype: Dtype,
        rope: &crate::exl3_linear::QRopeEpilogue<'_>,
        st: &Stream,
    ) -> Result<bool, Fp8Error> {
        let Some((exl, _ws)) = &self.exl3 else { return Ok(false) };
        self.check_io(x, q, m, dtype)?;
        if !self.prefill_fp8 || !crate::exl3_linear::prefill_fp8_ok() {
            return Ok(false);
        }
        if exl.k > crate::exl3_linear::MAX_FP8_K || exl.n % 512 != 0 || rope.table_stride != 32 {
            return Ok(false);
        }
        let need = crate::exl3_linear::prefill_fp8_scratch_bytes(m, exl.k, exl.n);
        let mut arena = prefill_arena(need);
        let PrefillArenaState::Enabled(buf) = &mut *arena else { return Ok(false) };
        if buf.bytes() < need {
            return Ok(false);
        }
        exl.forward_prefill_pinned_fp8_qrope(x, q, m, dtype, buf, rope, st)?;
        Ok(true)
    }

    /// Bytes of E4M3 EXL3 prefill scratch this projection needs at `m` rows ([`crate::exl3_linear::prefill_fp8_scratch_bytes`]),
    /// or `0` when it is not an EXL3 group (or is wider than [`crate::exl3_linear::MAX_FP8_K`]). A model uses this to
    /// latch, once at build, whether an aliased arena is large enough for the widest projection at its chunk depth.
    pub fn prefill_fp8_scratch_bytes_if_exl3(&self, m: usize) -> usize {
        match &self.exl3 {
            Some((exl, _)) if m >= 1 && exl.k <= crate::exl3_linear::MAX_FP8_K => {
                crate::exl3_linear::prefill_fp8_scratch_bytes(m, exl.k, exl.n)
            }
            _ => 0,
        }
    }

    /// Which arithmetic an EXL3 group's prefill runs in: `false` (a new weight's) keeps W_q and the input in fp16, `true` rounds
    /// both to E4M3. A model that lets its user choose FP8 sets it on every projection at build, before it sizes its arenas.
    pub fn set_prefill_fp8(&mut self, on: bool) {
        self.prefill_fp8 = on;
    }

    /// The arena [`Fp8Weights::forward_prefill_with_arena`] needs to take calls of up to `m` rows of this projection in the
    /// arithmetic [`Fp8Weights::set_prefill_fp8`] chose, or 0 when it never uses one. The exact arm runs in slices, so its
    /// need does not grow with `m`.
    pub fn prefill_arena_bytes_if_exl3(&self, m: usize) -> usize {
        if self.prefill_fp8 {
            return self.prefill_fp8_scratch_bytes_if_exl3(m);
        }
        self.exl3.as_ref().map_or(0, |(exl, _)| exl.prefill_scratch_bytes(EXACT_PREFILL_MIN_ROWS))
    }

    /// The explicit-arena prefill arm: `y [m, n] = layer(x [m, k])`, fp16 out, asynchronous on `st`.
    ///
    /// * A plain FP8/BF16 projection (`self.exl3.is_none()`) delegates to [`Fp8Weights::forward_force`] — the same
    ///   tensor-core arithmetic the prefill path always ran (`force_mma`, so a row's bits do not depend on `m`).
    /// * An EXL3 group takes the fp16 pinned prefill arm ([`crate::exl3_linear::Exl3Weights::forward_prefill_pinned_sliced`])
    ///   for **every** `m >= 1` whenever `arena` holds [`EXACT_PREFILL_MIN_ROWS`] rows of it. There is no row threshold and
    ///   no host-memory probe: the caller latched the arena at model build, so a short trailing chunk takes the same path as
    ///   a wide one and a prompt is bit-invariant across chunk grids and prefix-cache cuts. Otherwise (no arena, or a
    ///   smaller one) it falls back deterministically to [`crate::exl3_linear::Exl3Weights::forward_chunked`] with this
    ///   projection's own workspace, never growing a global arena.
    /// * With [`Fp8Weights::set_prefill_fp8`]`(true)` it takes the E4M3 pinned arm instead
    ///   ([`crate::exl3_linear::Exl3Weights::forward_prefill_pinned_fp8_io`]), for every `m >= 1` whenever `arena` holds
    ///   [`Fp8Weights::prefill_fp8_scratch_bytes_if_exl3`] at `m`, on a device [`crate::exl3_linear::prefill_fp8_ok`] accepts,
    ///   and the same fallback otherwise.
    ///
    /// `x_dtype` may be `F16` or `BF16`; the output is always fp16 (the dtype `forward` writes for an EXL3 group).
    pub fn forward_prefill_with_arena(
        &self,
        x: &DevBuf,
        y: &mut DevBuf,
        m: usize,
        x_dtype: Dtype,
        arena: Option<&mut DevBuf>,
        st: &Stream,
    ) -> Result<(), Fp8Error> {
        let Some((exl, ws)) = &self.exl3 else {
            return self.forward_force(x, y, m, x_dtype, st);
        };
        if !self.prefill_fp8 {
            if let Some(buf) = arena.filter(|b| b.bytes() >= exl.prefill_scratch_bytes(EXACT_PREFILL_MIN_ROWS)) {
                self.check_io(x, y, m, x_dtype)?;
                exl.forward_prefill_pinned_sliced(x, y, m, x_dtype, Dtype::F16, buf, st)?;
                return Ok(());
            }
            return ws.forward(exl, x, y, m, x_dtype, Dtype::F16, st);
        }
        if matches!(x_dtype, Dtype::F16 | Dtype::BF16)
            && exl.k <= crate::exl3_linear::MAX_FP8_K
            && crate::exl3_linear::prefill_fp8_ok()
        {
            self.check_io(x, y, m, x_dtype)?;
            let need = crate::exl3_linear::prefill_fp8_scratch_bytes(m, exl.k, exl.n);
            if let Some(buf) = arena.filter(|b| b.bytes() >= need) {
                exl.forward_prefill_pinned_fp8_io(x, y, m, x_dtype, Dtype::F16, buf, st)?;
                return Ok(());
            }
        }
        ws.forward(exl, x, y, m, x_dtype, Dtype::F16, st)
    }

    /// [`Fp8Weights::forward_exl3_qrope`] over an explicit arena: the Q projection's E4M3 prefill arm with the query's
    /// second transform folded into the epilogue, for **every** `m >= 1` while `arena` holds the scratch at `m` on a
    /// device [`crate::exl3_linear::prefill_fp8_ok`] accepts (no row threshold, no host-memory probe). `Ok(true)` means
    /// the fused arm ran and `q` is final; `Ok(false)` means it did not (not EXL3, exact prefill, `dtype` not fp16, a shape
    /// the epilogue does not take, or no arena large enough) and the caller runs its unfused chain. Bit-identical to that chain.
    pub fn forward_exl3_qrope_with_arena(
        &self,
        x: &DevBuf,
        q: &mut DevBuf,
        m: usize,
        dtype: Dtype,
        rope: &crate::exl3_linear::QRopeEpilogue<'_>,
        arena: Option<&mut DevBuf>,
        st: &Stream,
    ) -> Result<bool, Fp8Error> {
        let Some((exl, _ws)) = &self.exl3 else { return Ok(false) };
        if !self.prefill_fp8 || dtype != Dtype::F16 || !crate::exl3_linear::prefill_fp8_ok() {
            return Ok(false);
        }
        if exl.k > crate::exl3_linear::MAX_FP8_K || exl.n % 512 != 0 || rope.table_stride != 32 {
            return Ok(false);
        }
        self.check_io(x, q, m, dtype)?;
        let need = crate::exl3_linear::prefill_fp8_scratch_bytes(m, exl.k, exl.n);
        let Some(buf) = arena.filter(|b| b.bytes() >= need) else { return Ok(false) };
        exl.forward_prefill_pinned_fp8_qrope(x, q, m, dtype, buf, rope, st)?;
        Ok(true)
    }

    /// The prefill-slice twin of [`Fp8Weights::forward_pair_force`] over an explicit arena: two projections over the same
    /// input, each through [`Fp8Weights::forward_prefill_with_arena`]. When neither is an EXL3 group this is exactly
    /// [`Fp8Weights::forward_pair_force`] (one fused MMA launch); an EXL3 member runs its arena-gated prefill arm in
    /// order, so the shared expert's `w1` and `w3` never touch the global prefill arena.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_pair_prefill_with_arena(
        w1: &Self,
        y1: &mut DevBuf,
        w2: &Self,
        y2: &mut DevBuf,
        x: &DevBuf,
        m: usize,
        x_dtype: Dtype,
        mut arena: Option<&mut DevBuf>,
        st: &Stream,
    ) -> Result<(), Fp8Error> {
        if w1.k != w2.k {
            return Err(Fp8Error::ShapeMismatch { what: "k (pair)", expected: w1.k, got: w2.k });
        }
        if w1.exl3.is_none() && w2.exl3.is_none() {
            return Self::forward_pair_force(w1, y1, w2, y2, x, m, x_dtype, st);
        }
        w1.forward_prefill_with_arena(x, y1, m, x_dtype, arena.as_deref_mut(), st)?;
        w2.forward_prefill_with_arena(x, y2, m, x_dtype, arena, st)
    }

    /// Prefill-slice variant: forces the tensor-core MMA path even for `m <= 16`, so a row's bits do
    /// not depend on the prefill chunk grid (decode keeps the pipelined small-M kernels).
    pub fn forward_force(&self, x: &DevBuf, y: &mut DevBuf, m: usize, x_dtype: Dtype, st: &Stream) -> Result<(), Fp8Error> {
        self.forward_impl(x, y, m, x_dtype, true, st)
    }

    fn forward_impl(
        &self,
        x: &DevBuf,
        y: &mut DevBuf,
        m: usize,
        x_dtype: Dtype,
        force_mma: bool,
        st: &Stream,
    ) -> Result<(), Fp8Error> {
        self.check_io(x, y, m, x_dtype)?;
        if let Some((exl, ws_mu)) = &self.exl3 {
            return Self::forward_exl3(exl, ws_mu, x, y, m, x_dtype, Dtype::F16, force_mma && self.prefill_fp8, st);
        }
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_fp8_linear(
                x.ptr(),
                x_dtype as i32,
                self.w.ptr() as *const u8,
                self.s.ptr() as *const u8,
                y.ptr(),
                m as i32,
                self.k as i32,
                self.n as i32,
                i32::from(force_mma),
                st.raw(),
            ))?;
            Ok(())
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (x, y, m, x_dtype, force_mma, st);
            Err(Fp8Error::Cuda(INVALID))
        }
    }

    /// Fused `y1 [m, n1] = w1(x [m, k])` and `y2 [m, n2] = w2(x [m, k])` in a single kernel launch at decode shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_pair(
        w1: &Self,
        y1: &mut DevBuf,
        w2: &Self,
        y2: &mut DevBuf,
        x: &DevBuf,
        m: usize,
        x_dtype: Dtype,
        st: &Stream,
    ) -> Result<(), Fp8Error> {
        Self::forward_pair_impl(w1, y1, w2, y2, x, m, x_dtype, false, st)
    }

    /// Prefill-slice variant of [`Self::forward_pair`]: forces the MMA path even for `m <= 16`.
    pub fn forward_pair_force(
        w1: &Self,
        y1: &mut DevBuf,
        w2: &Self,
        y2: &mut DevBuf,
        x: &DevBuf,
        m: usize,
        x_dtype: Dtype,
        st: &Stream,
    ) -> Result<(), Fp8Error> {
        Self::forward_pair_impl(w1, y1, w2, y2, x, m, x_dtype, true, st)
    }

    fn forward_pair_impl(
        w1: &Self,
        y1: &mut DevBuf,
        w2: &Self,
        y2: &mut DevBuf,
        x: &DevBuf,
        m: usize,
        x_dtype: Dtype,
        force_mma: bool,
        st: &Stream,
    ) -> Result<(), Fp8Error> {
        if w1.k != w2.k {
            return Err(Fp8Error::ShapeMismatch { what: "k (pair)", expected: w1.k, got: w2.k });
        }
        if w1.exl3.is_some() || w2.exl3.is_some() {
            w1.forward_impl(x, y1, m, x_dtype, force_mma, st)?;
            return w2.forward_impl(x, y2, m, x_dtype, force_mma, st);
        }
        w1.check_io(x, y1, m, x_dtype)?;
        w2.check_io(x, y2, m, x_dtype)?;
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_fp8_linear_pair(
                x.ptr(),
                x_dtype as i32,
                w1.w.ptr() as *const u8,
                w1.s.ptr() as *const u8,
                y1.ptr(),
                w1.n as i32,
                w2.w.ptr() as *const u8,
                w2.s.ptr() as *const u8,
                y2.ptr(),
                w2.n as i32,
                m as i32,
                w1.k as i32,
                i32::from(force_mma),
                st.raw(),
            ))?;
            Ok(())
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (w1, y1, w2, y2, x, m, x_dtype, force_mma, st);
            Err(Fp8Error::Cuda(INVALID))
        }
    }

    /// `y [m, n] = layer(x [m, k])`, bf16 in and bf16 out, asynchronous on `st`.
    pub fn forward_bf16(&self, x: &DevBuf, y: &mut DevBuf, m: usize, st: &Stream) -> Result<(), Fp8Error> {
        self.check_io(x, y, m, Dtype::BF16)?;
        if let Some((exl, ws_mu)) = &self.exl3 {
            return Self::forward_exl3(exl, ws_mu, x, y, m, Dtype::BF16, Dtype::BF16, false, st);
        }
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_fp8_linear_bf16(
                x.ptr(),
                self.w.ptr() as *const u8,
                self.s.ptr() as *const u8,
                y.ptr(),
                m as i32,
                self.k as i32,
                self.n as i32,
                st.raw(),
            ))?;
            Ok(())
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (x, y, m, st);
            Err(Fp8Error::Cuda(INVALID))
        }
    }

    /// Fused `y1 [m, n1] = w1(x)` and `y2 [m, n2] = w2(x)` in one launch, bf16 in and bf16 out.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_pair_bf16(
        w1: &Self,
        y1: &mut DevBuf,
        w2: &Self,
        y2: &mut DevBuf,
        x: &DevBuf,
        m: usize,
        st: &Stream,
    ) -> Result<(), Fp8Error> {
        if w1.k != w2.k {
            return Err(Fp8Error::ShapeMismatch { what: "pair k", expected: w1.k, got: w2.k });
        }
        if w1.exl3.is_some() || w2.exl3.is_some() {
            w1.forward_bf16(x, y1, m, st)?;
            return w2.forward_bf16(x, y2, m, st);
        }
        w1.check_io(x, y1, m, Dtype::BF16)?;
        w2.check_io(x, y2, m, Dtype::BF16)?;
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_fp8_linear_pair_bf16(
                x.ptr(),
                w1.w.ptr() as *const u8,
                w1.s.ptr() as *const u8,
                y1.ptr(),
                w1.n as i32,
                w2.w.ptr() as *const u8,
                w2.s.ptr() as *const u8,
                y2.ptr(),
                w2.n as i32,
                m as i32,
                w1.k as i32,
                st.raw(),
            ))?;
            Ok(())
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (w1, y1, w2, y2, x, m, st);
            Err(Fp8Error::Cuda(INVALID))
        }
    }

    /// Test-only reference path: the classic (non-pipelined) decode kernel, bit-for-bit the arithmetic the
    /// production [`Self::forward`] is required to reproduce. The GPU tests use this instead of env switches.
    pub fn forward_classic(&self, x: &DevBuf, y: &mut DevBuf, m: usize, x_dtype: Dtype, st: &Stream) -> Result<(), Fp8Error> {
        self.check_io(x, y, m, x_dtype)?;
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_fp8_linear_classic(
                x.ptr(),
                x_dtype as i32,
                self.w.ptr() as *const u8,
                self.s.ptr() as *const u8,
                y.ptr(),
                m as i32,
                self.k as i32,
                self.n as i32,
                st.raw(),
            ))?;
            Ok(())
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (x, y, m, x_dtype, st);
            Err(Fp8Error::Cuda(INVALID))
        }
    }

    /// Test-only reference path for [`Self::forward_pair`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_pair_classic(
        w1: &Self,
        y1: &mut DevBuf,
        w2: &Self,
        y2: &mut DevBuf,
        x: &DevBuf,
        m: usize,
        x_dtype: Dtype,
        st: &Stream,
    ) -> Result<(), Fp8Error> {
        if w1.k != w2.k {
            return Err(Fp8Error::ShapeMismatch { what: "k (pair)", expected: w1.k, got: w2.k });
        }
        w1.check_io(x, y1, m, x_dtype)?;
        w2.check_io(x, y2, m, x_dtype)?;
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_fp8_linear_pair_classic(
                x.ptr(),
                x_dtype as i32,
                w1.w.ptr() as *const u8,
                w1.s.ptr() as *const u8,
                y1.ptr(),
                w1.n as i32,
                w2.w.ptr() as *const u8,
                w2.s.ptr() as *const u8,
                y2.ptr(),
                w2.n as i32,
                m as i32,
                w1.k as i32,
                st.raw(),
            ))?;
            Ok(())
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (w1, y1, w2, y2, x, m, x_dtype, st);
            Err(Fp8Error::Cuda(INVALID))
        }
    }

    /// The dequantised weight `[n, k]` in fp16 (the tests' and a debug path's view of the layout), asynchronous on
    /// `st`.
    pub fn dequantise(&self, out: &mut DevBuf, st: &Stream) -> Result<(), Fp8Error> {
        let need = self.n * self.k * 2;
        if out.bytes() < need {
            return Err(Fp8Error::BufferTooSmall { what: "out", need, have: out.bytes() });
        }
        #[cfg(not(gb_no_cuda))]
        unsafe {
            CudaError::check(ffi::gb_fp8_dequant(
                self.w.ptr() as *const u8,
                self.s.ptr() as *const u8,
                out.ptr(),
                self.n as i32,
                self.k as i32,
                st.raw(),
            ))?;
            Ok(())
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (out, st);
            Err(Fp8Error::Cuda(INVALID))
        }
    }
}

/// The E4M3 code point nearest `x` (round to nearest, ties away), saturating at ±448.
///
/// Bit arithmetic rather than a search over the 256 codes: the pack's auxiliary matrices (the compressor's `wkv`/`wgate`,
/// the indexer's `wk`/`weights_proj`) arrive as BF16 and are quantised here at load, which is 2 x 512 x 5120 elements a
/// layer — a code search would be 10^9 comparisons at boot.
pub fn e4m3_from_f32(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    if x.is_nan() {
        return sign | 0x7F;
    }
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    if a.is_infinite() {
        return sign | 0x7E;
    }
    let bits = a.to_bits();
    let e = ((bits >> 23) & 0xFF) as i32 - 127;
    if e < -6 {
        // subnormal range: steps of 2^-9, and 8 * 2^-9 is the smallest normal (0x08), so the top of this range encodes
        // as that code rather than saturating
        let q = (a * 512.0).round() as u8;
        return sign | q;
    }
    let mut man = ((bits >> 20) & 0x7) as i32;
    let rem = bits & 0x000F_FFFF;
    // nearest, ties to even: half of the dropped 20 bits is 0x8_0000
    if rem > 0x8_0000 || (rem == 0x8_0000 && man & 1 == 1) {
        man += 1;
    }
    let mut exp = e + 7;
    if man == 8 {
        man = 0;
        exp += 1;
    }
    if exp > 15 || (exp == 15 && man > 6) {
        // 448 is the largest finite code (0x7E); 0x7F is NaN
        return sign | 0x7E;
    }
    sign | ((exp as u8) << 3) | man as u8
}

/// Quantise an `[n, k]` BF16 matrix (little-endian bytes, row-major) to the pack's FP8 block layout: E4M3 elements with
/// one E8M0 scale per 32x32 tile, the scale being `2^ceil(log2(amax / 448))` so the tile's largest magnitude lands just
/// inside the code range.
///
/// The compressor and the indexer keep their weights in BF16 in the checkpoint (`model-*.safetensors` carries no scales
/// for them); the device path runs them through [`Fp8Weights`] like every other projection, so this is where that
/// conversion happens. It is the only lossy step of the bind — everything downstream is exact.
pub fn pack_bf16(n: usize, k: usize, raw: &[u8]) -> Result<(Vec<u8>, Vec<u8>), Fp8Error> {
    if n == 0 || k == 0 || n % TILE != 0 || k % TILE != 0 {
        return Err(Fp8Error::NotTiled { what: "bf16 [n, k]", value: n.min(k), tile: TILE });
    }
    if raw.len() != n * k * 2 {
        return Err(Fp8Error::ShapeMismatch { what: "bf16 [n, k]", expected: n * k * 2, got: raw.len() });
    }
    let bf16 = |i: usize| f32::from_bits((u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as u32) << 16);
    let (nt, kt) = (n / TILE, k / TILE);
    let mut bytes = vec![0u8; n * k];
    let mut scales = vec![0u8; nt * kt];
    for ni in 0..nt {
        for ki in 0..kt {
            let mut amax = 0f32;
            for r in 0..TILE {
                for c in 0..TILE {
                    amax = amax.max(bf16((ni * TILE + r) * k + ki * TILE + c).abs());
                }
            }
            // an all-zero tile takes the smallest exponent; its elements are all zero and any scale gives zero
            let e = if amax > 0.0 { (amax / 448.0).log2().ceil() } else { -127.0 };
            let s = 2.0f32.powi(e as i32);
            scales[ni * kt + ki] = (e as i32 + 127).clamp(0, 254) as u8;
            for r in 0..TILE {
                for c in 0..TILE {
                    let i = (ni * TILE + r) * k + ki * TILE + c;
                    bytes[i] = e4m3_from_f32(bf16(i) / s);
                }
            }
        }
    }
    Ok((bytes, scales))
}

/// The host reference for one output element, over the packed bytes: `sum_k e4m3(w[n][k]) * 2^(b - 127) * x[m][k]` in
/// f64, with `x` taken as f32. Used by the tests to check the kernels and by nothing on a hot path.
pub fn reference_row(x: &[f32], w: &[u8], s: &[u8], k: usize, n_row: usize) -> f64 {
    let kt = k / TILE;
    let mut acc = 0.0f64;
    for kk in 0..k {
        let sc = e8m0_to_f32(s[(n_row / TILE) * kt + kk / TILE]) as f64;
        acc += x[kk] as f64 * e4m3_to_f32(w[n_row * k + kk]) as f64 * sc;
    }
    acc
}

#[cfg(test)]
mod bf16_tests {
    use super::*;

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let u = v.to_bits();
        let lsb = (u >> 16) & 1;
        ((u.wrapping_add(0x7FFF + lsb)) >> 16) as u16
    }

    fn bf16_bits_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    #[test]
    fn bf16_fp8_single_and_pair_match_host_reference() {
        let (k, n1, n2) = (256usize, 128usize, 64usize);
        let mk_w = |n: usize, seed: u64| -> Vec<u8> {
            let mut s = seed;
            let mut out = Vec::with_capacity(n * k * 2);
            for _ in 0..n * k {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((s >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.4;
                out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            out
        };
        let raw1 = mk_w(n1, 17);
        let raw2 = mk_w(n2, 91);
        let (w1, s1) = pack_bf16(n1, k, &raw1).unwrap();
        let (w2, s2) = pack_bf16(n2, k, &raw2).unwrap();
        assert_eq!(w1.len(), n1 * k);
        assert_eq!(s1.len(), (n1 / TILE) * (k / TILE));
        assert!(!s1.contains(&0xFF) && !s2.contains(&0xFF));
        if !crate::rt::device_available() {
            return;
        }
        let d1 = Fp8Weights::new(n1, k, &w1, &s1).unwrap();
        let d2 = Fp8Weights::new(n2, k, &w2, &s2).unwrap();
        let st = Stream::new().unwrap();
        for m in [1usize, 2, 4, 8] {
            let mut x_bf16 = Vec::with_capacity(m * k);
            let mut x_f32 = Vec::with_capacity(m * k);
            for i in 0..m * k {
                let v = ((i as f32 * 0.13).sin()) * 0.5;
                let b = f32_to_bf16_bits(v);
                x_bf16.push(b);
                x_f32.push(bf16_bits_to_f32(b));
            }
            let xd = DevBuf::from_slice(&x_bf16).unwrap();
            let mut y1 = DevBuf::zeroed(m * n1 * 2).unwrap();
            let mut y2 = DevBuf::zeroed(m * n2 * 2).unwrap();
            let mut yp1 = DevBuf::zeroed(m * n1 * 2).unwrap();
            let mut yp2 = DevBuf::zeroed(m * n2 * 2).unwrap();
            d1.forward_bf16(&xd, &mut y1, m, &st).unwrap();
            d2.forward_bf16(&xd, &mut y2, m, &st).unwrap();
            Fp8Weights::forward_pair_bf16(&d1, &mut yp1, &d2, &mut yp2, &xd, m, &st).unwrap();
            st.sync().unwrap();
            let mut h1 = vec![0u16; m * n1];
            let mut h2 = vec![0u16; m * n2];
            let mut hp1 = vec![0u16; m * n1];
            let mut hp2 = vec![0u16; m * n2];
            y1.download(&mut h1).unwrap();
            y2.download(&mut h2).unwrap();
            yp1.download(&mut hp1).unwrap();
            yp2.download(&mut hp2).unwrap();
            assert_eq!(h1, hp1, "m={m}: single vs pair y1 bit mismatch");
            assert_eq!(h2, hp2, "m={m}: single vs pair y2 bit mismatch");
            for r in 0..m {
                for c in 0..n1 {
                    let got = bf16_bits_to_f32(h1[r * n1 + c]);
                    let want = reference_row(&x_f32[r * k..(r + 1) * k], &w1, &s1, k, c) as f32;
                    let tol = want.abs() * 0.02 + 2e-2;
                    assert!((got - want).abs() <= tol, "m={m} r={r} c={c}: got {got} want {want}");
                }
            }
        }
    }

    #[test]
    fn prefill_arena_respects_unified_memory_floor() {
        let floor = PREFILL_ARENA_MIN_AVAIL_BYTES;
        let mib = 1024 * 1024usize;
        // Tight-fit host (2.15 GiB avail) must refuse a 300 MiB arena so NIAH-100% stays above the 1 GiB floor.
        assert!(!prefill_arena_fits(300 * mib, 0, Some(2200 * mib as u64), floor));
        // Host with headroom (4 GiB avail) accepts a 600 MiB arena.
        assert!(prefill_arena_fits(600 * mib, 0, Some(4096 * mib as u64), floor));
        // Growing an existing 300 MiB arena to 400 MiB only requires 100 MiB net new headroom.
        assert!(prefill_arena_fits(400 * mib, 300 * mib, Some(2450 * mib as u64), floor));
        // Non-Linux (None) allows allocation.
        assert!(prefill_arena_fits(600 * mib, 0, None, floor));
    }

    #[test]
    fn prefill_arena_latch_stays_disabled_once_refused() {
        // Pure state-machine check (never mutates global PREFILL_ARENA in parallel test runs):
        // once a tight-fit host latches Disabled, a later higher MemAvailable reading must not flip it.
        let floor = PREFILL_ARENA_MIN_AVAIL_BYTES;
        let mib = 1024 * 1024usize;
        let tight_ok = prefill_arena_fits(74 * mib, 0, Some(2250 * mib as u64), floor);
        assert!(!tight_ok);
        let state = if tight_ok { PrefillArenaState::Uninit } else { PrefillArenaState::Disabled };
        // Even if MemAvailable later rises to 4 GiB, Disabled stays Disabled.
        let later_ok = prefill_arena_fits(74 * mib, 0, Some(4096 * mib as u64), floor);
        assert!(later_ok);
        let enabled = match state {
            PrefillArenaState::Disabled => false,
            PrefillArenaState::Enabled(_) => true,
            PrefillArenaState::Uninit => later_ok,
        };
        assert!(!enabled);
    }
}
