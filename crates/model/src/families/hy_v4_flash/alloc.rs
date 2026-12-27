//! Per-sequence KV/index planes and bounded per-forward scratch.
use super::config::HyV4FlashConfig;
use gb_cuda::moe::{MoeDims, MoeScratch, SigmoidTable};
use gb_cuda::moe_prefill::PrefillScratch;
use gb_cuda::rt::{DevBuf, HostStage};

/// Rows of the widest serving step (the engine's round budget) and the narrowest prefill chunk. A step never runs more rows than this.
pub const MAX_ROWS: usize = 512;
/// The prefill chunk: the top of the auto ladder ([`PREFILL_CHUNK_LADDER`]).
pub const PREFILL_CHUNK_DEFAULT: usize = 8192;
/// The widest prefill chunk: refused where its build bytes do not fit above the floor.
pub const PREFILL_CHUNK_MAX: usize = 8192;
/// The auto ladder: the first chunk whose build bytes fit above the floor is used (8192, 4096, 2048, 1024, 512).
pub const PREFILL_CHUNK_LADDER: [usize; 5] = [8192, 4096, 2048, 1024, 512];
pub const DECODE_MOE_ROWS: usize = 16;

/// Max rows routed through `moe_decode` (16-row MMA tiles) before switching to prefill `fn_moe_prefill` (BM = 128).
/// On discrete sm_10x (B300), lifting this to 64 keeps concurrent decode/verify steps (17..64 rows) off the padded BM=128 path (~1.8x faster).
pub fn moe_decode_max_rows() -> usize {
    if !gb_cuda::rt::device_is_integrated() && matches!(gb_cuda::rt::compute_capability(), Some((10, 0 | 3))) {
        64
    } else {
        DECODE_MOE_ROWS
    }
}
pub const SELECTION_STRIDE: usize = 2_176;
/// Rows of one inner prefill MLA sub-chunk (`mla_uk` -> attention -> `mla_uvt_gate`): the scratch `mla_ql`/`mla_ov` hold.
/// `mla_ql` holds this many fp16 rows when `hy4_mla_q16` is active (rows >= 16, heads % 32 == 0, sm_80+) and half as
/// many fp32 rows otherwise (see `attention` in `model.rs`), so non-q16 callers cap their inner chunk at `MLA_INNER_ROWS / 2`.
pub(crate) const MLA_INNER_ROWS: usize = 2048;
/// Rows served by the 0-ULP shared-`uk`/`uvt`/KV decode chain (`gb_hy4_mla_decode_*`): the decode verify width.
pub const MLA_DECODE_MAX_ROWS: usize = 8;

/// Vocab slices of the two-stage top-k (`gb_hy4_topk_fast`, stage 1 grid x dimension).
pub const TOPK_SLICES: usize = 64;
/// Largest vocab slice one block keeps in shared memory: the fast top-k serves vocab <= `TOPK_SLICES * TOPK_SLICE_MAX`.
pub const TOPK_SLICE_MAX: usize = 2_048;
/// Largest `count` the top-k paths serve (the `candidates` bound of `forward_ext`).
pub const TOPK_MAX_K: usize = 64;
/// Bytes of one top-k part buffer (values, or ids): rows x slices x candidates x 4.
pub const TOPK_PART_BYTES: usize = DECODE_MOE_ROWS * TOPK_SLICES * TOPK_MAX_K * 4;
/// Stream slices of the two-stage iHC reduction (`gb_hy4_ihc_fast`, stage 1 grid x dimension).
pub const IHC_SLICES: usize = 32;
/// Floats per (row, slice) of the iHC partials: ms, eight projection dots, padding.
pub const IHC_PART_STRIDE: usize = 16;
/// Largest decode batch the two-stage iHC mix serves on GB10; the legacy kernel serves the rest.
pub const IHC_FAST_MAX_ROWS: usize = 8;
/// Runtime iHC fast-path row ceiling: lifted to 64 on discrete sm_10x (B300) for concurrent decode/verify.
pub fn ihc_fast_max_rows() -> usize {
    if !gb_cuda::rt::device_is_integrated() && matches!(gb_cuda::rt::compute_capability(), Some((10, 0 | 3))) {
        64
    } else {
        IHC_FAST_MAX_ROWS
    }
}
/// Bytes of the iHC partial sums: rows x slices x stride x 4.
pub const IHC_PART_BYTES: usize = DECODE_MOE_ROWS * IHC_SLICES * IHC_PART_STRIDE * 4;
/// Splits of the decode sparse flash (`gb_hy4_mla_sparse_flash` with nsplit = MLA_SPLITS) and the rows it serves.
pub const MLA_SPLITS: usize = 8;
/// Runtime split capacity for `Scratch::mla_split`: 16 on discrete sm_10x (B300, 160 SMs) so SWA/sparse decode
/// keep the SM array saturated even under TP4 (16 heads/rank), while keeping GB10 at the pinned 8 splits.
pub fn mla_splits_for_device() -> usize {
    if !gb_cuda::rt::device_is_integrated() && matches!(gb_cuda::rt::compute_capability(), Some((10, 0 | 3))) {
        16
    } else {
        MLA_SPLITS
    }
}
pub const MLA_SPLIT_MAX_ROWS: usize = 8;

/// Bytes of the DFly2.1 device early-stop gate (`Scratch::dfly_gate`): u32 active, f32 cum_prod, padded to 16 B.
pub const DFLY_GATE_BYTES: usize = 16;

/// Rows the indexer scores in one `index_select` launch. A forward's rows go through the indexer in pieces of at most this many
/// (see [`index_batches`]), so `scores` and the `idx_q` projection stay this size however wide the prefill chunk is.
pub const INDEX_BATCH_ROWS: usize = 512;
/// Bytes of one row of the indexer's f32 query projection: 16 heads x 128 floats.
const IDX_Q_ROW_BYTES: usize = 16 * 128 * 4;

/// The EXL3 workspace of a 512-row forward, as wave 5 sized it: the decode workspace and the pinned prefill GEMM scratch of the
/// linears that fit it. A wider chunk sizes the workspace up to the pinned GEMM of every dense linear (see [`forward_workspace_bytes`]).
pub const LINEAR_WORKSPACE_BASE: usize = 64 << 20;

/// Fixed device scratch of the decode fast paths: two top-k part buffers and the iHC partials.
pub const fn fast_decode_scratch_bytes() -> usize {
    2 * TOPK_PART_BYTES + IHC_PART_BYTES
}

/// Whether `gb_hy4_topk_fast` serves this call: 1..=DECODE_MOE_ROWS rows, `count` in 1..=64, and a vocab in 16_384..=131_072 (D1: below 64 x 256, lane 0 can run out and a -inf tie pads differently from legacy).
pub fn topk_fast_fits(rows: usize, vocab: usize, count: usize) -> bool {
    (1..=DECODE_MOE_ROWS).contains(&rows)
        && (1..=TOPK_MAX_K).contains(&count)
        && (16_384..=TOPK_SLICES * TOPK_SLICE_MAX).contains(&vocab)
}

/// Parses a chunk request to the tier it names: `None` when it is unset, empty or not a number (the auto ladder, see
/// [`prefill_chunk_candidates`]). This is a pure policy helper for tests and callers supplying a value; production has
/// no registered environment switch and always uses the auto ladder. Otherwise 512 for at most 512, 1024 for at most
/// 1024, 2048 for at most 2048, 4096 for at most 4096, and [`PREFILL_CHUNK_MAX`] above that (a value past the cap is
/// the cap). A negative value is 512. A run of digits too large for any integer is past the cap too.
pub fn requested_prefill_chunk(v: Option<&str>) -> Option<usize> {
    let s = v.map(str::trim).filter(|s| !s.is_empty())?;
    let digits = s.strip_prefix(['-', '+']).unwrap_or(s);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if s.starts_with('-') {
        return Some(512);
    }
    // A run of digits too long for a u64 is far past the cap.
    Some(match digits.parse::<u64>().unwrap_or(u64::MAX) {
        n if n <= 512 => 512,
        n if n <= 1024 => 1024,
        n if n <= 2048 => 2048,
        n if n <= 4096 => 4096,
        _ => PREFILL_CHUNK_MAX,
    })
}

/// The chunk a request names, or [`PREFILL_CHUNK_DEFAULT`] when it is auto (see [`requested_prefill_chunk`]).
pub fn parse_prefill_chunk(v: Option<&str>) -> usize {
    requested_prefill_chunk(v).unwrap_or(PREFILL_CHUNK_DEFAULT)
}

/// The requested prefill chunk of this process: always `None`, the auto ladder ([`prefill_chunk_candidates`]). There is
/// no registered environment switch: production admits the first ladder tier that fits.
pub fn requested_prefill_chunk_of_process() -> Option<usize> {
    None
}

/// The top prefill chunk: [`PREFILL_CHUNK_DEFAULT`]. The memory profile prices this chunk. The engine sizes every `State` and `Scratch`
/// for the chunk it admits, which is this one unless the auto ladder falls back.
pub fn prefill_chunk() -> usize {
    requested_prefill_chunk_of_process().unwrap_or(PREFILL_CHUNK_DEFAULT)
}

/// Whether `chunk` is one of the five prefill chunks: 512, 1024, 2048, 4096 or 8192.
pub fn valid_prefill_chunk(chunk: usize) -> bool {
    matches!(chunk, 512 | 1024 | 2048 | 4096 | 8192)
}

/// The chunks the engine tries, in order: an explicit tier alone (it never falls back), or the auto ladder [`PREFILL_CHUNK_LADDER`].
pub fn prefill_chunk_candidates(requested: Option<usize>) -> Vec<usize> {
    match requested {
        Some(chunk) => vec![chunk],
        None => PREFILL_CHUNK_LADDER.to_vec(),
    }
}

/// The first candidate that `fits` accepts. When none does, the error names every refusal; a single candidate is an explicit request, so
/// its refusal stands alone.
pub fn first_fitting(candidates: &[usize], mut fits: impl FnMut(usize) -> Result<(), String>) -> Result<usize, String> {
    let mut refusals = Vec::new();
    for &chunk in candidates {
        match fits(chunk) {
            Ok(()) => return Ok(chunk),
            Err(e) => refusals.push(format!("{chunk} rows: {e}")),
        }
    }
    match candidates {
        [only] => Err(format!("prefill chunk {only} does not fit: {}", refusals.join("; "))),
        _ => Err(format!("no prefill chunk fits ({})", refusals.join("; "))),
    }
}

/// The state's rings and the scratch must be sized for one prefill chunk: the ring stride comes from the state and the row bound from
/// the scratch, so a mismatch would alias silently. Returns the shared chunk.
pub fn same_prefill_chunk(state_chunk: usize, scratch_chunk: usize) -> Result<usize, String> {
    if state_chunk != scratch_chunk {
        return Err(format!(
            "HY4 state rings are sized for a {state_chunk}-row prefill chunk but the scratch for {scratch_chunk}"
        ));
    }
    Ok(state_chunk)
}

/// The pieces a forward's `rows` split into for a stage that takes at most `max` rows at once: `(first row, rows)` each. The pieces
/// are contiguous and sized as evenly as the count allows (the first ones one row longer), so a batch of `max` rows or fewer is one
/// piece, and a wide batch never leaves a piece shorter than half `max`.
pub fn index_batches(rows: usize, max: usize) -> Vec<(usize, usize)> {
    if rows == 0 || max == 0 {
        return Vec::new();
    }
    let pieces = rows.div_ceil(max);
    let (each, extra) = (rows / pieces, rows % pieces);
    let mut at = 0;
    (0..pieces)
        .map(|i| {
            let n = each + usize::from(i < extra);
            let piece = (at, n);
            at += n;
            piece
        })
        .collect()
}

/// Rows of the indexer's scratch for a chunk: the chunk, or [`INDEX_BATCH_ROWS`] when the chunk is wider.
pub const fn index_rows(chunk: usize) -> usize {
    if chunk < INDEX_BATCH_ROWS {
        chunk
    } else {
        INDEX_BATCH_ROWS
    }
}

/// Bytes of the head's logits: one [`DECODE_MOE_ROWS`] block of `vocab` f32. `Head::AllRows` runs its rows through the logits in
/// groups of that many, and `Head::LastRow` and a draft need one row.
pub const fn logits_bytes(vocab: usize) -> usize {
    DECODE_MOE_ROWS * vocab * 4
}

/// Slots in one SWA ring: the `window` positions a row attends to, plus `chunk` (the widest forward) so that no row of a batch
/// overwrites a position an earlier row of the same batch still reads (F1). The bare `window`-slot ring aliased for every multi-row batch.
pub const fn swa_ring_stride(sliding_window: usize, chunk: usize) -> usize {
    sliding_window + chunk
}

/// The dense EXL3 linears of a forward as (K, N) pairs: attention (sparse and SWA), the dense and shared MLPs, and the routed
/// experts' latent projections. Their pinned prefill GEMMs decide the workspace (see [`forward_workspace_bytes`]).
pub fn prefill_linear_shapes(cfg: &HyV4FlashConfig) -> Vec<(usize, usize)> {
    let h = cfg.hidden;
    let mut shapes = vec![
        (h, cfg.q_rank),
        (h, cfg.kv_rank + cfg.qk_rope),
        (h, cfg.dense_intermediate),
        (cfg.dense_intermediate, h),
        (h, cfg.moe.intermediate),
        (cfg.moe.intermediate, h),
        (h, cfg.moe.latent),
        (cfg.moe.latent, h),
    ];
    for heads in [cfg.heads, cfg.swa_heads] {
        let qwidth = heads * 256;
        shapes.extend([(cfg.q_rank, qwidth), (h, qwidth), (qwidth, h)]);
    }
    shapes
}

/// Bytes of the pinned prefill GEMM's scratch for `m` rows of a K x N layer: the rotated input, the reconstructed W and the fp32
/// output, each 256-aligned. The same layout as `gb_exl3_prefill_scratch_bytes` (csrc/exl3_linear.cu).
pub fn prefill_scratch_need(m: usize, k: usize, n: usize) -> usize {
    let align = |x: usize| (x + 255) & !255;
    align(m * k * 2) + align(k * n * 2) + align(m * n * 4)
}

/// Bytes of the rotated fp16 input the fused `glm_p2` dense prefill GEMM needs for `m` rows of a K-wide layer (the same
/// `m * k * 2` layout as `gb_cuda::glm_p2::workspace_bytes`). Hy4.1 routes every dense EXL3 prefill linear through `glm_p2`
/// (`device::Linear::forward`), so `ws` only holds this rotated input rather than the legacy pinned layout.
pub fn glm_p2_workspace_need(m: usize, k: usize) -> usize {
    m * k * 2
}

/// Bytes of `Scratch::ws` for a forward `chunk` rows wide. At 512 it is [`LINEAR_WORKSPACE_BASE`], so the wave-5 routing is unchanged.
/// A wider chunk is sized for `glm_p2`'s rotated input of the widest dense linear (`max_k * chunk * 2`), which the routed
/// path checks on every call (`device::glm_p2_route`); any shape outside `glm_p2` falls back to the chunked path inside that
/// same bound. The legacy pinned layout (`prefill_scratch_need`) is kept as a helper for the pinned route's own fit check.
pub fn forward_workspace_bytes(cfg: &HyV4FlashConfig, chunk: usize) -> usize {
    if chunk <= MAX_ROWS {
        return LINEAR_WORKSPACE_BASE;
    }
    let max_k = prefill_linear_shapes(cfg).iter().map(|&(k, _)| k).max().unwrap_or(0);
    glm_p2_workspace_need(chunk, max_k).max(LINEAR_WORKSPACE_BASE)
}

/// Device-aware workspace size: on discrete sm_10x (B300), sizes `ws` for the pinned cublasLt prefill path across
/// every dense linear shape (and F16-KV sparse flash staging) while keeping `forward_workspace_bytes` byte-identical for GB10.
pub fn forward_workspace_bytes_for_device(cfg: &HyV4FlashConfig, chunk: usize) -> usize {
    let base = forward_workspace_bytes(cfg, chunk);
    if !gb_cuda::rt::device_is_integrated() && matches!(gb_cuda::rt::compute_capability(), Some((10, 0 | 3))) {
        let pinned_need = prefill_linear_shapes(cfg).iter().map(|&(k, n)| prefill_scratch_need(chunk, k, n)).max().unwrap_or(0);
        pinned_need.max(base)
    } else {
        base
    }
}

/// Bytes of the one shared scratch pool that backs the mutually exclusive attention/MLP/Engram/f32 row buffers
/// (`q`, `gate`, `attn`, `a`, `b`, `c`, `f32a`, `f32b`, `eng_k`, `eng_v`). Every one of them is a `DevBuf::subview` of this
/// pool, so `Scratch` allocates it once and `memory::chunk_scratch_bytes` prices the same pool:
/// - three row slots of `max(16_384, swa_heads * 256)` bf16 elements: `q`/`a`/`f32a`/`eng_k` in slot 0, `gate`/`b` in slot 1
///   (`eng_k` spills into slot 1's first half; both are only live inside `engram_gpu`), `attn`/`c`/`f32b` in slot 2;
/// - `eng_k + eng_v` = `5 * r * h * 4` bytes total, `f32b` ends at `2 * slot + r * h * 4`.
/// The slot stride is the widest of those, so any config where the Engram rows are wider than the three attention/MLP slots
/// still fits.
pub fn shared_scratch_pool_bytes(cfg: &HyV4FlashConfig, chunk: usize) -> usize {
    let r = chunk;
    let h = cfg.hidden;
    let qwidth = cfg.swa_heads * 256;
    let slot = r * 16_384.max(qwidth) * 2;
    let eng = r * 5 * h * 4;
    let f32_tail = 2 * slot + r * h * 4;
    (3 * slot).max(eng).max(f32_tail)
}

pub enum LayerState {
    /// `prev_current` snapshots the verify slot's indexer `current` before a speculative verify; `verify_cur` keeps each verified
    /// row's projection, so a rejection can restore and replay the accepted rows (F2).
    Sparse {
        kv: DevBuf,
        pool: DevBuf,
        current: DevBuf,
        prev_current: DevBuf,
        verify_cur: DevBuf,
    },
    Swa {
        kv: DevBuf,
    },
}

pub struct State {
    pub layers: Vec<LayerState>,
    pub sparse_rope: (DevBuf, DevBuf),
    pub swa_rope: (DevBuf, DevBuf),
    pub capacity: usize,
    pub slots: usize,
    /// The widest forward the rings are sized for (see [`swa_ring_stride`]).
    pub chunk: usize,
}

fn rope(capacity: usize, theta: f64) -> Result<(DevBuf, DevBuf), String> {
    let mut cs = vec![0.0f32; capacity * 32];
    let mut sn = vec![0.0f32; capacity * 32];
    for p in 0..capacity {
        for i in 0..32 {
            let angle = p as f64 * theta.powf(-2.0 * i as f64 / 64.0);
            cs[p * 32 + i] = angle.cos() as f32;
            sn[p * 32 + i] = angle.sin() as f32;
        }
    }
    Ok((DevBuf::from_slice(&cs).map_err(|e| e.to_string())?, DevBuf::from_slice(&sn).map_err(|e| e.to_string())?))
}

impl State {
    pub fn alloc(cfg: &HyV4FlashConfig, slots: usize, capacity: usize, chunk: usize) -> Result<Self, String> {
        if slots == 0 || capacity == 0 {
            return Err("HY4 state needs at least one slot and token".into());
        }
        if !valid_prefill_chunk(chunk) {
            return Err(format!("HY4 prefill chunk must be 512, 1024, 2048, 4096 or 8192, not {chunk}"));
        }
        let groups = capacity.div_ceil(4);
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            if cfg.layer_types[l] == "deepseek_sparse_attention" {
                layers.push(LayerState::Sparse {
                    kv: DevBuf::zeroed(slots * capacity * 400).map_err(|e| e.to_string())?,
                    pool: DevBuf::zeroed(slots * groups * 128 * 2).map_err(|e| e.to_string())?,
                    current: DevBuf::zeroed(slots * 4 * 128 * 2).map_err(|e| e.to_string())?,
                    prev_current: DevBuf::zeroed(slots * 4 * 128 * 2).map_err(|e| e.to_string())?,
                    verify_cur: DevBuf::zeroed(DECODE_MOE_ROWS * 128 * 2).map_err(|e| e.to_string())?,
                });
            } else {
                layers.push(LayerState::Swa {
                    kv: DevBuf::zeroed(slots * swa_ring_stride(cfg.sliding_window, chunk) * 576 * 2)
                        .map_err(|e| e.to_string())?,
                });
            }
        }
        Ok(Self {
            layers,
            sparse_rope: rope(capacity, 10_000_000.0)?,
            swa_rope: rope(capacity, 10_000.0)?,
            capacity,
            slots,
            chunk,
        })
    }
}

pub struct Scratch {
    /// The widest forward this scratch holds: a prefill chunk, or a serving step (never more than [`MAX_ROWS`] rows).
    pub chunk: usize,
    pub ids: DevBuf,
    pub slots: DevBuf,
    pub positions: DevBuf,
    pub alive: DevBuf,
    pub embedded: DevBuf,
    pub streams: DevBuf,
    pub norm: DevBuf,
    pub q_a: DevBuf,
    /// `q`, `gate`, `attn`, `a`, `b`, `c`, `f32a`, `f32b`, `eng_k`, `eng_v` are disjoint subviews of [`Self::_shared_pool`]:
    /// `a`/`f32a`/`eng_k` alias slot 0 with `q`, `b` aliases slot 1 with `gate`, and `c`/`f32b` alias slot 2 with `attn`
    /// (`eng_k`/`eng_v` span slots 0 and the start of slot 1, live only inside `engram_gpu`).
    pub q: DevBuf,
    pub kv: DevBuf,
    pub gate: DevBuf,
    pub attn: DevBuf,
    pub a: DevBuf,
    pub b: DevBuf,
    pub c: DevBuf,
    pub latent: DevBuf,
    pub f32a: DevBuf,
    pub f32b: DevBuf,
    pub post: DevBuf,
    /// One [`DECODE_MOE_ROWS`] block of logits, reused by each head group (`Head::AllRows` runs its rows in groups of that many).
    pub logits: DevBuf,
    pub top_ids: DevBuf,
    pub top_vals: DevBuf,
    /// The normalised rows of one head group, copied out of `norm` for the logits GEMM.
    pub head_norm: DevBuf,
    /// Two-stage top-k partials (`gb_hy4_topk_fast`): per slice, the slice's `count` best values and ids.
    pub topk_part_vals: DevBuf,
    pub topk_part_ids: DevBuf,
    /// Two-stage iHC partials (`gb_hy4_ihc_fast`): per stream slice, ms and the eight projection dots.
    pub ihc_part: DevBuf,
    pub indices: DevBuf,
    pub meta: DevBuf,
    pub scores: DevBuf,
    pub idx_cur: DevBuf,
    pub idx_q: DevBuf,
    pub draft_ids: DevBuf,
    pub argmax_vals: DevBuf,
    pub argmax_ids: DevBuf,
    pub engram: DevBuf,
    /// Per-window flat `[4, rows * 16]` u32 row indices for GPU-resident Engram gather (`gb_hy4_engram_gather_norm`).
    pub engram_row_ids: DevBuf,
    pub ws: DevBuf,
    /// Auxiliary workspace & SwiGLU buffer for 2-stream CUDA Graph overlap on discrete sm_10x (0 B on GB10).
    pub ws_aux: DevBuf,
    pub c_aux: DevBuf,
    pub eng_k: DevBuf,
    pub eng_v: DevBuf,
    pub mla_ql: DevBuf,
    pub mla_ov: DevBuf,
    /// f32 partials of the decode sparse flash: rows x heads x MLA_SPLITS x (512 + m + l), merged into `mla_ov`.
    pub mla_split: DevBuf,
    /// Per-(row, head) softmax denominator (f32) of the 0-ULP rows<=8 decode attention (`gb_hy4_mla_decode_attn`),
    /// 8 * max(heads) * 4 bytes. A mutually exclusive view into `mla_split` (the split flash and this decode chain never
    /// run for the same layer call).
    pub mla_gnorm: DevBuf,
    pub dfly_h: DevBuf,
    pub dfly_carry: DevBuf,
    pub dfly_z: DevBuf,
    pub dfly_f: DevBuf,
    pub dfly_e: DevBuf,
    /// DFly confidence head over the trunk rows (`gb_hy4_dfly_conf`): f32, padded to eight.
    pub dfly_conf: DevBuf,
    /// DFly2.1 device-predicated early-stop gate (`gb_hy4_dfly_gate_*`): 16 bytes, `[0]` u32 active, `[1]` f32
    /// cumulative product (padded to 16 B). Persistent so the captured tail graph rewrites it in place.
    pub dfly_gate: DevBuf,
    /// DFly2.1 logit-correction scratch: the low-rank vector, its slot-scaled copy, the gate/up intermediate
    /// (`[intermediate]`), the logits delta (`[vocab]` f32) and the confidence head input (`[hidden + rank]` bf16).
    /// Zero-length when logit correction is off.
    pub lc_low: DevBuf,
    pub lc_low_scaled: DevBuf,
    pub lc_act: DevBuf,
    pub lc_logits: DevBuf,
    pub lc_conf_in: DevBuf,
    pub moe_prefill: PrefillScratch,
    pub moe_decode: MoeScratch,
    pub moe_decode_max_rows: usize,
    pub sigmoid: SigmoidTable,
    pub stage: HostStage,
    /// The single allocation backing the attention/MLP/Engram/f32 subviews (`q`, `gate`, `attn`, `a`, `b`, `c`, `f32a`,
    /// `f32b`, `eng_k`, `eng_v`). Each subview holds its own `Arc<Block>` clone, so dropping this handle is safe; it is kept
    /// last as the owner field.
    _shared_pool: DevBuf,
}

impl Scratch {
    /// The device scratch of a forward `chunk` rows wide over `capacity` tokens. Every buffer that scales with the chunk is sized for
    /// it; `scores` and `idx_q` are sized for [`index_rows`] rows, and the logits for [`DECODE_MOE_ROWS`]. `memory::chunk_scratch_bytes`
    /// prices the same sizes.
    pub fn alloc(cfg: &HyV4FlashConfig, capacity: usize, chunk: usize) -> Result<Self, String> {
        if !valid_prefill_chunk(chunk) {
            return Err(format!("HY4 prefill chunk must be 512, 1024, 2048, 4096 or 8192, not {chunk}"));
        }
        let r = chunk;
        let ir = index_rows(chunk);
        let h = cfg.hidden;
        let z = |bytes: usize| DevBuf::zeroed(bytes).map_err(|e| e.to_string());
        let dims = MoeDims {
            hidden: cfg.moe.latent,
            inter: cfg.moe.intermediate,
            experts: cfg.moe.experts,
            topk: cfg.moe.top_k,
            scale: 3.998,
            limit: 10.0,
        };
        let q = cfg.dfly.query_slots().max(6);
        let (lc_rank, lc_inter, lc_conf) = if cfg.dfly.enable_logit_correction {
            (cfg.dfly.logit_correction_rank, cfg.dfly.logit_correction_intermediate_size, h + cfg.dfly.logit_correction_rank)
        } else {
            (0, 0, 0)
        };
        let mla_split =
            DevBuf::zeroed_view(MLA_SPLIT_MAX_ROWS * cfg.swa_heads.max(cfg.heads) * mla_splits_for_device() * 514 * 4)
                .map_err(|e| e.to_string())?;
        let mla_gnorm = mla_split.subview(0, MLA_DECODE_MAX_ROWS * cfg.swa_heads.max(cfg.heads) * 4);
        // One shared pool for the mutually exclusive attention/MLP/Engram/f32 row buffers, priced by
        // `shared_scratch_pool_bytes` (the same formula `memory::chunk_scratch_bytes` uses).
        let slot = r * 16_384.max(cfg.swa_heads * 256) * 2;
        let shared_pool = DevBuf::zeroed_view(shared_scratch_pool_bytes(cfg, chunk)).map_err(|e| e.to_string())?;
        let q_view = shared_pool.subview(0, r * cfg.swa_heads * 256 * 2);
        let gate_view = shared_pool.subview(slot, r * cfg.swa_heads * 256 * 2);
        let attn_view = shared_pool.subview(2 * slot, r * cfg.swa_heads * 256 * 2);
        let a_view = shared_pool.subview(0, r * 16_384 * 2);
        let b_view = shared_pool.subview(slot, r * 16_384 * 2);
        let c_view = shared_pool.subview(2 * slot, r * 16_384 * 2);
        let f32a_view = shared_pool.subview(0, r * h * 4);
        let f32b_view = shared_pool.subview(2 * slot, r * h * 4);
        let eng_k_view = shared_pool.subview(0, r * 4 * h * 4);
        let eng_v_view = shared_pool.subview(r * 4 * h * 4, r * h * 4);
        Ok(Self {
            chunk,
            ids: z(r * 4)?,
            slots: z(r * 4)?,
            positions: z(r * 4)?,
            alive: z(r * 4)?,
            embedded: z(r * h * 2)?,
            streams: z(r * 4 * h * 4)?,
            norm: z(r * h * 2)?,
            q_a: z(r * cfg.q_rank * 2)?,
            q: q_view,
            kv: z(r * 576 * 2)?,
            gate: gate_view,
            attn: attn_view,
            a: a_view,
            b: b_view,
            c: c_view,
            latent: z(r * cfg.moe.latent * 2)?,
            f32a: f32a_view,
            f32b: f32b_view,
            post: z(r * 4 * 4)?,
            logits: z(logits_bytes(cfg.vocab))?,
            top_ids: z(r * 64 * 4)?,
            top_vals: z(r * 64 * 4)?,
            head_norm: z(DECODE_MOE_ROWS * h * 2)?,
            topk_part_vals: z(TOPK_PART_BYTES)?,
            topk_part_ids: z(TOPK_PART_BYTES)?,
            ihc_part: z(ihc_fast_max_rows().max(DECODE_MOE_ROWS) * IHC_SLICES * IHC_PART_STRIDE * 4)?,
            indices: z(r * SELECTION_STRIDE * 4)?,
            meta: z(r * 2 * 4)?,
            scores: z(ir * capacity.div_ceil(4) * 4)?,
            idx_cur: z((r + 4) * 128 * 2)?,
            idx_q: z(ir * IDX_Q_ROW_BYTES)?,
            draft_ids: z(8 * 4)?,
            argmax_vals: z(256 * 4)?,
            argmax_ids: z(256 * 4)?,
            engram: z(r * 16 * 96 * 2)?,
            engram_row_ids: z(4 * r * 16 * 4)?,
            ws: z(forward_workspace_bytes_for_device(cfg, chunk))?,
            ws_aux: z(if gb_cuda::b300_fp8::is_discrete_sm10x() { 32 << 20 } else { 0 })?,
            c_aux: z(if gb_cuda::b300_fp8::is_discrete_sm10x() { 64 * 16_384 * 2 } else { 0 })?,
            eng_k: eng_k_view,
            eng_v: eng_v_view,
            mla_ql: z(MLA_INNER_ROWS * cfg.swa_heads * 512 * 2)?,
            mla_ov: z(MLA_INNER_ROWS * cfg.swa_heads * 512 * 2)?,
            mla_split,
            mla_gnorm,
            dfly_h: z(q * h * 2)?,
            dfly_carry: z(q * h * 2)?,
            dfly_z: z(q * h * 2)?,
            dfly_f: z(q * h * 2)?,
            dfly_e: z(q * h * 2)?,
            dfly_conf: z(8 * 4)?,
            dfly_gate: z(DFLY_GATE_BYTES)?,
            lc_low: z(lc_rank * 2)?,
            lc_low_scaled: z(lc_rank * 2)?,
            lc_act: z(lc_inter * 2)?,
            lc_logits: z(cfg.vocab * 4)?,
            lc_conf_in: z(lc_conf * 2)?,
            moe_prefill: {
                let mut p = PrefillScratch::new(&dims, r).map_err(|e| e.to_string())?;
                p.use_parallel_plan(true);
                p
            },
            moe_decode: MoeScratch::new(&dims, moe_decode_max_rows()).map_err(|e| e.to_string())?,
            moe_decode_max_rows: moe_decode_max_rows(),
            sigmoid: SigmoidTable::new().map_err(|e| e.to_string())?,
            stage: HostStage::new(),
            _shared_pool: shared_pool,
        })
    }
}

pub struct DflySnapshots {
    pub indices: Vec<DevBuf>,
    pub meta: Vec<DevBuf>,
    pub hidden: Vec<DevBuf>,
    pub active_row: Vec<usize>,
}

impl DflySnapshots {
    pub fn alloc(slots: usize, hidden: usize) -> Result<Self, String> {
        let mut indices = Vec::new();
        let mut meta = Vec::new();
        let mut hidden_rows = Vec::new();
        for _ in 0..slots * 5 {
            indices.push(DevBuf::zeroed(DECODE_MOE_ROWS * SELECTION_STRIDE * 4).map_err(|e| e.to_string())?);
            meta.push(DevBuf::zeroed(DECODE_MOE_ROWS * 2 * 4).map_err(|e| e.to_string())?);
        }
        for _ in 0..slots {
            hidden_rows.push(DevBuf::zeroed(DECODE_MOE_ROWS * hidden * 2).map_err(|e| e.to_string())?);
        }
        Ok(Self { indices, meta, hidden: hidden_rows, active_row: vec![0; slots] })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The five prefill chunks.
    const CHUNKS: [usize; 5] = [512, 1024, 2048, 4096, 8192];

    fn config() -> HyV4FlashConfig {
        HyV4FlashConfig::from_json(&serde_json::from_str(include_str!("testdata/config.json")).unwrap()).unwrap()
    }

    /// Ring slot a position lands in, exactly as the kernels index it (`pos % stride`).
    fn slot(pos: usize, stride: usize) -> usize {
        pos % stride
    }

    #[test]
    fn prefill_chunk_parses_to_a_tier_and_clamps_past_the_cap() {
        assert_eq!(parse_prefill_chunk(None), 8192, "unset is the auto ladder's top");
        assert_eq!(parse_prefill_chunk(Some("")), 8192);
        assert_eq!(parse_prefill_chunk(Some("   ")), 8192);
        assert_eq!(parse_prefill_chunk(Some("lots")), 8192, "unparsable is the auto ladder");
        assert_eq!(parse_prefill_chunk(Some("1e3")), 8192, "not a plain integer is the auto ladder");
        assert_eq!(parse_prefill_chunk(Some("512")), 512);
        assert_eq!(parse_prefill_chunk(Some(" 512 ")), 512);
        assert_eq!(parse_prefill_chunk(Some("0")), 512, "at most 512 is 512");
        assert_eq!(parse_prefill_chunk(Some("-7")), 512, "at most 512 is 512");
        assert_eq!(
            parse_prefill_chunk(Some("-99999999999999999999999999999999999999999999")),
            512,
            "a huge negative is at most 512"
        );
        assert_eq!(parse_prefill_chunk(Some("+1024")), 1024, "a leading plus is a sign, not garbage");
        assert_eq!(parse_prefill_chunk(Some("+")), 8192, "a lone sign is not a number");
        assert_eq!(parse_prefill_chunk(Some("0512")), 512, "leading zeros are digits");
        assert_eq!(parse_prefill_chunk(Some("513")), 1024);
        assert_eq!(parse_prefill_chunk(Some("1024")), 1024);
        assert_eq!(parse_prefill_chunk(Some("1025")), 2048);
        assert_eq!(parse_prefill_chunk(Some("2048")), 2048);
        assert_eq!(parse_prefill_chunk(Some("2049")), 4096, "past 2048 is the 4096 tier");
        assert_eq!(parse_prefill_chunk(Some("4096")), 4096);
        assert_eq!(parse_prefill_chunk(Some("4097")), 8192, "past 4096 is the 8192 tier");
        assert_eq!(parse_prefill_chunk(Some("8192")), 8192);
        assert_eq!(parse_prefill_chunk(Some("8193")), 8192, "past the cap is the cap");
        assert_eq!(parse_prefill_chunk(Some("99999999999999999999999999999999999999999999")), 8192);
        for v in ["0", "-7", "513", "1024", "1025", "2049", "4097", "9999", "bogus"] {
            assert!(valid_prefill_chunk(parse_prefill_chunk(Some(v))), "{v}");
        }
    }

    #[test]
    fn an_unset_prefill_chunk_is_the_auto_ladder_and_a_named_tier_is_not() {
        assert_eq!(requested_prefill_chunk(None), None);
        assert_eq!(requested_prefill_chunk(Some("lots")), None, "unparsable is auto");
        assert_eq!(requested_prefill_chunk(Some("4096")), Some(4096));
        assert_eq!(requested_prefill_chunk(Some("8192")), Some(8192));
        assert_eq!(prefill_chunk_candidates(None), vec![8192, 4096, 2048, 1024, 512], "auto falls back down the ladder");
        assert_eq!(prefill_chunk_candidates(Some(8192)), vec![8192], "an explicit tier never falls back");
        assert_eq!(PREFILL_CHUNK_LADDER, [8192, 4096, 2048, 1024, 512]);
        assert_eq!(PREFILL_CHUNK_DEFAULT, PREFILL_CHUNK_LADDER[0], "the default is the top of the ladder");
    }

    #[test]
    fn first_fitting_takes_the_first_fit_and_names_every_refusal() {
        let mut tried = Vec::new();
        let got = first_fitting(&PREFILL_CHUNK_LADDER, |c| {
            tried.push(c);
            if c <= 1024 {
                Ok(())
            } else {
                Err(format!("{c} too big"))
            }
        });
        assert_eq!(got, Ok(1024));
        assert_eq!(tried, vec![8192, 4096, 2048, 1024], "stops at the first fit");
        let explicit = first_fitting(&[4096], |c| Err(format!("{c} too big")));
        assert_eq!(explicit, Err("prefill chunk 4096 does not fit: 4096 rows: 4096 too big".to_string()));
        let auto = first_fitting(&PREFILL_CHUNK_LADDER, |c| Err(format!("{c} no")));
        assert_eq!(
            auto,
            Err("no prefill chunk fits (8192 rows: 8192 no; 4096 rows: 4096 no; 2048 rows: 2048 no; 1024 rows: 1024 no; 512 rows: 512 no)"
                .to_string())
        );
    }

    #[test]
    fn a_state_and_a_scratch_must_share_one_prefill_chunk() {
        for c in CHUNKS {
            assert_eq!(same_prefill_chunk(c, c), Ok(c));
        }
        let err = same_prefill_chunk(2048, 1024).unwrap_err();
        assert!(err.contains("2048") && err.contains("1024"), "{err}");
    }

    #[test]
    fn index_batches_cover_every_row_once_in_pieces_of_at_most_max() {
        for max in [INDEX_BATCH_ROWS, DECODE_MOE_ROWS] {
            for rows in [1usize, 15, 16, 17, 255, 512, 513, 1000, 1023, 1024, 2047, 2048] {
                let pieces = index_batches(rows, max);
                assert_eq!(pieces.iter().map(|p| p.1).sum::<usize>(), rows, "rows {rows}");
                let mut at = 0;
                for &(first, n) in &pieces {
                    assert_eq!(first, at, "pieces are contiguous");
                    assert!(n >= 1 && n <= max, "piece of {n} rows exceeds {max}");
                    at += n;
                }
            }
        }
        assert_eq!(index_batches(512, INDEX_BATCH_ROWS), vec![(0, 512)], "a 512-row forward is one piece: wave 5 unchanged");
        assert_eq!(index_batches(1024, INDEX_BATCH_ROWS), vec![(0, 512), (512, 512)]);
        assert_eq!(index_batches(2048, INDEX_BATCH_ROWS).len(), 4);
        // The tensor-core indexer score needs 16 rows: no piece of a wide forward goes below half the batch size.
        for rows in (INDEX_BATCH_ROWS + 1)..=PREFILL_CHUNK_MAX {
            assert!(index_batches(rows, INDEX_BATCH_ROWS).iter().all(|p| p.1 >= INDEX_BATCH_ROWS / 2), "rows {rows}");
        }
        assert!(index_batches(0, 16).is_empty());
    }

    #[test]
    fn logits_hold_one_decode_block_whatever_the_chunk() {
        let c = config();
        assert_eq!(logits_bytes(c.vocab), 16 * 120_832 * 4);
        assert_eq!(logits_bytes(c.vocab), 7_733_248, "7.7 MB, not one row per chunk row");
        for chunk in CHUNKS {
            assert_eq!(index_rows(chunk), chunk.min(INDEX_BATCH_ROWS), "the indexer's rows stop growing at {INDEX_BATCH_ROWS}");
        }
    }

    #[test]
    fn swa_ring_stride_is_window_plus_the_chunk() {
        for chunk in CHUNKS {
            assert_eq!(swa_ring_stride(512, chunk), 512 + chunk);
            assert_eq!(swa_ring_stride(1024, chunk), 1024 + chunk);
        }
    }

    /// F1 proof, exact for every base: a row `r` of a batch (`batch <= chunk`) writes position `base + r`. An earlier row `r0 < r`
    /// reads positions `base + r0 - k` for `k` in `0..window`. The write lands on a slot the read uses only if `(r - r0) + k` is a
    /// multiple of the stride. The base cancels out, and `1 <= (r - r0) + k <= (chunk - 1) + (window - 1)` is below the stride
    /// `window + chunk`. So no distance and offset can alias, at any of the three chunks.
    #[test]
    fn swa_ring_stride_never_lets_a_batch_row_overwrite_a_position_an_earlier_row_reads() {
        for chunk in CHUNKS {
            for window in [512usize, 1024] {
                let stride = swa_ring_stride(window, chunk);
                let mut aliasing = 0usize;
                for d in 1..chunk {
                    for k in 0..window {
                        if (d + k) % stride == 0 {
                            aliasing += 1;
                        }
                    }
                }
                assert_eq!(aliasing, 0, "chunk {chunk} window {window}: some batch row aliases an earlier row's window");
            }
        }
    }

    /// Simulates one forward in the kernels' order: the ring holds the serial prefix, every row of the batch writes its slot
    /// (kv_write), then every row reads its window (mla). Returns the number of reads that find another position.
    fn wrong_reads(window: usize, stride: usize, base: usize, batch: usize) -> usize {
        let mut ring: Vec<Option<usize>> = vec![None; stride];
        for q in base.saturating_sub(stride)..base {
            ring[slot(q, stride)] = Some(q);
        }
        for r in 0..batch {
            let p = base + r;
            ring[slot(p, stride)] = Some(p);
        }
        let mut wrong = 0usize;
        for r0 in 0..batch {
            let p0 = base + r0;
            let lo = (p0 + 1).saturating_sub(window);
            for q in lo..=p0 {
                if ring[slot(q, stride)] != Some(q) {
                    wrong += 1;
                }
            }
        }
        wrong
    }

    #[test]
    fn every_batch_reads_back_its_own_window_on_the_fixed_ring() {
        for chunk in CHUNKS {
            for window in [512usize, 1024] {
                let stride = swa_ring_stride(window, chunk);
                for batch in [1usize, 2, 6, 16, 17, 128, 129, 511, chunk] {
                    if batch > chunk {
                        continue;
                    }
                    for base in [0usize, 1, window - 1, window, stride - 1, stride, stride + 3, 4 * stride + 511, 262_000] {
                        assert_eq!(
                            wrong_reads(window, stride, base, batch),
                            0,
                            "chunk {chunk} window {window} batch {batch} base {base}"
                        );
                    }
                }
            }
        }
    }

    /// Negative control: the bare `window`-slot ring that F1 replaces does alias for multi-row batches, at every chunk.
    #[test]
    fn the_bare_window_ring_fails_the_same_simulation() {
        assert!(wrong_reads(512, 512, 600, 6) > 0, "a 6-row verify at position 600 must alias on a 512-slot ring");
        assert!(wrong_reads(512, 512, 512, MAX_ROWS) > 0, "a 512-row chunk at position 512 must alias on a 512-slot ring");
        for chunk in CHUNKS {
            assert!(wrong_reads(512, 512, 512, chunk) > 0, "a {chunk}-row chunk on the bare ring must alias");
        }
    }

    #[test]
    fn the_forward_workspace_is_the_wave5_base_at_512_and_sizes_the_glm_p2_rotated_input_wider() {
        let c = config();
        assert_eq!(forward_workspace_bytes(&c, 512), 64 << 20, "512 keeps the wave-5 routing");
        // The legacy pinned layout is still priced by `prefill_scratch_need` (the pinned route's own fit check), but Hy4.1's
        // dense EXL3 prefill linears run `glm_p2`, whose workspace is only the rotated fp16 input `chunk * max_k * 2`.
        assert_eq!(prefill_scratch_need(1024, 3072, 16_384), 174_063_616);
        assert_eq!(prefill_scratch_need(2048, 3072, 16_384), 247_463_936);
        assert_eq!(prefill_scratch_need(4096, 3072, 16_384), 394_264_576);
        assert_eq!(prefill_scratch_need(8192, 3072, 16_384), 687_865_856);
        assert!(prefill_linear_shapes(&c).contains(&(3072, 16_384)));
        assert!(prefill_linear_shapes(&c).contains(&(16_384, 3072)));
        assert_eq!(glm_p2_workspace_need(8192, 3072), 8192 * 3072 * 2);
        assert_eq!(glm_p2_workspace_need(8192, 16_384), 268_435_456, "the widest rotated input at 8192 rows");
        // 1024 and 2048 stay at the 64 MiB base; 4096 and 8192 grow with the rotated input of k=16384 (o_proj on SWA layers).
        assert_eq!(forward_workspace_bytes(&c, 1024), 64 << 20);
        assert_eq!(forward_workspace_bytes(&c, 2048), 64 << 20);
        assert_eq!(forward_workspace_bytes(&c, 4096), 134_217_728);
        assert_eq!(forward_workspace_bytes(&c, 8192), 268_435_456);
        assert_eq!(shared_scratch_pool_bytes(&c, 8192), 805_306_368, "three 256 MiB slots at 8192");
    }
}
