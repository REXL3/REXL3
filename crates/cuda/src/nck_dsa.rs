//! NemoChonk DSA: the lightning indexer (FP8 key cache, FP8 queries, scores of every visible key, exact top-2048) for the 8
//! sparse-attention sublayers. Kernels: `csrc/nck_index.cu`, geometry and FP8 rules in `csrc/nck_dsa.cuh`.
//!
//! ```text
//! key    y = bf16(((k - mean) * (1 / sqrt(var + eps))) * ln_w + ln_b)    LayerNorm over 128 (fp32; sums: reference::warp_sum)
//!        k8 = FP8 rule over the token's 128 values, one f32 power-of-two scale ks; stored at the row's position
//! query  q8_h = FP8 rule over head h's 128 values (scale qs_h); w'_h = (w_h * qs_h) * fl32(128^-1/2 * 4^-1/2)
//! score  d_h = four steps over dims 32t..32t+31: step = exact sum of q8_h[i] * k8_j[i]; d = fl32_toward_zero(d + step), from 0
//!        p01 = fma(relu(d_0), w'_0, relu(d_1) * w'_1); p23 likewise; S_j = (p01 * ks_j) + (p23 * ks_j)  (the reference kernel's form)
//! select the 2048 largest S_j over j = 0..=pos; ties to the lowest j; written ascending; pos + 1 <= 2048 gives 0..=pos
//! FP8 rule  s = fl32(amax / 448) rounded up to a power of two by bits; s == 0 -> zeros; code = e4m3_rne(clamp(x * (1/s), +-448))
//! ```
//!
//! Every output of a row is a function of that row's own inputs and of the cache, so decode, a verify window and prefill share
//! one arithmetic; [`reference`] is the same arithmetic on the host and the device is tested against it bit for bit.
//!
//! Sizes: the plain functions are for NemoChonk Nano (16 query heads, 4 indexer heads, width 3072). The `_for` functions take the
//! [`Geom`] (Flash: 32 query heads, 8 indexer heads, width 5632), and the attention an explicit head count, 32 or 16: nothing is
//! shared between query heads, so a rank's 16 of 32 have the bits of the whole call. With 8 indexer heads the pairs' parts of
//! a score are added left to right: `((p01 * ks + p23 * ks) + p45 * ks) + p67 * ks`.
//!
//! Pages: one block table (`[slot][max_blocks]` i32) maps 256 positions to a page. Indexer page: `[256][128]` e4m3 keys then `[256]`
//! f32 scales ([`IK_PAGE_BYTES`] = 33,792, 132 bytes a token). The KV page of the attention uses the same table ([`KV_PAGE_BYTES`]).

use crate::nck_geom::{self, Geom};
use crate::rt::{CudaError, DevBuf, HostStage, Stream};

/// Tokens a cache page.
pub const PAGE: usize = 256;
/// Indexer heads (Nano) and head dim.
pub const IH: usize = 4;
pub const ID: usize = 128;
/// Keys a sparse row attends to.
pub const TOPK: usize = 2048;
/// Rows a call.
pub const MAX_ROWS: usize = 128;
/// Bytes of an indexer page: 256 keys of 128 e4m3 values, then 256 f32 scales.
pub const IK_PAGE_BYTES: usize = PAGE * (ID + 4);
/// Bytes of a KV row (FP8 K, FP8 V, four f32 scales) and of a KV page.
pub const KV_ROW: usize = 528;
pub const KV_PAGE_BYTES: usize = PAGE * KV_ROW;
/// The same of a cache kept in BF16: 256 K then 256 V values, no scales.
pub const KV_ROW_BF16: usize = 1024;
pub const KV_PAGE_BYTES_BF16: usize = PAGE * KV_ROW_BF16;

/// What a cache's K/V rows are kept in. One cache holds one kind for its whole life: the caller passes the same kind to every
/// write and read of it. A page buffer too small for the kind is refused; rows written as one kind and read as the other are not
/// detected. The indexer's keys are FP8 beside either kind. A BF16 row reads as an FP8 row whose four scales are 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvRows {
    Fp8,
    Bf16,
}

impl KvRows {
    pub const fn row_bytes(self) -> usize {
        match self {
            KvRows::Fp8 => KV_ROW,
            KvRows::Bf16 => KV_ROW_BF16,
        }
    }
    pub const fn page_bytes(self) -> usize {
        PAGE * self.row_bytes()
    }
    /// [`bytes_per_token`] of a class kept so: the row, and the FP8 indexer key when the class runs its own indexer.
    pub const fn bytes_per_token(self, own_indexer: bool) -> usize {
        self.row_bytes() + if own_indexer { ID + 4 } else { 0 }
    }
}
/// Score-key tile of the selection; a row's score stride is a multiple of it.
pub const SELECT_TILE: usize = 4096;
/// The indexer's query and key amax are not floored: the served reference's config reader writes
/// `dsa_fp8_indexer_{q,k}_amax_floor` = 0.0 when params.json has no key (this checkpoint has none), which overrides the
/// module default of 1e-10. A zero head or key gets scale 0 and zero codes.
pub const INDEXER_AMAX_FLOOR: f32 = 0.0;
/// `fl32(128^-1/2 * 4^-1/2)`, the indexer's head-weight scale.
pub const WEIGHTS_SCALE: f32 = f32::from_bits(0x3d35_04f3);

/// Indexer head counts, attention head counts and model widths the kernels are compiled for.
pub const INDEX_HEADS: [usize; 2] = [4, 8];
pub const ATTN_HEADS: [usize; 2] = [16, 32];
pub const DIMS: [usize; 2] = [3072, 5632];

/// `fl32(128^-1/2 * heads^-1/2)`: [`WEIGHTS_SCALE`] for 4 indexer heads, 0.03125 for 8.
pub fn weights_scale(index_heads: usize) -> f32 {
    ((ID as f64).powf(-0.5) * (index_heads as f64).powf(-0.5)) as f32
}

/// True when a row at `pos` runs the indexer (its own context is longer than [`TOPK`]).
pub fn row_sparse(pos: usize) -> bool {
    pos + 1 > TOPK
}

/// Indexer mode of a sublayer from `params.json` `dsa.sharing` (one entry per sublayer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sharing {
    /// Runs its own indexer.
    Full,
    /// Reuses the selection of the nearest earlier `Full` sublayer.
    Shared,
    /// No indexer (not a sparse-attention sublayer).
    Off,
}

/// Parses `dsa.sharing`; for each sublayer, the sublayer whose indexer selection it uses (`None` for `off`). A `shared` entry
/// with no earlier `full` one is refused.
pub fn indexer_source(sharing: &str) -> Result<Vec<Option<usize>>, String> {
    let mut last_full = None;
    let mut out = Vec::new();
    for (i, s) in sharing.split(',').enumerate() {
        let src = match s.trim() {
            "full" => {
                last_full = Some(i);
                Some(i)
            }
            "shared" => Some(last_full.ok_or(format!("dsa.sharing: sublayer {i} is shared with no full sublayer before it"))?),
            "off" => None,
            other => return Err(format!("dsa.sharing: sublayer {i}: unknown mode {other:?}")),
        };
        out.push(src);
    }
    Ok(out)
}

/// Per-row `(slot, absolute position)` on the device, `i32` each. Row `r` writes its keys at `pos[r]` and sees `0..=pos[r]`.
pub struct Rows {
    pub slot: DevBuf,
    pub pos: DevBuf,
    pub n: usize,
    /// Largest `pos + 1` of the rows.
    pub n_max: usize,
    /// Largest slot of the rows.
    pub max_slot: usize,
}

impl Rows {
    /// Refuses an empty call, more than 128 rows, a slot or position list of another length, and negative slots or positions.
    pub fn from_host(slots: &[i32], pos: &[i32]) -> Result<Self, CudaError> {
        if pos.is_empty() || pos.len() != slots.len() || pos.len() > MAX_ROWS {
            return refuse(format!("{} rows with {} slots (1..=128 rows, a slot each)", pos.len(), slots.len()));
        }
        if pos.iter().chain(slots).any(|&v| v < 0) {
            return refuse("a negative slot or position".into());
        }
        let n_max = pos.iter().map(|&p| p as usize + 1).max().unwrap();
        let max_slot = slots.iter().map(|&s| s as usize).max().unwrap();
        Ok(Self { slot: DevBuf::from_slice(slots)?, pos: DevBuf::from_slice(pos)?, n: pos.len(), n_max, max_slot })
    }

    /// The rows `at` of these, a view that must not outlive them. `n_max` and `max_slot` stay the whole call's: bounds, which the
    /// kernels size their grids by.
    pub fn part(&self, at: core::ops::Range<usize>) -> core::mem::ManuallyDrop<Rows> {
        let view = |b: &DevBuf| core::mem::ManuallyDrop::into_inner(b.slice(at.start * 4, at.len() * 4));
        let (slot, pos) = (view(&self.slot), view(&self.pos));
        core::mem::ManuallyDrop::new(Rows { slot, pos, n: at.len(), n_max: self.n_max, max_slot: self.max_slot })
    }
}

/// The block table: `[slots][max_blocks]` i32 page ids.
pub struct BlockTable {
    pub ids: DevBuf,
    pub max_blocks: usize,
    /// Rows of the table (`ids.len() / max_blocks`).
    pub slots: usize,
    /// Pages the table addresses (largest id + 1): a page buffer must hold this many.
    pub pages: usize,
    /// Of a [`BlockTable::pooled`] table, the page its unmapped entries name: the last of `pages`, one past the pool's own.
    pub guard: Option<usize>,
}

impl BlockTable {
    /// Refuses a table that is not whole rows of `max_blocks` or holds a negative page id.
    pub fn from_host(ids: &[i32], max_blocks: usize) -> Result<Self, CudaError> {
        if max_blocks == 0 || ids.is_empty() || ids.len() % max_blocks != 0 {
            return refuse(format!("a block table of {} ids is not whole rows of {max_blocks}", ids.len()));
        }
        if ids.iter().any(|&i| i < 0) {
            return refuse("a negative page id in the block table".into());
        }
        let pages = ids.iter().map(|&i| i as usize + 1).max().unwrap();
        Ok(Self { ids: DevBuf::from_slice(ids)?, max_blocks, slots: ids.len() / max_blocks, pages, guard: None })
    }

    /// A table over a pool of `pages` pages shared by every slot, with nothing mapped yet ([`BlockTable::write`] maps it). Its device
    /// address never changes, so a captured graph reads whatever was written last. **The page buffers hold one page more**
    /// ([`BlockTable::pages`]), the guard: every unmapped entry names it and no slot can. No kernel reads an entry past a row's own
    /// position; one that did, or a write to a page nobody took, would land there and not in another sequence's rows.
    pub fn pooled(slots: usize, max_blocks: usize, pages: usize) -> Result<Self, CudaError> {
        if slots == 0 || max_blocks == 0 || pages == 0 {
            return refuse(format!("a block table of {slots} slots of {max_blocks} blocks over {pages} pages"));
        }
        let ids = DevBuf::from_slice(&vec![pages as i32; slots * max_blocks])?;
        Ok(Self { ids, max_blocks, slots, pages: pages + 1, guard: Some(pages) })
    }

    /// A second handle to the same device table: what is written through one is read through both.
    pub fn alias(&self) -> Self {
        Self { ids: self.ids.subview(0, self.ids.bytes()), ..*self }
    }

    /// Rewrites the whole table of a pool in `st`'s order, an unmapped entry (-1) as the guard page. Refuses a table whose slots own their
    /// pages, another shape and an id outside the pool (the guard's too), with nothing written.
    pub fn write(&mut self, stage: &mut HostStage, ids: &[i32], st: &Stream) -> Result<(), CudaError> {
        let Some(guard) = self.guard else { return refuse("a rewrite of a table whose slots own their pages".into()) };
        if ids.len() != self.slots * self.max_blocks {
            return refuse(format!("{} ids for a table of {} slots of {}", ids.len(), self.slots, self.max_blocks));
        }
        if let Some(bad) = ids.iter().find(|&&i| i < -1 || i >= guard as i32) {
            return refuse(format!("page {bad} in a table over a pool of {guard} pages"));
        }
        let mapped: Vec<i32> = ids.iter().map(|&i| if i < 0 { guard as i32 } else { i }).collect();
        stage.upload(&mut self.ids, &mapped, st)
    }
}

fn refuse<T>(why: String) -> Result<T, CudaError> {
    eprintln!("nck_dsa: refused: {why}");
    Err(CudaError(1))
}

/// Every row's slot is a row of the table, every row's last page is inside the row, and `pages` holds every page the table
/// names, `page_bytes` each.
fn check_paged(rows: &Rows, table: &BlockTable, pages: &DevBuf, page_bytes: usize, what: &str) -> Result<(), CudaError> {
    if rows.max_slot >= table.slots {
        return refuse(format!("{what}: slot {} outside a table of {} slots", rows.max_slot, table.slots));
    }
    if (rows.n_max - 1) / PAGE >= table.max_blocks {
        return refuse(format!("{what}: position {} past {} blocks of {PAGE}", rows.n_max - 1, table.max_blocks));
    }
    need(pages, table.pages * page_bytes, what)
}

/// The score stride for rows of up to `max_context` positions.
pub fn score_stride(max_context: usize) -> usize {
    max_context.div_ceil(SELECT_TILE).max(1) * SELECT_TILE
}

/// Scratch of the selection: score keys, three histograms and tile counts per row.
pub struct IndexWorkspace {
    pub buf: DevBuf,
    pub rows: usize,
    pub s_stride: usize,
}

impl IndexWorkspace {
    pub fn bytes_for(rows: usize, max_context: usize) -> usize {
        unsafe { ffi::gb_nck_select_ws_bytes(rows as i32, score_stride(max_context) as i32) }
    }
    pub fn new(rows: usize, max_context: usize) -> Result<Self, CudaError> {
        let s_stride = score_stride(max_context);
        Ok(Self { buf: DevBuf::alloc(Self::bytes_for(rows, max_context).max(4))?, rows, s_stride })
    }
}

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_nck_ik_write(
            kw: *const c_void,
            kw_stride: i32,
            ln_w: *const f32,
            ln_b: *const f32,
            eps: f32,
            pages: *mut c_void,
            block_table: *const i32,
            max_blocks: i32,
            row_slot: *const i32,
            row_pos: *const i32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_nck_q_norm(
            dim: i32,
            x: *const c_void,
            x_stride: i32,
            w: *const f32,
            b: *const f32,
            eps: f32,
            y: *mut c_void,
            y_stride: i32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_nck_iq_quant(
            heads: i32,
            q: *const c_void,
            q_stride: i32,
            w: *const c_void,
            w_stride: i32,
            wscale: f32,
            q8: *mut c_void,
            wq: *mut f32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_nck_mma_probe(a: *const c_void, bt: *const c_void, c: *const f32, d: *mut f32, n: i32, stream: *mut c_void) -> i32;
        pub fn gb_nck_select_ws_bytes(rows: i32, s_stride: i32) -> usize;
        pub fn gb_nck_kv_write_as(
            row_bytes: i32,
            k: *const c_void,
            k_stride: i32,
            v: *const c_void,
            v_stride: i32,
            pages: *mut c_void,
            block_table: *const i32,
            max_blocks: i32,
            row_slot: *const i32,
            row_pos: *const i32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_nck_attn_ws_bytes(heads: i32, rows: i32) -> usize;
        pub fn gb_nck_attn(
            row_bytes: i32,
            heads: i32,
            heads_a_block: i32,
            q: *const c_void,
            q_stride: i32,
            pages: *const c_void,
            block_table: *const i32,
            max_blocks: i32,
            row_slot: *const i32,
            idx: *const i32,
            count: *const i32,
            rows: i32,
            ws: *mut c_void,
            out: *mut c_void,
            out_stride: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_nck_index(
            heads: i32,
            q8: *const c_void,
            wq: *const f32,
            pages: *const c_void,
            block_table: *const i32,
            max_blocks: i32,
            row_slot: *const i32,
            row_pos: *const i32,
            rows: i32,
            n_max: i32,
            s_stride: i32,
            ws: *mut c_void,
            out: *mut i32,
            count: *mut i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

fn need(buf: &DevBuf, bytes: usize, what: &str) -> Result<(), CudaError> {
    if buf.bytes() < bytes {
        return refuse(format!("{what} holds {} bytes, needs {bytes}", buf.bytes()));
    }
    Ok(())
}

/// Runs `n` single FP8 `mma.sync m16n8k32` instructions (e4m3 x e4m3 -> f32), the instruction the score's dot follows, so a
/// test can hold [`reference::mma_step`] to it: case i is `a` `[n][16][32]` codes (row major), `bt` `[n][8][32]` codes (a column
/// of B a row), `c` f32 `[n][16][8]` -> `d` f32 `[n][16][8]`.
pub fn mma_probe(stream: &Stream, a: &DevBuf, bt: &DevBuf, c: &DevBuf, d: &mut DevBuf, n: usize) -> Result<(), CudaError> {
    need(a, n * 512, "mma_probe a")?;
    need(bt, n * 256, "mma_probe bt")?;
    need(c, n * 512, "mma_probe c")?;
    need(d, n * 512, "mma_probe d")?;
    CudaError::check(unsafe {
        ffi::gb_nck_mma_probe(a.ptr(), bt.ptr(), c.ptr() as *const f32, d.ptr() as *mut f32, n as i32, stream.raw())
    })
}

/// Writes each row's indexer key (LayerNorm, FP8) at its position. `kw` bf16 `[rows][kw_stride]`, the raw `indexer.wk` output in
/// its first 128 values (the fused `[k | w]` projection has stride 132); `ln_w`, `ln_b` f32 `[128]`.
#[allow(clippy::too_many_arguments)]
pub fn ik_write(
    stream: &Stream,
    kw: &DevBuf,
    kw_stride: usize,
    ln_w: &DevBuf,
    ln_b: &DevBuf,
    eps: f32,
    pages: &mut DevBuf,
    table: &BlockTable,
    rows: &Rows,
) -> Result<(), CudaError> {
    if kw_stride < ID {
        return refuse(format!("ik_write: kw stride {kw_stride} < {ID}"));
    }
    check_paged(rows, table, pages, IK_PAGE_BYTES, "ik_write pages")?;
    need(kw, ((rows.n - 1) * kw_stride + ID) * 2, "kw")?;
    need(ln_w, ID * 4, "ln_w")?;
    need(ln_b, ID * 4, "ln_b")?;
    CudaError::check(unsafe {
        ffi::gb_nck_ik_write(
            kw.ptr(),
            kw_stride as i32,
            ln_w.ptr() as *const f32,
            ln_b.ptr() as *const f32,
            eps,
            pages.ptr(),
            table.ids.ptr() as *const i32,
            table.max_blocks as i32,
            rows.slot.ptr() as *const i32,
            rows.pos.ptr() as *const i32,
            rows.n as i32,
            stream.raw(),
        )
    })
}

/// Width of the model (the indexer's query-input LayerNorm).
pub const DIM: usize = 3072;

/// The indexer's query-input LayerNorm (`q_input_norm`, with bias): `x` bf16 `[rows][x_stride]`, `w`, `b` f32 `[3072]`, `y` bf16
/// `[rows][y_stride]` (the input of `wq_b`).
#[allow(clippy::too_many_arguments)]
pub fn q_norm(
    stream: &Stream,
    x: &DevBuf,
    x_stride: usize,
    w: &DevBuf,
    b: &DevBuf,
    eps: f32,
    y: &mut DevBuf,
    y_stride: usize,
    rows: usize,
) -> Result<(), CudaError> {
    q_norm_for(Geom::NANO, stream, x, x_stride, w, b, eps, y, y_stride, rows)
}

/// [`q_norm`] at the geometry's model width.
#[allow(clippy::too_many_arguments)]
pub fn q_norm_for(
    g: Geom,
    stream: &Stream,
    x: &DevBuf,
    x_stride: usize,
    w: &DevBuf,
    b: &DevBuf,
    eps: f32,
    y: &mut DevBuf,
    y_stride: usize,
    rows: usize,
) -> Result<(), CudaError> {
    nck_geom::check("nck_dsa::q_norm", "model width", g.dim, &DIMS)?;
    let dim = g.dim;
    need(x, ((rows - 1) * x_stride + dim) * 2, "x")?;
    need(y, ((rows - 1) * y_stride + dim) * 2, "y")?;
    need(w, dim * 4, "w")?;
    need(b, dim * 4, "b")?;
    CudaError::check(unsafe {
        ffi::gb_nck_q_norm(
            dim as i32,
            x.ptr(),
            x_stride as i32,
            w.ptr() as *const f32,
            b.ptr() as *const f32,
            eps,
            y.ptr(),
            y_stride as i32,
            rows as i32,
            stream.raw(),
        )
    })
}

/// The FP8 queries and scaled head weights. `q` bf16 `[rows][q_stride]` (heads 0..3 of 128 first), `w` bf16 `[rows][w_stride]`
/// (the 4 head weights first); out `q8` `[rows][4][128]` e4m3, `wq` f32 `[rows][4]`.
#[allow(clippy::too_many_arguments)]
pub fn iq_quant(
    stream: &Stream,
    q: &DevBuf,
    q_stride: usize,
    w: &DevBuf,
    w_stride: usize,
    q8: &mut DevBuf,
    wq: &mut DevBuf,
    rows: usize,
) -> Result<(), CudaError> {
    iq_quant_for(Geom::NANO, stream, q, q_stride, w, w_stride, q8, wq, rows)
}

/// [`iq_quant`] with the geometry's indexer heads: `q8` `[rows][heads][128]`, `wq` `[rows][heads]`.
#[allow(clippy::too_many_arguments)]
pub fn iq_quant_for(
    g: Geom,
    stream: &Stream,
    q: &DevBuf,
    q_stride: usize,
    w: &DevBuf,
    w_stride: usize,
    q8: &mut DevBuf,
    wq: &mut DevBuf,
    rows: usize,
) -> Result<(), CudaError> {
    nck_geom::check("nck_dsa::iq_quant", "indexer head count", g.index_heads, &INDEX_HEADS)?;
    let heads = g.index_heads;
    need(q, ((rows - 1) * q_stride + heads * ID) * 2, "q")?;
    need(w, ((rows - 1) * w_stride + heads) * 2, "w")?;
    need(q8, rows * heads * ID, "q8")?;
    need(wq, rows * heads * 4, "wq")?;
    CudaError::check(unsafe {
        ffi::gb_nck_iq_quant(
            heads as i32,
            q.ptr(),
            q_stride as i32,
            w.ptr(),
            w_stride as i32,
            weights_scale(heads),
            q8.ptr(),
            wq.ptr() as *mut f32,
            rows as i32,
            stream.raw(),
        )
    })
}

/// Scores and selection: `out` i32 `[rows][2048]` (ascending positions, then -1), `count` i32 `[rows]`.
#[allow(clippy::too_many_arguments)]
pub fn index(
    stream: &Stream,
    q8: &DevBuf,
    wq: &DevBuf,
    pages: &DevBuf,
    table: &BlockTable,
    rows: &Rows,
    ws: &mut IndexWorkspace,
    out: &mut DevBuf,
    count: &mut DevBuf,
) -> Result<(), CudaError> {
    index_for(Geom::NANO, stream, q8, wq, pages, table, rows, ws, out, count)
}

/// [`index`] with the geometry's indexer heads.
#[allow(clippy::too_many_arguments)]
pub fn index_for(
    g: Geom,
    stream: &Stream,
    q8: &DevBuf,
    wq: &DevBuf,
    pages: &DevBuf,
    table: &BlockTable,
    rows: &Rows,
    ws: &mut IndexWorkspace,
    out: &mut DevBuf,
    count: &mut DevBuf,
) -> Result<(), CudaError> {
    nck_geom::check("nck_dsa::index", "indexer head count", g.index_heads, &INDEX_HEADS)?;
    let heads = g.index_heads;
    if rows.n > ws.rows || rows.n_max > ws.s_stride {
        return refuse(format!(
            "index: {} rows to position {} in a workspace of {} rows, {}",
            rows.n, rows.n_max, ws.rows, ws.s_stride
        ));
    }
    check_paged(rows, table, pages, IK_PAGE_BYTES, "index pages")?;
    need(q8, rows.n * heads * ID, "q8")?;
    need(wq, rows.n * heads * 4, "wq")?;
    need(out, rows.n * TOPK * 4, "out")?;
    need(count, rows.n * 4, "count")?;
    CudaError::check(unsafe {
        ffi::gb_nck_index(
            heads as i32,
            q8.ptr(),
            wq.ptr() as *const f32,
            pages.ptr(),
            table.ids.ptr() as *const i32,
            table.max_blocks as i32,
            rows.slot.ptr() as *const i32,
            rows.pos.ptr() as *const i32,
            rows.n as i32,
            rows.n_max as i32,
            ws.s_stride as i32,
            ws.buf.ptr(),
            out.ptr() as *mut i32,
            count.ptr() as *mut i32,
            stream.raw(),
        )
    })
}

/// Attention heads (Nano), head dim and the positions of an attention chunk.
pub const NQ: usize = 16;
pub const HD: usize = 256;
pub const ATTN_CHUNK: usize = 128;

/// Writes each row's K and V (bf16 `[rows][k_stride]`, `[rows][v_stride]`, 256 values first) as a 528-byte FP8 row at its
/// position of the KV pages.
#[allow(clippy::too_many_arguments)]
pub fn kv_write(
    stream: &Stream,
    k: &DevBuf,
    k_stride: usize,
    v: &DevBuf,
    v_stride: usize,
    pages: &mut DevBuf,
    table: &BlockTable,
    rows: &Rows,
) -> Result<(), CudaError> {
    kv_write_as(KvRows::Fp8, stream, k, k_stride, v, v_stride, pages, table, rows)
}

/// [`kv_write`] into a cache kept as `kind`; a BF16 row is the values as they came.
#[allow(clippy::too_many_arguments)]
pub fn kv_write_as(
    kind: KvRows,
    stream: &Stream,
    k: &DevBuf,
    k_stride: usize,
    v: &DevBuf,
    v_stride: usize,
    pages: &mut DevBuf,
    table: &BlockTable,
    rows: &Rows,
) -> Result<(), CudaError> {
    if k_stride < HD || v_stride < HD {
        return refuse(format!("kv_write: k / v strides {k_stride} / {v_stride} < {HD}"));
    }
    check_paged(rows, table, pages, kind.page_bytes(), "kv_write pages")?;
    need(k, ((rows.n - 1) * k_stride + HD) * 2, "k")?;
    need(v, ((rows.n - 1) * v_stride + HD) * 2, "v")?;
    CudaError::check(unsafe {
        ffi::gb_nck_kv_write_as(
            kind.row_bytes() as i32,
            k.ptr(),
            k_stride as i32,
            v.ptr(),
            v_stride as i32,
            pages.ptr(),
            table.ids.ptr() as *const i32,
            table.max_blocks as i32,
            rows.slot.ptr() as *const i32,
            rows.pos.ptr() as *const i32,
            rows.n as i32,
            stream.raw(),
        )
    })
}

/// Scratch of the attention: per row 16 chunks x the heads of 256 partial sums, a max and a sum.
pub struct AttnWorkspace {
    pub buf: DevBuf,
    pub rows: usize,
}

impl AttnWorkspace {
    pub fn bytes_for(rows: usize) -> usize {
        Self::bytes_for_heads(NQ, rows)
    }
    pub fn bytes_for_heads(heads: usize, rows: usize) -> usize {
        unsafe { ffi::gb_nck_attn_ws_bytes(heads as i32, rows as i32) }
    }
    pub fn new(rows: usize) -> Result<Self, CudaError> {
        Self::new_for(NQ, rows)
    }
    /// For calls of `heads` query heads.
    pub fn new_for(heads: usize, rows: usize) -> Result<Self, CudaError> {
        nck_geom::check("nck_dsa::attn", "query head count", heads, &ATTN_HEADS)?;
        Ok(Self { buf: DevBuf::alloc(Self::bytes_for_heads(heads, rows).max(4))?, rows })
    }
}

/// Sparse multi-query attention: `q` bf16 `[rows][q_stride]` (16 x 256 first) over each row's selected positions (`idx` i32
/// `[rows][2048]`, `count` i32 `[rows]`, from [`index`]); `out` bf16 `[rows][out_stride]`.
#[allow(clippy::too_many_arguments)]
pub fn attn(
    stream: &Stream,
    q: &DevBuf,
    q_stride: usize,
    pages: &DevBuf,
    table: &BlockTable,
    rows: &Rows,
    idx: &DevBuf,
    count: &DevBuf,
    ws: &mut AttnWorkspace,
    out: &mut DevBuf,
    out_stride: usize,
) -> Result<(), CudaError> {
    attn_for(NQ, stream, q, q_stride, pages, table, rows, idx, count, ws, out, out_stride)
}

/// [`attn`] with `heads` query heads (32, or a rank's 16): `q` and `out` hold `heads` x 256 values a row first; `ws` from
/// [`AttnWorkspace::new_for`] of the same head count.
#[allow(clippy::too_many_arguments)]
pub fn attn_for(
    heads: usize,
    stream: &Stream,
    q: &DevBuf,
    q_stride: usize,
    pages: &DevBuf,
    table: &BlockTable,
    rows: &Rows,
    idx: &DevBuf,
    count: &DevBuf,
    ws: &mut AttnWorkspace,
    out: &mut DevBuf,
    out_stride: usize,
) -> Result<(), CudaError> {
    attn_as(KvRows::Fp8, heads, stream, q, q_stride, pages, table, rows, idx, count, ws, out, out_stride)
}

/// [`attn_for`] over a cache kept as `kind`; the workspace is the same for either.
#[allow(clippy::too_many_arguments)]
pub fn attn_as(
    kind: KvRows,
    heads: usize,
    stream: &Stream,
    q: &DevBuf,
    q_stride: usize,
    pages: &DevBuf,
    table: &BlockTable,
    rows: &Rows,
    idx: &DevBuf,
    count: &DevBuf,
    ws: &mut AttnWorkspace,
    out: &mut DevBuf,
    out_stride: usize,
) -> Result<(), CudaError> {
    attn_tiled(kind, heads, AttnTile::Heads4, stream, q, q_stride, pages, table, rows, idx, count, ws, out, out_stride)
}

/// Query heads that share a block of the attention and its one read of the selected K/V rows. Never a bit of the result.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AttnTile {
    #[default]
    Heads4,
    Heads16,
}

impl AttnTile {
    /// The faster one for a call of `rows` rows, over 16 heads (a rank of Flash) or 32, both kinds of row (docs/NEMOCHONK_FLASH_CEILING.md).
    /// The callers that name no tile keep four heads a block.
    pub fn for_rows(rows: usize) -> AttnTile {
        if rows >= 4 {
            AttnTile::Heads16
        } else {
            AttnTile::Heads4
        }
    }
}

/// [`attn_as`] with the kernel's tile chosen by the caller (benchmarks and the tile-invariance test).
#[allow(clippy::too_many_arguments)]
pub fn attn_tiled(
    kind: KvRows,
    heads: usize,
    tile: AttnTile,
    stream: &Stream,
    q: &DevBuf,
    q_stride: usize,
    pages: &DevBuf,
    table: &BlockTable,
    rows: &Rows,
    idx: &DevBuf,
    count: &DevBuf,
    ws: &mut AttnWorkspace,
    out: &mut DevBuf,
    out_stride: usize,
) -> Result<(), CudaError> {
    nck_geom::check("nck_dsa::attn", "query head count", heads, &ATTN_HEADS)?;
    if rows.n > ws.rows {
        return refuse(format!("attn: {} rows in a workspace of {}", rows.n, ws.rows));
    }
    need(&ws.buf, AttnWorkspace::bytes_for_heads(heads, rows.n), "attn workspace")?;
    check_paged(rows, table, pages, kind.page_bytes(), "attn pages")?;
    need(q, ((rows.n - 1) * q_stride + heads * HD) * 2, "q")?;
    need(idx, rows.n * TOPK * 4, "idx")?;
    need(count, rows.n * 4, "count")?;
    need(out, ((rows.n - 1) * out_stride + heads * HD) * 2, "out")?;
    CudaError::check(unsafe {
        ffi::gb_nck_attn(
            kind.row_bytes() as i32,
            heads as i32,
            match tile {
                AttnTile::Heads4 => 4,
                AttnTile::Heads16 => 16,
            },
            q.ptr(),
            q_stride as i32,
            pages.ptr(),
            table.ids.ptr() as *const i32,
            table.max_blocks as i32,
            rows.slot.ptr() as *const i32,
            idx.ptr() as *const i32,
            count.ptr() as *const i32,
            rows.n as i32,
            ws.buf.ptr(),
            out.ptr(),
            out_stride as i32,
            stream.raw(),
        )
    })
}

// ---- the sparse-attention sublayer entry point (trunk sublayers and the MTP block alike)

/// The shape these kernels serve: `(heads, kv_heads, head_dim, top_k, index_heads, index_dim)`. A caller checks its config (a
/// trunk sublayer's `dsa` block or the MTP block's `mtp.dsa`) with [`supports`] and refuses any other shape.
pub const SHAPE: (usize, usize, usize, usize, usize, usize) = (NQ, 1, HD, TOPK, IH, ID);

/// Whether a config's sparse-attention shape is the one these kernels serve (no RoPE on the indexer, FP8 rows).
pub fn supports(heads: usize, kv_heads: usize, head_dim: usize, top_k: usize, index_heads: usize, index_dim: usize) -> bool {
    (heads, kv_heads, head_dim, top_k, index_heads, index_dim) == SHAPE
}

/// [`supports`] for a geometry: its query and indexer heads, the rest as [`SHAPE`].
pub fn supports_for(
    g: Geom,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    top_k: usize,
    index_heads: usize,
    index_dim: usize,
) -> bool {
    (heads, kv_heads, head_dim, top_k, index_heads, index_dim) == (g.attn_heads, 1, HD, TOPK, g.index_heads, ID)
}

/// Bytes a token of one KV class: the 528-byte FP8 K/V row, plus the 132-byte FP8 indexer key when the class runs its own
/// indexer (660 B a token; the MTP block's class is one of these).
pub fn bytes_per_token(own_indexer: bool) -> usize {
    KvRows::Fp8.bytes_per_token(own_indexer)
}

/// One KV class's pages: a trunk sparse-attention sublayer's or the MTP block's. `kv` holds [`KV_PAGE_BYTES`] a page, `ik`
/// [`IK_PAGE_BYTES`] a page for a class with its own indexer (`None` for a `shared` sublayer). Every class is addressed through
/// the one block table the caller passes, so a class is only its page memory. Rows are keyed by (slot, position) alone: a draft
/// row written at p + 1 is overwritten by the next write at that position and never read by a row at or below p, so rejecting a
/// draft needs no copy and no clean-up (the pages for p + 1..p + depth must be in the table before the call).
pub struct DsaPages<'a> {
    pub kv: &'a mut DevBuf,
    pub ik: Option<&'a mut DevBuf>,
}

/// A bf16 operand: buffer and row stride in elements.
pub type Operand<'a> = (&'a DevBuf, usize);

/// The rows' projections, produced by the caller's linears: `q` = the `wq` output (16 x 256 first), `k`, `v` = the `wk`, `wv`
/// outputs (256 first). For a sublayer with its own indexer: `ik` = the indexer key projection (128 first), `iw` = the head
/// weights (`weights_proj`, 4 first), `iq` = the indexer query (`wq_b` of [`q_norm`]'s output, 4 x 128 first).
pub struct DsaInputs<'a> {
    pub q: Operand<'a>,
    pub k: Operand<'a>,
    pub v: Operand<'a>,
    pub indexer: Option<IndexerInputs<'a>>,
}

/// The indexer's inputs and its key LayerNorm (weight, bias f32 `[128]`, eps = `dsa.norm_eps`).
pub struct IndexerInputs<'a> {
    pub ik: Operand<'a>,
    pub iw: Operand<'a>,
    pub iq: Operand<'a>,
    pub ln_w: &'a DevBuf,
    pub ln_b: &'a DevBuf,
    pub eps: f32,
}

/// A call's selection: per row the selected positions (i32 `[rows][2048]`, ascending) and their count (i32 `[rows]`).
pub struct DsaSelection {
    pub idx: DevBuf,
    pub count: DevBuf,
}

/// Scratch for calls of up to `rows` rows at positions below `max_context`.
pub struct DsaScratch {
    pub q8: DevBuf,
    pub wq: DevBuf,
    pub index: IndexWorkspace,
    pub attn: AttnWorkspace,
}

impl DsaScratch {
    pub fn new(rows: usize, max_context: usize) -> Result<Self, CudaError> {
        Self::new_for(Geom::NANO, NQ, rows, max_context)
    }

    /// For [`sublayer_for`] calls of this geometry with `heads` query heads.
    pub fn new_for(g: Geom, heads: usize, rows: usize, max_context: usize) -> Result<Self, CudaError> {
        Ok(Self {
            q8: DevBuf::alloc(rows * g.index_heads * ID)?,
            wq: DevBuf::alloc(rows * g.index_heads * 4)?,
            index: IndexWorkspace::new(rows, max_context)?,
            attn: AttnWorkspace::new_for(heads, rows)?,
        })
    }
}

impl DsaSelection {
    pub fn new(rows: usize) -> Result<Self, CudaError> {
        Ok(Self { idx: DevBuf::alloc(rows * TOPK * 4)?, count: DevBuf::alloc(rows * 4)? })
    }
}

/// Where a call's selection comes from.
pub enum Select<'a> {
    /// Run this class's indexer and leave the selection here (for the `shared` sublayers of the same step and rows).
    Own(&'a mut DsaSelection),
    /// Take the selection a `full` sublayer made for the same rows in the same step.
    Shared(&'a DsaSelection),
}

/// One sparse-attention sublayer, between the caller's projections and its `wo`, for `rows` (each its slot and absolute write
/// position; any mix of streams, prefill chunks, decode rows and draft rows) in the class `pages`: writes each row's K/V row
/// (and, with [`Select::Own`], its indexer key), selects, attends, and writes bf16 `[rows][out_stride]` (16 x 256 first, the
/// input of `wo`). A row's bits depend only on its own inputs, its position and the class's rows at positions up to its own,
/// never on the other rows of the call.
#[allow(clippy::too_many_arguments)]
pub fn sublayer(
    stream: &Stream,
    pages: DsaPages<'_>,
    table: &BlockTable,
    rows: &Rows,
    inputs: &DsaInputs<'_>,
    select: Select<'_>,
    scratch: &mut DsaScratch,
    out: &mut DevBuf,
    out_stride: usize,
) -> Result<(), CudaError> {
    sublayer_for(Geom::NANO, NQ, stream, pages, table, rows, inputs, select, scratch, out, out_stride)
}

/// [`sublayer`] at the geometry's indexer heads with `heads` query heads (32, or a rank's 16 of them, over the whole KV and
/// index): `inputs.q` and `out` hold `heads` x 256 values a row first, `iw` the indexer's head weights, `iq` its heads x 128.
#[allow(clippy::too_many_arguments)]
pub fn sublayer_for(
    g: Geom,
    heads: usize,
    stream: &Stream,
    pages: DsaPages<'_>,
    table: &BlockTable,
    rows: &Rows,
    inputs: &DsaInputs<'_>,
    select: Select<'_>,
    scratch: &mut DsaScratch,
    out: &mut DevBuf,
    out_stride: usize,
) -> Result<(), CudaError> {
    sublayer_as(KvRows::Fp8, g, heads, stream, pages, table, rows, inputs, select, scratch, out, out_stride)
}

/// [`sublayer_for`] in a class whose K/V rows are kept as `kind` (`pages.kv` holds [`KvRows::page_bytes`] a page).
#[allow(clippy::too_many_arguments)]
pub fn sublayer_as(
    kind: KvRows,
    g: Geom,
    heads: usize,
    stream: &Stream,
    pages: DsaPages<'_>,
    table: &BlockTable,
    rows: &Rows,
    inputs: &DsaInputs<'_>,
    select: Select<'_>,
    scratch: &mut DsaScratch,
    out: &mut DevBuf,
    out_stride: usize,
) -> Result<(), CudaError> {
    nck_geom::check("nck_dsa::sublayer", "query head count", heads, &ATTN_HEADS)?;
    nck_geom::check("nck_dsa::sublayer", "indexer head count", g.index_heads, &INDEX_HEADS)?;
    // everything a call needs is checked before it writes a row
    let own = match &select {
        Select::Own(_) => match (inputs.indexer.as_ref(), pages.ik) {
            (Some(ix), Some(ik)) => Some((ix, ik)),
            (None, _) => return refuse("sublayer: Select::Own needs the indexer inputs".into()),
            (_, None) => return refuse("sublayer: Select::Own needs a class with indexer pages".into()),
        },
        Select::Shared(_) => None,
    };
    kv_write_as(kind, stream, inputs.k.0, inputs.k.1, inputs.v.0, inputs.v.1, &mut *pages.kv, table, rows)?;
    let sel: &DsaSelection = match (select, own) {
        (Select::Own(sel), Some((ix, ik))) => {
            ik_write(stream, ix.ik.0, ix.ik.1, ix.ln_w, ix.ln_b, ix.eps, &mut *ik, table, rows)?;
            iq_quant_for(g, stream, ix.iq.0, ix.iq.1, ix.iw.0, ix.iw.1, &mut scratch.q8, &mut scratch.wq, rows.n)?;
            index_for(g, stream, &scratch.q8, &scratch.wq, &*ik, table, rows, &mut scratch.index, &mut sel.idx, &mut sel.count)?;
            sel
        }
        (Select::Shared(sel), _) => sel,
        (Select::Own(_), None) => unreachable!(),
    };
    attn_as(
        kind,
        heads,
        stream,
        inputs.q.0,
        inputs.q.1,
        &*pages.kv,
        table,
        rows,
        &sel.idx,
        &sel.count,
        &mut scratch.attn,
        out,
        out_stride,
    )
}

/// The indexer arithmetic on the host, operation for operation what the kernels do.
pub mod reference {
    use super::{weights_scale, ID, IH, TOPK};

    /// e4m3 value of a code (exact).
    pub fn e4m3_decode(c: u8) -> f32 {
        let s = if c & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let e = ((c >> 3) & 0xf) as i32;
        let m = (c & 7) as f32;
        let mag = if e == 0 { m * (2.0f32).powi(-9) } else { (8.0 + m) * (2.0f32).powi(e - 10) };
        s * mag
    }

    /// Round-to-nearest-even e4m3 code of `x`, |x| <= 448 (the hardware `cvt.rn.satfinite.e4m3x2.f32` on clamped input).
    pub fn e4m3_encode(x: f32) -> u8 {
        let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
        let a = x.abs().min(448.0) as f64;
        let code = if a < 2f64.powi(-6) {
            let q = (a / 2f64.powi(-9)).round_ties_even() as u8; // 0..=8; 8 is the code of 2^-6
            q
        } else {
            let mut e = a.log2().floor() as i32;
            if 2f64.powi(e) > a {
                e -= 1;
            }
            let mut q = (a / 2f64.powi(e - 3)).round_ties_even() as i32; // 8..=16
            if q == 16 {
                e += 1;
                q = 8;
            }
            (((e + 7) as u8) << 3) | ((q - 8) as u8)
        };
        sign | code
    }

    /// The power-of-two scale of a block whose largest magnitude is `amax`.
    pub fn pow2_scale(amax: f32) -> f32 {
        let s = amax / 448.0;
        f32::from_bits((s.to_bits().wrapping_add(0x007f_ffff)) & 0x7f80_0000)
    }

    pub fn inv_scale(s: f32) -> f32 {
        if s == 0.0 {
            0.0
        } else {
            1.0 / s
        }
    }

    /// The FP8 code of `x` under scale reciprocal `inv`.
    pub fn quant(x: f32, inv: f32) -> u8 {
        e4m3_encode((x * inv).clamp(-448.0, 448.0))
    }

    /// The order key of a score: larger key = larger score; -0 == +0.
    pub fn order_key(s: f32) -> u32 {
        let u = (s + 0.0).to_bits();
        if u & 0x8000_0000 != 0 {
            !u
        } else {
            u | 0x8000_0000
        }
    }

    /// A warp's sum: lane `l` holds `p[l]`; `p[l] += p[l ^ m]` for m = 16, 8, 4, 2, 1.
    pub fn warp_sum(mut p: [f32; 32]) -> f32 {
        for m in [16usize, 8, 4, 2, 1] {
            let q = p;
            for l in 0..32 {
                p[l] = q[l] + q[l ^ m];
            }
        }
        p[0]
    }

    /// The indexer key of one token from its raw projection (bf16 values as f32) and the LayerNorm parameters.
    pub fn ik_row(k: &[f32], ln_w: &[f32], ln_b: &[f32], eps: f32) -> ([u8; ID], f32) {
        let lanes = |f: &dyn Fn(usize) -> f32| -> [f32; 32] {
            core::array::from_fn(|l| {
                let mut t = f(4 * l);
                for i in 1..4 {
                    t += f(4 * l + i);
                }
                t
            })
        };
        let mean = warp_sum(lanes(&|i| k[i])) / 128.0;
        let d: Vec<f32> = k[..ID].iter().map(|&x| x - mean).collect();
        let var = warp_sum(lanes(&|i| d[i] * d[i])) / 128.0;
        let rstd = 1.0 / (var + eps).sqrt();
        let y: Vec<f32> = (0..ID).map(|i| crate::num::round_bf16(((d[i] * rstd) * ln_w[i]) + ln_b[i])).collect();
        let s = pow2_scale(y.iter().fold(0f32, |a, &v| a.max(v.abs())));
        let inv = inv_scale(s);
        (core::array::from_fn(|i| quant(y[i], inv)), s)
    }

    /// The query-input LayerNorm of one row (3072 or 5632 bf16 values as f32): bf16 outputs as f32.
    pub fn q_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
        let block = |f: &dyn Fn(usize) -> f32| -> f32 {
            let warps: Vec<f32> = (0..x.len() / 256)
                .map(|wp| {
                    warp_sum(core::array::from_fn(|l| {
                        let t = 32 * wp + l;
                        let mut s = f(8 * t);
                        for i in 1..8 {
                            s += f(8 * t + i);
                        }
                        s
                    }))
                })
                .collect();
            warps[1..].iter().fold(warps[0], |a, &x| a + x)
        };
        let mean = block(&|i| x[i]) / x.len() as f32;
        let d: Vec<f32> = x.iter().map(|&v| v - mean).collect();
        let var = block(&|i| d[i] * d[i]) / x.len() as f32;
        let rstd = 1.0 / (var + eps).sqrt();
        (0..x.len()).map(|i| crate::num::round_bf16(((d[i] * rstd) * w[i]) + b[i])).collect()
    }

    /// The FP8 queries and scaled head weights of one row (`q` the 512 bf16 values, `w` the 4 head weights, as f32).
    pub fn iq_row(q: &[f32], w: &[f32]) -> ([u8; IH * ID], [f32; IH]) {
        let (q8, wq) = iq_row_for(IH, q, w);
        (q8.try_into().unwrap(), wq.try_into().unwrap())
    }

    /// [`iq_row`] with `heads` indexer heads.
    pub fn iq_row_for(heads: usize, q: &[f32], w: &[f32]) -> (Vec<u8>, Vec<f32>) {
        let mut q8 = vec![0u8; heads * ID];
        let mut wq = vec![0f32; heads];
        for h in 0..heads {
            let v = &q[h * ID..(h + 1) * ID];
            let s = pow2_scale(v.iter().fold(0f32, |a, &x| a.max(x.abs())));
            let inv = inv_scale(s);
            for i in 0..ID {
                q8[h * ID + i] = quant(v[i], inv);
            }
            wq[h] = (w[h] * s) * weights_scale(heads);
        }
        (q8, wq)
    }

    /// The score of one key; the indexer heads are those of `wq`.
    pub fn score(q8: &[u8], wq: &[f32], k8: &[u8], ks: f32) -> f32 {
        let relu = |d: f32| if d > 0.0 { d } else { 0.0 };
        let d: Vec<f32> = (0..wq.len()).map(|h| relu(mma_dot(&q8[h * ID..(h + 1) * ID], k8))).collect();
        let part = |h: usize| d[h].mul_add(wq[h], d[h + 1] * wq[h + 1]) * ks;
        (2..wq.len()).step_by(2).fold(part(0), |s, h| s + part(h))
    }

    /// `a . b` of e4m3 codes in the reference kernel's form: four chained FP8 MMA k-steps of 32 from 0, each as the instruction
    /// computes it (measured on a GB10): E = the largest of each nonzero product's exponent sum and the accumulator's exponent;
    /// every product and the accumulator truncated toward zero to a multiple of 2^(E - 25); the exact sum rounded toward zero to
    /// fp32. Integer arithmetic in units of 2^-18 throughout (see `nck_dsa.cuh`).
    pub fn mma_dot(a: &[u8], b: &[u8]) -> f32 {
        let mut acc = 0i64;
        for (x, y) in a.chunks_exact(STEP).zip(b.chunks_exact(STEP)) {
            acc = mma_step(acc, x, y);
        }
        acc as f32 / 262_144.0
    }

    /// One k-step: `acc` and the result in units of 2^-18 (the result has at most 24 significant bits).
    pub fn mma_step(acc: i64, a: &[u8], b: &[u8]) -> i64 {
        let mut e = if acc != 0 { msb(acc) } else { 0 };
        for (&p, &q) in a.iter().zip(b) {
            if let (Some(ip), Some(iq)) = (e4m3_idx(p), e4m3_idx(q)) {
                e = e.max(ip + iq);
            }
        }
        let t = e - WINDOW;
        let s: i64 = a.iter().zip(b).map(|(&p, &q)| trunc(e4m3_units(p) * e4m3_units(q), t)).sum::<i64>() + trunc(acc, t);
        if s == 0 {
            0
        } else {
            trunc(s, msb(s) - 23)
        }
    }

    /// One k-step from an fp32 accumulator, as the instruction gives it (`c` a multiple of 2^-18, as every accumulator of the
    /// dot is; the result too).
    pub fn mma_step_f32(c: f32, a: &[u8], b: &[u8]) -> f32 {
        let units = (c as f64 * 262_144.0) as i64;
        assert_eq!(units as f64 / 262_144.0, c as f64, "mma_step_f32: {c} is not a multiple of 2^-18");
        mma_step(units, a, b) as f32 / 262_144.0
    }

    /// Dims of one k-step of the dot.
    pub const STEP: usize = 32;
    /// Bits a step keeps below its top exponent.
    pub const WINDOW: i32 = 25;

    /// An e4m3 code as an integer count of 2^-9.
    pub fn e4m3_units(c: u8) -> i64 {
        let (e, m) = (((c >> 3) & 15) as i64, (c & 7) as i64);
        let u = if e != 0 { (8 | m) << (e - 1) } else { m };
        if c & 0x80 != 0 {
            -u
        } else {
            u
        }
    }

    /// The bit position (units of 2^-9) of the leading bit of 1.m x 2^e, a subnormal at e = 1; `None` for a zero code.
    pub fn e4m3_idx(c: u8) -> Option<i32> {
        if c & 0x7f == 0 {
            return None;
        }
        let e = ((c >> 3) & 15) as i32;
        Some(if e != 0 { e } else { 1 } + 2)
    }

    fn msb(v: i64) -> i32 {
        63 - v.unsigned_abs().leading_zeros() as i32
    }

    /// `v` truncated toward zero to a multiple of 2^t (t <= 0: unchanged).
    pub fn trunc(v: i64, t: i32) -> i64 {
        if t <= 0 {
            return v;
        }
        let m = !((1i64 << t) - 1);
        if v >= 0 {
            v & m
        } else {
            -((-v) & m)
        }
    }

    /// 2^x for x <= 0 as the kernels compute it (`nck_exp2`).
    pub fn exp2(x: f32) -> f32 {
        if !(x >= -150.0) {
            return 0.0;
        }
        let n = x.round_ties_even();
        let f = x - n;
        let c = [0x377fe5feu32, 0x39218489, 0x3aaec3ff, 0x3c1d955b, 0x3d635847, 0x3e75fdf0, 0x3f317218];
        let mut p = f32::from_bits(c[0]);
        for &k in &c[1..] {
            p = p.mul_add(f, f32::from_bits(k));
        }
        p = p.mul_add(f, 1.0);
        let ni = n as i32;
        if ni >= -126 {
            p * f32::from_bits(((ni + 127) as u32) << 23)
        } else {
            (p * f32::from_bits(((ni + 127 + 64) as u32) << 23)) * f32::from_bits(63u32 << 23)
        }
    }

    /// The 528-byte FP8 row of one token's K and V (bf16 values as f32).
    pub fn kv_row(k: &[f32], v: &[f32]) -> Vec<u8> {
        let mut row = vec![0u8; super::KV_ROW];
        for (part, x) in [k, v].into_iter().enumerate() {
            for g in 0..2 {
                let vals = &x[g * 128..(g + 1) * 128];
                let s = pow2_scale(vals.iter().fold(0f32, |a, &y| a.max(y.abs())));
                let inv = inv_scale(s);
                for i in 0..128 {
                    row[part * 256 + g * 128 + i] = quant(vals[i], inv);
                }
                row[512 + 4 * (part * 2 + g)..516 + 4 * (part * 2 + g)].copy_from_slice(&s.to_le_bytes());
            }
        }
        row
    }

    /// The 1,024-byte row of a cache kept in BF16: K then V, as they came.
    pub fn kv_row_bf16(k: &[u16], v: &[u16]) -> Vec<u8> {
        [k, v].into_iter().flat_map(|x| x[..256].iter().flat_map(|b| b.to_le_bytes())).collect()
    }

    /// Value `i` of a row of either kind before its scale (K 0..256, V 256..512); the kinds differ in length.
    fn row_value(row: &[u8], i: usize) -> f32 {
        match row.len() {
            super::KV_ROW => e4m3_decode(row[i]),
            super::KV_ROW_BF16 => crate::num::bf16_to_f32(u16::from_le_bytes([row[2 * i], row[2 * i + 1]])),
            n => panic!("a K/V row of {n} bytes"),
        }
    }

    /// Scale `k` of a row (K's two halves, then V's); a BF16 row has none and reads as 1.
    fn row_scale(row: &[u8], k: usize) -> f32 {
        if row.len() == super::KV_ROW_BF16 {
            return 1.0;
        }
        f32::from_le_bytes(row[512 + 4 * k..516 + 4 * k].try_into().unwrap())
    }

    /// One row's attention output (bf16 values as f32, `[16][256]`) from its query (`[16][256]`, bf16 values as f32) and the
    /// rows of its selected positions (528-byte FP8 or 1,024-byte BF16 ones), in list order.
    /// The chunk partials of one row's attention, `[head][chunk]` = (m, l, acc[256]), as the partial kernel writes them.
    pub fn attention_parts(q: &[f32], rows: &[&[u8]]) -> Vec<Vec<(f32, f32, Vec<f32>)>> {
        use super::{ATTN_CHUNK, HD};
        let cl = f32::from_bits(0x3db8_aa3b);
        let mut all = Vec::with_capacity(q.len() / HD);
        for h in 0..q.len() / HD {
            let qh = &q[h * HD..(h + 1) * HD];
            let mut parts = Vec::new();
            for chunk in rows.chunks(ATTN_CHUNK) {
                let s: Vec<f32> = chunk
                    .iter()
                    .map(|row| {
                        let mut d = [0f32; 2];
                        for (half, dh) in d.iter_mut().enumerate() {
                            for i in 0..128 {
                                *dh = qh[half * 128 + i].mul_add(row_value(row, half * 128 + i), *dh);
                            }
                        }
                        ((d[0] * row_scale(row, 0)) + (d[1] * row_scale(row, 1))) * cl
                    })
                    .collect();
                let m = s.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x));
                let mut p = vec![0f32; ATTN_CHUNK];
                for (j, &sj) in s.iter().enumerate() {
                    p[j] = exp2(sj - m);
                }
                let lanes: [f32; 32] = core::array::from_fn(|l| ((p[4 * l] + p[4 * l + 1]) + p[4 * l + 2]) + p[4 * l + 3]);
                let l = warp_sum(lanes);
                let mut acc = vec![0f32; HD];
                for (j, row) in chunk.iter().enumerate() {
                    let pb = [crate::num::round_bf16(p[j] * row_scale(row, 2)), crate::num::round_bf16(p[j] * row_scale(row, 3))];
                    for (i, a) in acc.iter_mut().enumerate() {
                        *a = pb[i / 128].mul_add(row_value(row, 256 + i), *a);
                    }
                }
                parts.push((m, l, acc));
            }
            all.push(parts);
        }
        all
    }

    /// One row's attention output (bf16 values as f32): the partials merged in chunk order.
    pub fn attention(q: &[f32], rows: &[&[u8]]) -> Vec<f32> {
        use super::HD;
        let mut out = vec![0f32; q.len()];
        for (h, parts) in attention_parts(q, rows).iter().enumerate() {
            let mm = parts.iter().fold(f32::NEG_INFINITY, |a, p| a.max(p.0));
            let mut ll = 0f32;
            let mut aa = vec![0f32; HD];
            for (m, l, acc) in parts {
                let e = exp2(m - mm);
                ll = l.mul_add(e, ll);
                for i in 0..HD {
                    aa[i] = acc[i].mul_add(e, aa[i]);
                }
            }
            for i in 0..HD {
                out[h * HD + i] = crate::num::round_bf16(aa[i] / ll);
            }
        }
        out
    }

    /// The selection of a row at `pos` from its score keys (`keys[j]` for j in 0..=pos): ascending positions.
    pub fn select(keys: &[u32], pos: usize) -> Vec<i32> {
        if !super::row_sparse(pos) {
            return (0..=pos as i32).collect();
        }
        let mut v: Vec<(u32, usize)> = keys[..=pos].iter().copied().zip(0..).collect();
        v.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut sel: Vec<i32> = v[..TOPK].iter().map(|x| x.1 as i32).collect();
        sel.sort_unstable();
        sel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dot as the MMA computes it. (1) A step's sum is rounded toward zero: 448 x 448, then 0.75 x 2^-6 in the next step
    /// (three quarters of an fp32 ulp of 200,704), stays 200,704, where round to nearest gives 200,704.015625. (2) A
    /// product below the window is dropped even when the large ones cancel: 448 x 448 + 2^-9 x 2^-9 - 448 x 448 in one step is
    /// 0, where an exact step gives 2^-18. (3) The window follows the exponent sum, not the product's own top bit (one higher
    /// here): eight terms of 2^-9 beside 448 x 448 survive and add one ulp of fp32; aligned to the top bit they would vanish.
    #[test]
    fn dot_steps_follow_the_mma_rule() {
        let z = || (vec![0u8; ID], vec![0u8; ID]);
        let (mut a, mut b) = z();
        (a[0], b[0]) = (0x7e, 0x7e); // 448 x 448 = 200,704
        (a[32], b[32]) = (0x34, 0x08); // 0.75 x 2^-6, the next step
        assert_eq!(reference::mma_dot(&a, &b), 200_704.0);
        let (mut a, mut b) = z();
        (a[64], b[64]) = (0x7e, 0x7e);
        (a[65], b[65]) = (0x01, 0x01); // 2^-9 x 2^-9
        (a[66], b[66]) = (0xfe, 0x7e); // -448 x 448
        assert_eq!(reference::mma_dot(&a, &b), 0.0);
        let (mut a, mut b) = z();
        (a[0], b[0]) = (0x7e, 0x7e);
        for i in 1..9 {
            (a[i], b[i]) = (0x20, 0x08); // 2^-3 x 2^-6 = 2^-9
        }
        assert_eq!(reference::mma_dot(&a, &b), 200_704.0 + 2f32.powi(-6));
        assert_eq!(reference::trunc(-7, 2), -4);
        assert_eq!(reference::trunc(7, 2), 4);
    }

    #[test]
    fn sharing_of_the_checkpoint() {
        // params.json `dsa.sharing` of NemoChonk-Nano-95B-A7B-Preview (revision 9cd610c3)
        let s = "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off";
        let src = indexer_source(s).unwrap();
        assert_eq!(src.len(), 72);
        let full: Vec<usize> = src.iter().enumerate().filter_map(|(i, s)| (*s == Some(i)).then_some(i)).collect();
        assert_eq!(full, [5, 12, 21, 30, 39, 48, 57, 64]);
        assert_eq!(indexer_source("full,shared,off,shared").unwrap(), [Some(0), Some(0), None, Some(0)]);
        assert!(indexer_source("shared,full").is_err());
        assert!(indexer_source("full,maybe").is_err());
    }

    #[test]
    fn e4m3_encode_round_trips_every_code() {
        for c in 0u8..=255 {
            let e = (c >> 3) & 0xf;
            if e == 15 && c & 7 == 7 {
                continue; // NaN
            }
            let v = reference::e4m3_decode(c);
            let back = reference::e4m3_encode(v);
            assert_eq!(back, c, "code {c:#x} value {v}");
        }
        assert_eq!(reference::e4m3_encode(448.0), 0x7e);
        // ties to even: halfway between 1.0 (code 0x38) and 1.125 (0x39) rounds to 1.0
        assert_eq!(reference::e4m3_encode(1.0625), 0x38);
        assert_eq!(reference::e4m3_encode(1.1875), 0x3a);
        // subnormal steps of 2^-9; half the smallest subnormal rounds to zero (even)
        assert_eq!(reference::e4m3_encode(2f32.powi(-10)), 0);
        assert_eq!(reference::e4m3_encode(3.0 * 2f32.powi(-10)), 2);
    }

    #[test]
    fn exp2_is_close_to_f64() {
        let mut worst = 0f64;
        let mut x = -149.9f32;
        while x <= 0.0 {
            let got = reference::exp2(x) as f64;
            let want = (x as f64).exp2();
            if want > 1e-30 {
                worst = worst.max(((got - want) / want).abs());
            }
            x += 0.0137;
        }
        assert!(worst < 4e-7, "exp2 relative error {worst}");
        assert_eq!(reference::exp2(0.0), 1.0);
        assert_eq!(reference::exp2(f32::NEG_INFINITY), 0.0);
        assert_eq!(reference::exp2(-1.0), 0.5);
    }

    #[test]
    fn pow2_scale_rounds_up() {
        assert_eq!(reference::pow2_scale(448.0), 1.0);
        assert_eq!(reference::pow2_scale(449.0), 2.0);
        assert_eq!(reference::pow2_scale(0.0), 0.0);
        assert_eq!(reference::pow2_scale(224.0), 0.5);
        assert_eq!(reference::pow2_scale(1e-40), 2f32.powi(-126));
    }

    #[test]
    fn selection_ties_go_to_the_lowest_position() {
        let pos = TOPK + 9; // 2058 keys
        let mut keys = vec![reference::order_key(1.0); pos + 1];
        for k in keys.iter_mut().take(5) {
            *k = reference::order_key(0.5);
        }
        let sel = reference::select(&keys, pos);
        // 5 low keys at 0..5 lose; of the 2053 ties at 1.0 the lowest 2048 (5..2053) win
        assert_eq!(sel, (5..5 + TOPK as i32).collect::<Vec<_>>());
    }
}
