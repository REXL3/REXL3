//! The NemoChonk vision tower on the device: the pack's weights, one image at a time, and the rows the text model reads.
//!
//! The arithmetic is that of the engine's other towers: fp16 operands and weights, fp32 accumulation, an fp32 residual stream, softmax in fp32
//! with its weights rounded to fp16. For a patch vector `x` of 588 samples:
//!
//! ```text
//! x = norm(W_patch x)                                            norm(x, w) = x / sqrt(mean(x^2) + 1e-5) * w
//! 30 blocks:  x += w_o attention(rotary(q), rotary(k), v)        q, k, v from norm(x); 16 heads of 128, all patches of the image
//!             x += w_2 (silu(w_1 n) * w_3 n)                     n = norm(x)
//! rows:       w_out gelu_tanh(w_in W_merge [norm(x) of a cell's four patches])       rounded to bf16
//! ```
//!
//! Three things differ from the checkpoint's layout, all done once at load:
//! - `w_3` is held divided by 16 and `w_2` multiplied by 16. The gated product reaches 59,500 on synthetic images and fp16 ends at 65,504; divided, it
//!   stays under 15,500 for any image (the ceiling document has the bound). The division is exact except at the bottom of fp16, whose steps are 2^-24
//!   there: a weight of `w_3` under 1.2e-4 may lose bits (0.6% of all its weights do) and a gated product under 1e-3 is rounded in coarser steps, either
//!   by at most 4.8e-7, counted before the division. `w_2`'s own result (up to 329,000) is past fp16 and is added to the fp32 stream inside the GEMM,
//!   never stored in fp16.
//! - The merger's columns are in the order the patches lie in memory: `[patch of the cell][channel]` instead of `[channel][patch]`, so the four
//!   normed patches of a cell are the merger's input row as they are.
//! - The patch weight has 608 columns instead of 588, the pad zero, for the GEMM's aligned path.
//!
//! One image a call: its rows are a function of that image alone.
//! Ceiling: `docs/NEMOCHONK_VISION_CEILING.md`.

use super::config::PARAMS_FILE;
use super::inventory;
use crate::error::ModelError;
use crate::loadctx::{LoadCtx, LoadMode};
use crate::pack::Pack;
use gb_cuda::nck_geom::Geom;
use gb_cuda::nemotron_vit::{self as nv, Epi};
use gb_cuda::pixtral_vision::{self as pv, HIDDEN, INTER};
use gb_cuda::rt::Stream;
use gb_cuda::DevBuf;
use gb_cuda::{dsv4_vision as dv, glm_vision as gv, vision as vis};
use gb_exl3::f16::f64_to_f16;
use serde_json::Value;
use std::path::Path;
use std::sync::OnceLock;

/// Blocks of the tower.
pub const LAYERS: usize = 30;
/// Samples of a patch: 3 channels of 14 x 14.
pub const PATCH: usize = 3 * 14 * 14;
/// Patches of a cell (one row of the text model).
pub const CELL: usize = 4;
/// The most patches a side of an image has (1,540 pixels).
pub const MAX_SIDE: usize = 110;
/// Epsilon of every norm.
pub const EPS: f32 = 1e-5;

/// [`PATCH`] padded with zeros to a multiple of 32, which the GEMM's aligned path needs.
const PATCH_PAD: usize = 608;
/// `w_3` is held divided by this and `w_2` multiplied by it.
const SHIFT: f32 = 16.0;

/// How a tower is loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TowerOptions {
    /// The most 14-pixel patches one image may have: what the working memory is sized for.
    pub max_patches: usize,
    /// Memory the load must leave free.
    pub floor_bytes: u64,
}

fn refuse(what: String) -> ModelError {
    ModelError::Config(format!("the NemoChonk vision tower: {what}"))
}

/// The numbers of `params.json`'s `vision_encoder` this tower is written for: a different tower is refused by the name of the field.
pub fn check_config(params: &Value) -> Result<(), ModelError> {
    let v = params
        .get("vision_encoder")
        .filter(|v| !v.is_null())
        .ok_or_else(|| refuse(format!("{PARAMS_FILE} has no `vision_encoder`")))?;
    for (key, want) in [
        ("num_hidden_layers", LAYERS as f64),
        ("hidden_size", HIDDEN as f64),
        ("num_attention_heads", pv::HEADS as f64),
        ("intermediate_size", INTER as f64),
        ("num_channels", 3.0),
        ("patch_size", 14.0),
        ("spatial_merge_size", 2.0),
        ("max_image_size", (14 * MAX_SIDE) as f64),
        ("rope_theta", pv::ROPE_THETA),
    ] {
        if v.get(key).and_then(Value::as_f64) != Some(want) {
            return Err(refuse(format!("`vision_encoder/{key}` is {}, built for {want}", v.get(key).unwrap_or(&Value::Null))));
        }
    }
    for (key, want) in [
        ("mm_projector_id", Value::from("patch_merge")),
        ("add_pre_mm_projector_layer_norm", Value::from(true)),
        ("adapter_bias", Value::from(false)),
        ("projector_gelu_tanh_approximate", Value::from(true)),
    ] {
        if v.get(key) != Some(&want) {
            return Err(refuse(format!("`vision_encoder/{key}` is {}, built for {want}", v.get(key).unwrap_or(&Value::Null))));
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------------------------ memory

fn carve(bytes: usize) -> usize {
    bytes.next_multiple_of(gb_cuda::arena::ALIGN)
}

/// The device tensors of the weights in the order they are declared: bytes each. `width` is the text model's.
fn weight_items(width: usize) -> Vec<usize> {
    let norm = HIDDEN * 4;
    let mut v = vec![HIDDEN * PATCH_PAD * 2, norm];
    for _ in 0..LAYERS {
        v.extend([
            norm,
            3 * HIDDEN * HIDDEN * 2,
            HIDDEN * HIDDEN * 2,
            norm,
            INTER * HIDDEN * 2,
            INTER * HIDDEN * 2,
            HIDDEN * INTER * 2,
        ]);
    }
    v.extend([norm, HIDDEN * CELL * HIDDEN * 2, width * HIDDEN * 2, width * width * 2]);
    v
}

/// The parts of the working memory for images of up to `patches` patches: name and bytes. Each is used by several stages whose uses do not overlap.
fn scratch_items(width: usize, patches: usize) -> [(&'static str, usize); 4] {
    let rows = patches.div_ceil(CELL);
    [
        // the fp32 residual stream; after the blocks the adapter's fp32 rows
        ("stream", (patches * HIDDEN * 4).max(rows * width * 4)),
        // the normed fp16 input of the next GEMM
        ("normed", patches * HIDDEN * 2),
        // the padded patches; in a block q | k | v and the attention's output, then the feed-forward's gated product; after the blocks the merger's
        // output and the adapter's hidden rows
        (
            "work",
            [patches * PATCH_PAD, patches * 4 * HIDDEN, patches * INTER, rows * (HIDDEN + width)].into_iter().max().unwrap() * 2,
        ),
        // cosines and sines of the rotary by row or column
        ("turn", MAX_SIDE * pv::PAIRS * 8),
    ]
}

/// The bytes of the tower's weights on the device, for the memory plan: what [`ImageTower::load`] allocates for them.
pub fn weight_region_bytes(geom: &Geom) -> Result<u64, ModelError> {
    Ok(weight_items(geom.dim).into_iter().map(carve).sum::<usize>() as u64)
}

/// The bytes of the tower's working memory for images of up to `max_patches` patches, for the memory plan.
pub fn scratch_bytes(geom: &Geom, max_patches: usize) -> Result<u64, ModelError> {
    if max_patches < CELL || max_patches % CELL != 0 {
        return Err(refuse(format!("working memory for {max_patches} patches: a positive multiple of {CELL} is needed")));
    }
    Ok(scratch_items(geom.dim, max_patches).into_iter().map(|(_, b)| carve(b)).sum::<usize>() as u64)
}

// ------------------------------------------------------------------------------------------------------------------ weights

/// Every bf16 value times `scale`, rounded once to fp16 bits. A value fp16 cannot hold becomes infinite.
fn half_table(scale: f32) -> Vec<u16> {
    (0..=u16::MAX).map(|b| f64_to_f16(f32::from_bits((b as u32) << 16) as f64 * scale as f64)).collect()
}

/// bf16 weights as fp16 bits, times `scale` (1, 1/16 or 16); a value that is not finite in fp16 refuses the tensor.
fn halves(name: &str, src: &[u16], scale: f32) -> Result<Vec<u16>, ModelError> {
    static TABLES: [OnceLock<Vec<u16>>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    let at = [1.0, 1.0 / SHIFT, SHIFT].iter().position(|&s| s == scale).expect("one of the three scales");
    let table: &[u16] = TABLES[at].get_or_init(|| half_table(scale));
    let mut bad = false;
    let out = src
        .iter()
        .map(|&b| {
            let h = table[b as usize];
            bad |= h & 0x7c00 == 0x7c00;
            h
        })
        .collect();
    if bad {
        return Err(refuse(format!("{name}: a weight times {scale} is not finite in fp16")));
    }
    Ok(out)
}

/// `[n, k]` in rows of `pad` columns, the added ones zero.
fn padded(v: &[u16], k: usize, pad: usize) -> Vec<u16> {
    let mut out = vec![0u16; v.len() / k * pad];
    for (d, s) in out.chunks_exact_mut(pad).zip(v.chunks_exact(k)) {
        d[..k].copy_from_slice(s);
    }
    out
}

/// The merger's weight `[HIDDEN, 4 * HIDDEN]` with column `4c + j` of the checkpoint (channel `c` of the cell's patch `j`) at `order[j] * HIDDEN + c`.
fn merger_columns(v: &[u16], order: [usize; CELL]) -> Vec<u16> {
    let mut out = vec![0u16; v.len()];
    for (d, s) in out.chunks_exact_mut(CELL * HIDDEN).zip(v.chunks_exact(CELL * HIDDEN)) {
        for (c, four) in s.chunks_exact(CELL).enumerate() {
            for (j, &x) in four.iter().enumerate() {
                d[order[j] * HIDDEN + c] = x;
            }
        }
    }
    out
}

fn bytes_of(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Block {
    attention_norm: DevBuf,
    /// `wq | wk | wv` stacked, `[3 * HIDDEN, HIDDEN]`.
    qkv: DevBuf,
    wo: DevBuf,
    ffn_norm: DevBuf,
    w1: DevBuf,
    /// Divided by [`SHIFT`].
    w3: DevBuf,
    /// Times [`SHIFT`].
    w2: DevBuf,
}

struct Weights {
    patch: DevBuf,
    ln_pre: DevBuf,
    blocks: Vec<Block>,
    projector_norm: DevBuf,
    merger: DevBuf,
    w_in: DevBuf,
    w_out: DevBuf,
}

/// Declares the tower's weights in the order of [`weight_items`] and reads them.
fn load_weights(pack: &Pack, width: usize, region: usize) -> Result<Weights, ModelError> {
    let mut ctx = LoadCtx::from_env_with_block(region);
    fn dense<'p>(
        ctx: &mut LoadCtx<'p>,
        pack: &'p Pack,
        names: Vec<String>,
        shape: Vec<usize>,
        scale: f32,
    ) -> Result<DevBuf, ModelError> {
        let bytes = names.len() * shape.iter().product::<usize>() * 2;
        ctx.computed(bytes, move || {
            let mut out = Vec::with_capacity(bytes);
            for name in &names {
                out.extend(bytes_of(&halves(name, &pack.bf16(name, &shape)?, scale)?));
            }
            Ok(out)
        })
    }
    let patch = {
        let name = "vision_encoder.patch_conv.weight";
        ctx.computed(HIDDEN * PATCH_PAD * 2, move || {
            Ok(bytes_of(&padded(&halves(name, &pack.bf16(name, &[HIDDEN, 3, 14, 14])?, 1.0)?, PATCH, PATCH_PAD)))
        })?
    };
    let ln_pre = ctx.f32_from_bf16(pack, "vision_encoder.ln_pre.weight", &[HIDDEN], false)?;
    let mut blocks = Vec::with_capacity(LAYERS);
    for l in 0..LAYERS {
        let at = |s: &str| format!("vision_encoder.transformer.layers.{l}.{s}.weight");
        let square = vec![HIDDEN, HIDDEN];
        blocks.push(Block {
            attention_norm: ctx.f32_from_bf16(pack, &at("attention_norm"), &[HIDDEN], false)?,
            qkv: dense(&mut ctx, pack, ["wq", "wk", "wv"].map(|w| at(&format!("attention.{w}"))).to_vec(), square.clone(), 1.0)?,
            wo: dense(&mut ctx, pack, vec![at("attention.wo")], square, 1.0)?,
            ffn_norm: ctx.f32_from_bf16(pack, &at("ffn_norm"), &[HIDDEN], false)?,
            w1: dense(&mut ctx, pack, vec![at("feed_forward.w1")], vec![INTER, HIDDEN], 1.0)?,
            w3: dense(&mut ctx, pack, vec![at("feed_forward.w3")], vec![INTER, HIDDEN], 1.0 / SHIFT)?,
            w2: dense(&mut ctx, pack, vec![at("feed_forward.w2")], vec![HIDDEN, INTER], SHIFT)?,
        });
    }
    let projector_norm = ctx.f32_from_bf16(pack, "pre_mm_projector_norm.weight", &[HIDDEN], false)?;
    let merger = ctx.computed(HIDDEN * CELL * HIDDEN * 2, move || Ok(bytes_of(&merger_weight(pack, Mutant::None)?)))?;
    let w_in = dense(&mut ctx, pack, vec!["vision_language_adapter.w_in.weight".into()], vec![width, HIDDEN], 1.0)?;
    let w_out = dense(&mut ctx, pack, vec!["vision_language_adapter.w_out.weight".into()], vec![width, width], 1.0)?;
    let (_, reserved, _) = ctx.arena_stats();
    if ctx.mode() == LoadMode::Pipeline && reserved != region as u64 {
        return Err(refuse(format!("the weights took {reserved} bytes and the plan has {region}")));
    }
    ctx.finish()?;
    Ok(Weights { patch, ln_pre, blocks, projector_norm, merger, w_in, w_out })
}

fn merger_weight(pack: &Pack, m: Mutant) -> Result<Vec<u16>, ModelError> {
    let name = "patch_merger.merging_layer.weight";
    let v = halves(name, &pack.bf16(name, &[HIDDEN, CELL * HIDDEN])?, 1.0)?;
    Ok(match m {
        // the checkpoint's order read as if it were already patch by patch
        Mutant::MergePatchByPatch => v,
        Mutant::MergeTransposed => merger_columns(&v, [0, 2, 1, 3]),
        _ => merger_columns(&v, [0, 1, 2, 3]),
    })
}

// ------------------------------------------------------------------------------------------------------------------ the tower

/// A deliberate mistake, to show that a test notices it. Never set in serving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutant {
    None,
    /// The norms' epsilon 1e-3 instead of 1e-5.
    Eps1e3,
    /// The rotary's columns turned with the rows' frequencies.
    OneFrequencySet,
    /// No rotary.
    NoRotary,
    /// The upper right and the lower left patch of a cell exchanged at the merger.
    MergeTransposed,
    /// The merger's columns read as `[patch][channel]`, which the checkpoint does not have.
    MergePatchByPatch,
}

/// The parts of an encode, as the paper ceiling lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// The upload and the patch linear.
    Patches,
    Norm,
    Qkv,
    Rotary,
    Attention,
    /// The attention's output linear, added to the stream.
    Wo,
    /// `silu(w_1 n) * w_3 n`, both linears included.
    Gated,
    /// The feed-forward's last linear, added to the stream.
    W2,
    /// The projector norm and the merger.
    Merger,
    /// The adapter and the rounding of its rows to bf16.
    Adapter,
}

/// What a stage has just written, for an observer: its work may still be running on the stream.
pub struct Seen<'a> {
    pub stage: Stage,
    pub layer: usize,
    pub out: &'a DevBuf,
    /// Values written from the start of `out`: fp32 when `wide`, else fp16.
    pub values: usize,
    pub wide: bool,
}

type See<'a> = dyn FnMut(Seen<'_>) + 'a;

/// The tower with its working memory, both allocated by [`ImageTower::load`].
pub struct ImageTower {
    w: Weights,
    stream: DevBuf,
    normed: DevBuf,
    work: DevBuf,
    turn: DevBuf,
    /// Width of the text model.
    width: usize,
    max_patches: usize,
    eps: f32,
    weight_bytes: u64,
    scratch_bytes: u64,
}

impl ImageTower {
    /// Loads the tower, the patch merger and the adapter of the pack in `dir`.
    pub fn load(pack: &Pack, dir: &Path, geom: &Geom, o: &TowerOptions) -> Result<Self, ModelError> {
        let file = dir.join(PARAMS_FILE);
        let text = std::fs::read_to_string(&file).map_err(|e| refuse(format!("{}: {e}", file.display())))?;
        check_config(&serde_json::from_str(&text).map_err(|e| refuse(format!("{}: {e}", file.display())))?)?;
        inventory::check_vision(&pack.ck, geom.dim).map_err(refuse)?;
        let (weight_bytes, scratch) = (weight_region_bytes(geom)?, scratch_bytes(geom, o.max_patches)?);
        if let Some(free) = crate::serve::mem_available() {
            if free < weight_bytes + scratch + o.floor_bytes {
                return Err(refuse(format!(
                    "{free} bytes are free; its weights take {weight_bytes}, its working memory {scratch}, and {} must stay free",
                    o.floor_bytes
                )));
            }
        }
        let w = load_weights(pack, geom.dim, weight_bytes as usize)?;
        let region = DevBuf::zeroed_view(scratch as usize)?;
        let mut at = 0;
        let [stream, normed, work, turn] = scratch_items(geom.dim, o.max_patches).map(|(_, bytes)| {
            let part = region.subview(at, bytes);
            at += carve(bytes);
            part
        });
        let mut tower = Self {
            w,
            stream,
            normed,
            work,
            turn,
            width: geom.dim,
            max_patches: o.max_patches,
            eps: EPS,
            weight_bytes,
            scratch_bytes: scratch,
        };
        tower.turn.upload(&pv::turn_table(MAX_SIDE))?;
        Ok(tower)
    }

    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    pub fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }

    /// One image. `patches`: the fp16 bits of its `[P, 588]` patches, the four patches of a 28-pixel cell together; `grid`: its rows and columns
    /// of cells. Writes `rows * cols` rows of the text model's width in bf16 to `out`, the cells in reading order. Returns with the work queued on
    /// `st`, the upload included: `patches` must stay untouched until the stream, or an event recorded on it after this call, has completed.
    pub fn encode(&mut self, patches: &[u16], grid: (usize, usize), out: &mut DevBuf, st: &Stream) -> Result<(), ModelError> {
        self.encode_observed(patches, grid, out, st, &mut |_| ())
    }

    /// [`ImageTower::encode`], with `see` called after every stage (times by stage, observed magnitudes).
    pub fn encode_observed(
        &mut self,
        patches: &[u16],
        grid: (usize, usize),
        out: &mut DevBuf,
        st: &Stream,
        see: &mut See<'_>,
    ) -> Result<(), ModelError> {
        let cells = self.cells(grid)?;
        if patches.len() != cells * CELL * PATCH {
            return Err(refuse(format!("{} samples for {grid:?} cells of {CELL} patches of {PATCH}", patches.len())));
        }
        if out.bytes() < cells * self.width * 2 {
            return Err(refuse(format!("{} bytes for {cells} rows of {}", out.bytes(), self.width)));
        }
        self.embed(patches, st, see)?;
        for l in 0..LAYERS {
            self.block(l, grid, st, see)?;
        }
        self.merge(cells, st, see)?;
        self.adapt(cells, st, see)?;
        nv::f32_to_bf16_at(&self.stream, 0, out, 0, cells * self.width, st)?;
        see(Seen { stage: Stage::Adapter, layer: LAYERS, out: &self.stream, values: cells * self.width, wide: true });
        Ok(())
    }

    /// The cells of `grid`, refused when the image is not one this tower was sized for.
    fn cells(&self, (rows, cols): (usize, usize)) -> Result<usize, ModelError> {
        if rows == 0 || cols == 0 || 2 * rows > MAX_SIDE || 2 * cols > MAX_SIDE || rows * cols * CELL > self.max_patches {
            return Err(refuse(format!(
                "an image of {rows} x {cols} cells: a side has 1 to {} and the working memory is for {} patches",
                MAX_SIDE / 2,
                self.max_patches
            )));
        }
        Ok(rows * cols)
    }

    /// `x = norm(W_patch patch)`, the start of the stream.
    fn embed(&mut self, patches: &[u16], st: &Stream, see: &mut See<'_>) -> Result<(), ModelError> {
        let n = patches.len() / PATCH;
        // the pad columns hold what the last image left there, which may be anything: a zero weight does not cancel an infinity
        self.work.memset_range_async(0, n * PATCH_PAD * 2, 0, st)?;
        gv::upload_rows(&mut self.work, PATCH_PAD * 2, patches, PATCH * 2, PATCH * 2, n, st)?;
        nv::gemm(Epi::StoreF32, &self.work, &self.w.patch, None, &mut self.stream, 0, n, HIDDEN, PATCH_PAD, HIDDEN, st)?;
        see(Seen { stage: Stage::Patches, layer: 0, out: &self.stream, values: n * HIDDEN, wide: true });
        dv::rmsnorm(&self.stream, &self.w.ln_pre, &mut self.normed, n, HIDDEN, self.eps, st)?;
        gb_cuda::nemotron_glue::widen_f16_f32(&self.normed, n * HIDDEN, &mut self.stream, st)?;
        see(Seen { stage: Stage::Norm, layer: 0, out: &self.stream, values: n * HIDDEN, wide: true });
        Ok(())
    }

    /// Block `l` on the stream.
    fn block(&mut self, l: usize, grid: (usize, usize), st: &Stream, see: &mut See<'_>) -> Result<(), ModelError> {
        let n = grid.0 * grid.1 * CELL;
        let b = &self.w.blocks[l];
        dv::rmsnorm(&self.stream, &b.attention_norm, &mut self.normed, n, HIDDEN, self.eps, st)?;
        see(Seen { stage: Stage::Norm, layer: l, out: &self.normed, values: n * HIDDEN, wide: false });
        let mut qkv = self.work.subview(0, n * 3 * HIDDEN * 2);
        let mut mixed = self.work.subview(n * 3 * HIDDEN * 2, n * HIDDEN * 2);
        nv::gemm(Epi::BiasF16, &self.normed, &b.qkv, None, &mut qkv, 0, n, 3 * HIDDEN, HIDDEN, 3 * HIDDEN, st)?;
        see(Seen { stage: Stage::Qkv, layer: l, out: &qkv, values: n * 3 * HIDDEN, wide: false });
        pv::rope(&mut qkv, &self.turn, 2 * grid.0, 2 * grid.1, st)?;
        see(Seen { stage: Stage::Rotary, layer: l, out: &qkv, values: n * 2 * HIDDEN, wide: false });
        pv::attention(&qkv, &mut mixed, n, st)?;
        see(Seen { stage: Stage::Attention, layer: l, out: &mixed, values: n * HIDDEN, wide: false });
        nv::gemm(Epi::BiasAddF32, &mixed, &b.wo, None, &mut self.stream, 0, n, HIDDEN, HIDDEN, HIDDEN, st)?;
        see(Seen { stage: Stage::Wo, layer: l, out: &self.stream, values: n * HIDDEN, wide: true });

        dv::rmsnorm(&self.stream, &b.ffn_norm, &mut self.normed, n, HIDDEN, self.eps, st)?;
        see(Seen { stage: Stage::Norm, layer: l, out: &self.normed, values: n * HIDDEN, wide: false });
        pv::gated(&self.normed, &b.w1, &b.w3, &mut self.work, n, st)?;
        see(Seen { stage: Stage::Gated, layer: l, out: &self.work, values: n * INTER, wide: false });
        nv::gemm(Epi::BiasAddF32, &self.work, &b.w2, None, &mut self.stream, 0, n, HIDDEN, INTER, HIDDEN, st)?;
        see(Seen { stage: Stage::W2, layer: l, out: &self.stream, values: n * HIDDEN, wide: true });
        Ok(())
    }

    /// The stream's `[4 * cells, HIDDEN]` to the merger's `[cells, HIDDEN]` at the start of the work region.
    fn merge(&mut self, cells: usize, st: &Stream, see: &mut See<'_>) -> Result<(), ModelError> {
        dv::rmsnorm(&self.stream, &self.w.projector_norm, &mut self.normed, cells * CELL, HIDDEN, self.eps, st)?;
        nv::gemm(Epi::BiasF16, &self.normed, &self.w.merger, None, &mut self.work, 0, cells, HIDDEN, CELL * HIDDEN, HIDDEN, st)?;
        see(Seen { stage: Stage::Merger, layer: LAYERS, out: &self.work, values: cells * HIDDEN, wide: false });
        Ok(())
    }

    /// The merger's output to the adapter's fp32 rows `[cells, width]` in the stream's buffer.
    fn adapt(&mut self, cells: usize, st: &Stream, see: &mut See<'_>) -> Result<(), ModelError> {
        let width = self.width;
        let merged = self.work.subview(0, cells * HIDDEN * 2);
        let mut hidden = self.work.subview(cells * HIDDEN * 2, cells * width * 2);
        nv::gemm(Epi::BiasF16, &merged, &self.w.w_in, None, &mut hidden, 0, cells, width, HIDDEN, width, st)?;
        see(Seen { stage: Stage::Adapter, layer: LAYERS, out: &hidden, values: cells * width, wide: false });
        vis::gelu_tanh(&mut hidden, cells * width, st)?;
        nv::gemm(Epi::StoreF32, &hidden, &self.w.w_out, None, &mut self.stream, 0, cells, width, width, width, st)?;
        Ok(())
    }
}

/// Entries for the comparison with a reference, which feeds the tower at a chosen point and reads fp32.
impl ImageTower {
    /// Makes (or, with [`Mutant::None`], undoes) a deliberate mistake.
    #[doc(hidden)]
    pub fn set_mutant(&mut self, pack: &Pack, m: Mutant) -> Result<(), ModelError> {
        self.eps = if m == Mutant::Eps1e3 { 1e-3 } else { EPS };
        let mut turn = pv::turn_table(MAX_SIDE);
        for at in turn.chunks_exact_mut(2 * pv::PAIRS) {
            match m {
                Mutant::OneFrequencySet => at.copy_within(..pv::PAIRS, pv::PAIRS),
                Mutant::NoRotary => at.chunks_exact_mut(2).for_each(|cs| cs.copy_from_slice(&[1.0, 0.0])),
                _ => {}
            }
        }
        self.turn.upload(&turn)?;
        self.w.merger.upload(&merger_weight(pack, m)?)?;
        Ok(())
    }

    /// Fills the working memory with bits that are no number, in fp16 and in fp32.
    #[doc(hidden)]
    pub fn poison(&mut self, st: &Stream) -> Result<(), ModelError> {
        for part in [&mut self.stream, &mut self.normed, &mut self.work] {
            part.memset_async(0xff, st)?;
        }
        Ok(())
    }

    fn feed(&mut self, state: &[f32], grid: (usize, usize)) -> Result<usize, ModelError> {
        let cells = self.cells(grid)?;
        assert_eq!(state.len(), cells * CELL * HIDDEN, "the stream of {grid:?} cells");
        self.stream.upload(state)?;
        Ok(cells)
    }

    fn read(&self, values: usize, st: &Stream) -> Result<Vec<f32>, ModelError> {
        st.sync()?;
        let mut v = vec![0f32; values];
        self.stream.download(&mut v)?;
        Ok(v)
    }

    /// The stream after the patch linear and the first norm.
    #[doc(hidden)]
    pub fn embedded(&mut self, patches: &[u16], st: &Stream) -> Result<Vec<f32>, ModelError> {
        self.embed(patches, st, &mut |_| ())?;
        self.read(patches.len() / PATCH * HIDDEN, st)
    }

    /// The stream after block `l` when it is `state` before it.
    #[doc(hidden)]
    pub fn block_from(&mut self, l: usize, state: &[f32], grid: (usize, usize), st: &Stream) -> Result<Vec<f32>, ModelError> {
        self.feed(state, grid)?;
        self.block(l, grid, st, &mut |_| ())?;
        self.read(state.len(), st)
    }

    /// The rows before their rounding to bf16, from the stream after the last block.
    #[doc(hidden)]
    pub fn rows_from_state(&mut self, state: &[f32], grid: (usize, usize), st: &Stream) -> Result<Vec<f32>, ModelError> {
        let cells = self.feed(state, grid)?;
        self.merge(cells, st, &mut |_| ())?;
        self.adapt(cells, st, &mut |_| ())?;
        self.read(cells * self.width, st)
    }

    /// The rows before their rounding to bf16, from the merger's output.
    #[doc(hidden)]
    pub fn rows_from_merged(&mut self, merged: &[f32], st: &Stream) -> Result<Vec<f32>, ModelError> {
        let cells = merged.len() / HIDDEN;
        self.work.upload(&merged.iter().map(|&x| f64_to_f16(x as f64)).collect::<Vec<u16>>())?;
        self.adapt(cells, st, &mut |_| ())?;
        self.read(cells * self.width, st)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(name: &str) -> Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/nemochonk").join(name);
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    #[test]
    fn both_models_have_the_tower_this_one_is_written_for() {
        for name in ["params.json", "params_flash.json"] {
            check_config(&params(name)).unwrap();
        }
        let good = params("params.json");
        for (key, value) in [
            ("num_attention_heads", Value::from(8)),
            ("rope_theta", Value::from(100.0)),
            ("max_image_size", Value::from(1036)),
            ("adapter_bias", Value::from(true)),
            ("projector_gelu_tanh_approximate", Value::from(false)),
            ("add_pre_mm_projector_layer_norm", Value::Null),
        ] {
            let mut p = good.clone();
            p["vision_encoder"][key] = value;
            let e = check_config(&p).unwrap_err().to_string();
            assert!(e.contains(&format!("vision_encoder/{key}`")), "{key}: {e}");
        }
        let mut p = good;
        p["vision_encoder"] = Value::Null;
        assert!(check_config(&p).is_err());
    }

    #[test]
    fn the_plan_of_the_memory() {
        // 276 tensors' values: 1,669,615,616 for Nano, in fp16; the 62 norms in fp32 (4,096 bytes more each) and the 20 pad columns of the patch weight
        let nano = 1_669_615_616 * 2 + 62 * 4096 + 2048 * 20 * 2;
        assert_eq!(weight_region_bytes(&Geom::NANO).unwrap(), nano);
        // Flash: wider only in the adapter's two weights
        let more = (5632 - 3072) * 2048 + 5632 * 5632 - 3072 * 3072;
        assert_eq!(weight_region_bytes(&Geom::FLASH).unwrap(), nano + more * 2);
        for g in [Geom::NANO, Geom::FLASH] {
            // 28,672 bytes a patch and the rotary's table
            assert_eq!(scratch_bytes(&g, 12_100).unwrap(), 28_672 * 12_100 + 110 * 64 * 8);
            for bad in [0, 2, 1023] {
                assert!(scratch_bytes(&g, bad).is_err());
            }
        }
    }

    #[test]
    fn the_merger_reads_the_patches_as_they_lie() {
        // the checkpoint's column 4c + j is channel c of patch j: after the move it is column 2048 j + c
        let row: Vec<u16> = (0..8192).collect();
        let v = [row.clone(), row.iter().map(|x| x + 10_000).collect()].concat();
        let m = merger_columns(&v, [0, 1, 2, 3]);
        for (c, j) in [(0, 0), (0, 3), (1, 1), (2047, 2), (777, 3)] {
            assert_eq!(m[2048 * j + c], (4 * c + j) as u16);
            assert_eq!(m[8192 + 2048 * j + c], (10_000 + 4 * c + j) as u16);
        }
        let swapped = merger_columns(&v, [0, 2, 1, 3]);
        assert_eq!((swapped[2048], swapped[4096]), (2, 1));
    }

    #[test]
    fn weights_are_scaled_by_a_power_of_two_and_refused_past_fp16() {
        let bf = |x: f32| (x.to_bits() >> 16) as u16;
        let f = |h: u16| gb_exl3::f16::f16_to_f64(h) as f32;
        let v = [0.75f32, -3.0625, 0.0, 1.0 / 1024.0].map(bf);
        for scale in [1.0, 1.0 / SHIFT, SHIFT] {
            let h = halves("w", &v, scale).unwrap();
            assert_eq!(h.iter().map(|&h| f(h) / scale).collect::<Vec<_>>(), v.map(|b| f32::from_bits((b as u32) << 16)));
        }
        assert!(halves("w", &[bf(5000.0)], 1.0).is_ok());
        let e = halves("w", &[bf(5000.0)], SHIFT).unwrap_err().to_string();
        assert!(e.contains("not finite"), "{e}");
        assert!(halves("w", &[bf(f32::NAN)], 1.0).is_err());
    }

    #[test]
    fn padding_adds_zero_columns() {
        assert_eq!(padded(&[1, 2, 3, 4], 2, 3), [1, 2, 0, 3, 4, 0]);
    }
}
