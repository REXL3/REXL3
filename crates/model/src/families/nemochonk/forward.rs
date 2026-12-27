//! The NemoChonk trunk forward: embedding, the blocks in order, the final read and the head.
//!
//! One block, on the three streams of every row (the model's own order):
//!
//! 1. read A (the mixer's input) and, in an MoE block, read B (the shortcut), both from the streams as they are before the
//!    mixer writes;
//! 2. the mixer on read A; its output is written with the mixer's connection;
//! 3. read C (the feed-forward's input) from the streams after that write, FP8-rounded;
//! 4. dense block: the MLP on read C. MoE block: the router and the routed experts on read B, the shared expert on read C;
//!    the two outputs are written together with the feed-forward's connection.
//!
//! **One path for every row count.** [`Forward::advance`] takes up to [`MAX_ROWS`] consecutive rows of one or more
//! sequences and advances their state: the Gated DeltaProduct recurrence, the attention caches and the position. Every
//! kernel under it gives a row the bits of that row's own inputs and of the state before it, so a prompt cut into calls
//! anywhere, one row a call included, gives the same bits. A longer prefill chunk is a loop of calls; faster chunk kernels
//! are later work.
//!
//! **The attention cache here is the simplest one that is correct:** every slot owns `window / 256` pages of every
//! sparse-attention layer from the start (660 bytes a token a layer), through one identity block table. The served
//! engine's shared page pool takes its place when the forward moves under the scheduler. A row reads positions up to its
//! own only, so a slot is reset by setting its position to zero.
//!
//! **What is not here yet.** Speculative windows (verify, then commit or roll back) use the recurrence's window and commit
//! launches and are added with the drafter. CUDA graph replay wraps `advance` once a boot exists. The q, k and v
//! projections of a Gated DeltaProduct mixer are stacked into the recurrence's input with three strided copies a layer; the
//! recurrence's prep reading the three outputs directly removes them.

use super::config::{BiasSpace, DsaShape, FfnKind, MixerKind, NemoChonkConfig, STREAMS};
use super::split::{Columns, Gather, Linear, OneRank, Path, Routed, Share};
use super::vision_serve::{ImagePart, ImageRows};
use super::weights::{
    BlockWeights, DsaWeights, FfnWeights, GdpWeights, MixerWeights, MoeWeights, NemoChonkWeights, ReadWeights, WriteWeights,
};
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::gdn::{Batch, BatchBuf};
use gb_cuda::gdp::Gdp;
use gb_cuda::moe_owned::ExpertOwnership;
use gb_cuda::nck_dsa::{self, AttnTile, AttnWorkspace, BlockTable, IndexWorkspace, KvRows, Rows};
use gb_cuda::nck_geom::Geom;
use gb_cuda::nmc_ffn::{self, ActIn, ActMode};
use gb_cuda::nmc_moe::{Experts, Scratch};
use gb_cuda::rt::{CudaError, DevBuf, HostStage, Stream};
use gb_cuda::{gdp, mla_gated, wres};
use std::sync::Arc;

/// Rows of a decode, verify or drafter call, and of a call that keeps every row's logits: the row limit of the EXL3 decode
/// linear and of the attention kernels.
pub const MAX_ROWS: usize = 128;
/// The most rows a prompt call ([`Forward::advance_with`] keeping the last row's logits or none) takes: the routed experts'
/// bound (`gb_cuda::nmc_moe::MAX_ROWS`) and the recurrence's prefill bound (`gb_cuda::gdn::PREFILL_MAX_ROWS`).
pub const PREFILL_MAX_ROWS: usize = 4096;

/// Which rows of a call the head runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    /// Every row, row `r`'s logits at row `r` of [`Forward::logits`]; at most [`MAX_ROWS`] rows.
    All,
    /// The last row only, its logits at row 0 (a prompt call's last slice).
    Last,
    /// None (a prompt call's slices before its last).
    Skip,
}
/// The LayerNorm epsilon of the indexer (`dsa.norm_eps`; the configuration refuses a pack with another value).
pub(super) const DSA_NORM_EPS: f32 = 1e-6;
/// Width of the attention's one key and value head.
pub(super) const DSA_KV: usize = nck_dsa::HD;

/// Width of the indexer's queries.
pub(super) fn index_q(d: &DsaShape) -> usize {
    d.index_heads * d.index_dim
}

#[derive(Debug)]
pub enum ForwardError {
    Cuda(CudaError),
    /// The weights or the call do not fit the configuration.
    Shape(String),
}

impl std::fmt::Display for ForwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ForwardError::Cuda(e) => write!(f, "nemochonk forward: CUDA error {}", e.0),
            ForwardError::Shape(why) => write!(f, "nemochonk forward: {why}"),
        }
    }
}

impl std::error::Error for ForwardError {}

impl From<CudaError> for ForwardError {
    fn from(e: CudaError) -> Self {
        ForwardError::Cuda(e)
    }
}

pub(super) type R<T> = Result<T, ForwardError>;

pub(super) fn shape<T>(why: String) -> R<T> {
    Err(ForwardError::Shape(why))
}

/// The wide-residual factors of a write, computed once from the logits.
#[derive(Clone, Copy)]
struct WriteFactor {
    gain: [f32; STREAMS],
    retention: [f32; STREAMS],
}

fn read_factor(r: &ReadWeights) -> [f32; STREAMS] {
    wres::Factors::read(r.logit)
}

fn write_factor(w: &WriteWeights, max_forget: f32) -> WriteFactor {
    WriteFactor { gain: wres::Factors::gain(w.write_logit), retention: wres::Factors::retention(w.retention_logit, max_forget) }
}

/// What the forward holds for one sparse-attention layer: its cache pages and the indexer's query weight as the model
/// computes with it.
pub(super) struct DsaState {
    /// `[slots * blocks]` pages (or the pool's, `super::pool`) of [`nck_dsa::KV_PAGE_BYTES`] and of [`nck_dsa::IK_PAGE_BYTES`].
    pub(super) kv_pages: DevBuf,
    pub(super) ik_pages: DevBuf,
    /// BF16 `[index heads * 128][dim]`: a block-scaled weight as served ([`served_wq_b`]); `None` when the pack's own tensor is
    /// what the model computes with.
    wq_b: Option<DevBuf>,
}

/// Per-block state the forward owns.
pub(super) struct BlockState {
    read: [f32; STREAMS],
    write: WriteFactor,
    /// Gated DeltaProduct: fp32 `[slots][heads][64][128]` and BF16 `[slots][3][conv width]`, this rank's heads.
    pub(super) gdp_pools: Option<(DevBuf, DevBuf)>,
    pub(super) dsa: Option<DsaState>,
    ffn_read: Option<[f32; STREAMS]>,
    ffn_write: Option<WriteFactor>,
    shortcut: Option<[f32; STREAMS]>,
    experts: Option<Experts>,
}

/// Buffers of one call, sized for the forward's call rows ([`Forward::call_rows`]); the logits hold [`MAX_ROWS`] rows.
pub(super) struct Work {
    pub(super) x: DevBuf,
    pub(super) streams: DevBuf,
    pub(super) read_a: DevBuf,
    pub(super) read_b: DevBuf,
    pub(super) read_c: DevBuf,
    pub(super) update: DevBuf,
    pub(super) extra: DevBuf,
    // Gated DeltaProduct
    pub(super) q: DevBuf,
    pub(super) k: DevBuf,
    pub(super) v: DevBuf,
    pub(super) qkv: DevBuf,
    pub(super) decay: DevBuf,
    pub(super) beta: DevBuf,
    pub(super) gate: DevBuf,
    pub(super) o: DevBuf,
    pub(super) y: DevBuf,
    pub(super) gdp_ws: DevBuf,
    // sparse attention
    pub(super) xq: DevBuf,
    pub(super) aq: DevBuf,
    pub(super) ak: DevBuf,
    pub(super) av: DevBuf,
    pub(super) ao: DevBuf,
    pub(super) iq_in: DevBuf,
    pub(super) iq: DevBuf,
    pub(super) ik: DevBuf,
    pub(super) iw: DevBuf,
    pub(super) q8: DevBuf,
    pub(super) wq: DevBuf,
    pub(super) idx: DevBuf,
    pub(super) count: DevBuf,
    // feed-forwards
    pub(super) hidden: DevBuf,
    pub(super) hidden_act: DevBuf,
    pub(super) logits: DevBuf,
    pub(super) pick: DevBuf,
    pub(super) weights: DevBuf,
    pub(super) z: DevBuf,
    pub(super) expert_y: DevBuf,
    pub(super) zn: DevBuf,
    // every linear's workspace
    pub(super) lin_ws: DevBuf,
    /// fp32 `[rows][index heads * 128]`: a BF16 linear's sums before they are rounded.
    pub(super) lin_f32: DevBuf,
}

/// The attention's shared pieces: one table for every layer's pages, and the two workspaces.
pub(super) struct DsaShared {
    pub(super) table: BlockTable,
    index_ws: IndexWorkspace,
    attn_ws: AttnWorkspace,
}

pub struct Forward<'w> {
    pub(super) cfg: NemoChonkConfig,
    /// What this rank holds, and its exchanges with its peers (none on one node).
    pub(super) share: Share,
    gather: Arc<dyn Gather>,
    pub(super) w: &'w NemoChonkWeights,
    pub(super) slots: usize,
    pub(super) window: usize,
    /// Rows each slot has taken.
    pub(super) pos: Vec<usize>,
    pub(super) blocks: Vec<BlockState>,
    final_read: [f32; STREAMS],
    pub(super) work: Work,
    pub(super) expert_scratch: Option<Scratch>,
    /// The experts' scratch for calls of more than [`MAX_ROWS`] rows, when the forward takes them. It is kept apart from
    /// `expert_scratch` because the expert kernels size their grids from the scratch's capacity, so a decode or verify step
    /// on a prompt-sized scratch would launch grids for thousands of rows.
    prompt_expert_scratch: Option<Scratch>,
    pub(super) dsa: Option<DsaShared>,
    /// The attention pages as one pool every slot and the prefix cache take from (`super::pool`); `None`: each slot owns its window's pages.
    pub(super) pool: Option<super::pool::PagePool>,
    pub(super) vocab: usize,
    /// The most rows a call takes ([`MAX_ROWS`] to [`PREFILL_MAX_ROWS`]): the call buffers are sized for it.
    call_rows: usize,
    /// When set, every [`Forward::advance`] appends its intermediate values here (see [`Forward::probe`]).
    probe: Option<Vec<(String, Vec<f32>)>>,
    /// The last call's row arrays on the device. The call's kernels read them after `advance` has returned, so they live
    /// here until the next call has waited for the stream.
    pub(super) held: Option<(BatchBuf, Vec<Rows>)>,
    /// With the probe on, also keep the values inside a Gated DeltaProduct mixer (`b<i>.gdp_*`).
    probe_inner: bool,
    /// A verify window's state between [`Forward::verify`] and [`Forward::commit`] (`super::verify`).
    pub(super) spec: Option<super::verify::SpecState>,
    /// This forward among the process's (graphs captured over its buffers replay only on it, `super::graph`).
    pub(super) id: u64,
    /// A graph launch failed: part of its kernels may have run, so the recurrent state is unknown and every later call is refused.
    pub(super) poisoned: bool,
}

fn check_expert(what: &str, l: &Exl3Weights, k: usize, n: usize) -> R<()> {
    if l.k != k || l.n != n {
        return shape(format!("{what} is {} -> {}, expected {k} -> {n}", l.k, l.n));
    }
    Ok(())
}

pub(super) fn check_buf(what: &str, b: &DevBuf, bytes: usize) -> R<()> {
    if b.bytes() < bytes {
        return shape(format!("{what} holds {} bytes, expected {bytes}", b.bytes()));
    }
    Ok(())
}

pub(super) fn check_read(what: &str, r: &ReadWeights, dim: usize) -> R<()> {
    check_buf(what, &r.norm, dim * 4)
}

fn linears_of(b: &BlockWeights) -> Vec<&Linear> {
    let mut out = Vec::new();
    match &b.mixer {
        MixerWeights::Gdp(g) => out.extend([&g.wq, &g.wk, &g.wv, &g.wo_gate, &g.wo]),
        MixerWeights::Dsa(d) => out.extend([&d.wq, &d.wk, &d.wv, &d.wo]),
    }
    match &b.ffn {
        Some(FfnWeights::Dense(m)) => out.extend([&m.w1, &m.w2]),
        Some(FfnWeights::Moe(m)) => out.extend([&m.down, &m.up, &m.shared_w1, &m.shared_w2]),
        None => {}
    }
    out
}

/// The indexer's query weight as served: every stored BF16 value divided by the scale of its block of 32 inputs, clamped
/// to +-448, rounded to E4M3 and multiplied back. The scales are powers of two, so the result is a BF16 value.
pub(super) fn served_wq_b(at: &str, stored: &DevBuf, scale: &DevBuf, iq: usize, dim: usize) -> R<DevBuf> {
    let w: Vec<u16> = stored.to_vec()?;
    let s: Vec<f32> = scale.to_vec()?;
    let blocks = dim / wres::ACT_BLOCK;
    if w.len() < iq * dim || s.len() < iq * blocks {
        return shape(format!("{at}: the indexer's wq_b holds {} values and {} scales", w.len(), s.len()));
    }
    let mut out = vec![0u16; iq * dim];
    for (i, (o, &v)) in out.iter_mut().zip(&w).enumerate() {
        let sc = s[(i / dim) * blocks + (i % dim) / wres::ACT_BLOCK];
        let bits = sc.to_bits();
        if bits & 0x807f_ffff != 0 || !(1..=254).contains(&((bits >> 23) & 0xff)) {
            return shape(format!("{at}: the indexer's wq_b scale {sc:e} is not a positive normal power of two"));
        }
        let x = f32::from_bits((v as u32) << 16);
        let r = nck_dsa::reference::e4m3_decode(nck_dsa::reference::e4m3_encode((x / sc).clamp(-448.0, 448.0))) * sc;
        if r.to_bits() & 0xffff != 0 {
            return shape(format!("{at}: the indexer's served wq_b value {r:e} is not a BF16 value"));
        }
        *o = (r.to_bits() >> 16) as u16;
    }
    Ok(DevBuf::from_slice(&out)?)
}

impl<'w> Forward<'w> {
    /// A forward over `weights` with `slots` sequence slots of up to `window` tokens each, every slot empty. Checks every
    /// shape the kernels take against the configuration and allocates the state and the call buffers; nothing is allocated
    /// after this.
    pub fn new(cfg: &NemoChonkConfig, weights: &'w NemoChonkWeights, slots: usize, window: usize) -> R<Self> {
        Self::with_call_rows(cfg, weights, slots, window, MAX_ROWS)
    }

    /// [`Forward::new`] whose prompt calls take up to `call_rows` rows ([`MAX_ROWS`] to [`PREFILL_MAX_ROWS`]): a longer call
    /// streams each expert's and each linear's weights once for more rows. The bits do not depend on it.
    pub fn with_call_rows(
        cfg: &NemoChonkConfig,
        weights: &'w NemoChonkWeights,
        slots: usize,
        window: usize,
        call_rows: usize,
    ) -> R<Self> {
        Self::with_gather(cfg, weights, slots, window, call_rows, Arc::new(OneRank::new(cfg)))
    }

    /// [`Forward::with_call_rows`] of one rank of a group: `weights` holds the parts `gather.share()` names, and every exchange
    /// of [`super::split`] goes through `gather`.
    pub fn with_gather(
        cfg: &NemoChonkConfig,
        weights: &'w NemoChonkWeights,
        slots: usize,
        window: usize,
        call_rows: usize,
        gather: Arc<dyn Gather>,
    ) -> R<Self> {
        Self::with_pages(cfg, weights, slots, window, call_rows, gather, None)
    }

    /// [`Forward::with_gather`] whose attention pages are a pool of `pool` pages for every slot and the prefix cache together
    /// (`--prefix-cache pool`, `super::pool`); `None` gives each slot the pages of its whole window.
    pub fn with_pages(
        cfg: &NemoChonkConfig,
        weights: &'w NemoChonkWeights,
        slots: usize,
        window: usize,
        call_rows: usize,
        gather: Arc<dyn Gather>,
        pool: Option<usize>,
    ) -> R<Self> {
        let share = *gather.share();
        let dim = cfg.geom.dim;
        if !share.is_of(cfg) {
            return shape(format!("a share of {:?} for a model of {:?}", share.geom, cfg.geom));
        }
        if !(MAX_ROWS..=PREFILL_MAX_ROWS).contains(&call_rows) {
            return shape(format!("calls of {call_rows} rows ({MAX_ROWS} to {PREFILL_MAX_ROWS})"));
        }
        if slots == 0 || window == 0 {
            return shape(format!("{slots} sequence slots of {window} tokens"));
        }
        if weights.blocks.len() != cfg.blocks.len() {
            return shape(format!("{} blocks of weights for {} blocks of configuration", weights.blocks.len(), cfg.blocks.len()));
        }
        let moe = cfg.moe;
        if (moe.experts, moe.top) != (nmc_ffn::EXPERTS, nmc_ffn::TOP_K) {
            return shape(format!(
                "the MoE shape {moe:?} is not the kernels' ({} experts, top {})",
                nmc_ffn::EXPERTS,
                nmc_ffn::TOP_K,
            ));
        }
        if moe.shared != 1 {
            return shape(format!("{} shared experts: the forward runs one", moe.shared));
        }
        let d = cfg.dsa;
        let any_dsa = cfg.blocks.iter().any(|b| b.mixer == MixerKind::Dsa);
        if any_dsa
            && !(nck_dsa::supports_for(cfg.geom, d.heads, d.kv_heads, d.head_dim, d.top_k, d.index_heads, d.index_dim)
                && d.fp8_kv
                && d.fp8_index)
        {
            return shape(format!("the sparse-attention shape {d:?} is not the kernels'"));
        }
        let page_blocks = window.div_ceil(nck_dsa::PAGE);
        if pool.is_some_and(|p| p < page_blocks || !any_dsa) {
            return shape(format!("a pool of {} pages for windows of {page_blocks} pages", pool.unwrap_or(0)));
        }
        // a pool's buffers hold its guard page too ([`BlockTable::pooled`])
        let pages = pool.map_or(slots * page_blocks, |p| p + 1);
        let vocab = weights.head.n * share.ranks;
        weights.head.check("the head", dim, share.head(vocab).len())?;
        check_buf("the embedding", &weights.embed, vocab * dim * 2)?;
        check_read("the final norm", &weights.final_read, dim)?;
        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        let mut ws_bytes = weights.head.workspace_bytes(MAX_ROWS);
        let big = call_rows > MAX_ROWS;
        let mut widest_hidden = 0;
        let mut expert_scratch = None;
        let mut prompt_expert_scratch = None;
        for (i, (b, bw)) in cfg.blocks.iter().zip(&weights.blocks).enumerate() {
            let at = format!("block {i}");
            for l in linears_of(bw) {
                ws_bytes = ws_bytes.max(l.workspace_bytes(call_rows));
            }
            let mut state = match (b.mixer, &bw.mixer) {
                (MixerKind::Gdp, MixerWeights::Gdp(g)) => {
                    check_gdp(&at, g, &share)?;
                    let pools =
                        (DevBuf::zeroed(slots * share.state_elems() * 4)?, DevBuf::zeroed(slots * share.history_elems() * 2)?);
                    BlockState::new(&g.read, &g.write, cfg.max_forget, Some(pools), None)
                }
                (MixerKind::Dsa, MixerWeights::Dsa(a)) => {
                    check_dsa(&at, a, &cfg.dsa, &share)?;
                    let dsa = DsaState {
                        kv_pages: DevBuf::zeroed(pages * nck_dsa::KV_PAGE_BYTES)?,
                        ik_pages: DevBuf::zeroed(pages * nck_dsa::IK_PAGE_BYTES)?,
                        wq_b: match &a.indexer.wq_b_scale {
                            Some(scale) => Some(served_wq_b(&at, &a.indexer.wq_b, scale, index_q(&d), dim)?),
                            None => None,
                        },
                    };
                    BlockState::new(&a.read, &a.write, cfg.max_forget, None, Some(dsa))
                }
                _ => return shape(format!("{at}: the mixer's weights are not the configuration's kind")),
            };
            match (b.ffn, &bw.ffn) {
                (None, None) => {}
                (Some((FfnKind::Dense, _)), Some(FfnWeights::Dense(m))) => {
                    check_read(&format!("{at}: feed-forward norm"), &m.read, dim)?;
                    let what = format!("{at}: dense feed-forward");
                    m.w1.check(&format!("{what}: w1"), dim, share.dense_hidden().len())?;
                    m.w2.check(&format!("{what}: w2"), cfg.dense_hidden, share.ffn_out().len())?;
                    widest_hidden = widest_hidden.max(cfg.dense_hidden);
                    state.ffn_read = Some(read_factor(&m.read));
                    state.ffn_write = Some(write_factor(&m.write, cfg.max_forget));
                }
                (Some((FfnKind::LatentMoe, _)), Some(FfnWeights::Moe(m))) => {
                    check_moe(&at, m, cfg, &share)?;
                    widest_hidden = widest_hidden.max(moe.hidden);
                    state.ffn_read = Some(read_factor(&m.read));
                    state.ffn_write = Some(write_factor(&m.write, cfg.max_forget));
                    let Some(sc) = &m.shortcut_read else {
                        return shape(format!("{at}: the routed experts have no shortcut read"));
                    };
                    state.shortcut = Some(read_factor(sc));
                    let w1: Vec<&Exl3Weights> = m.expert_w1.iter().collect();
                    let w2: Vec<&Exl3Weights> = m.expert_w2.iter().collect();
                    let experts = rank_experts(&w1, &w2, cfg, &share)?;
                    if expert_scratch.is_none() {
                        // sized from the expert count and widths, which every layer shares (checked above)
                        expert_scratch = Some(Scratch::new(&experts, MAX_ROWS)?);
                        if big {
                            prompt_expert_scratch = Some(Scratch::new(&experts, call_rows)?);
                        }
                    }
                    state.experts = Some(experts);
                }
                (None, Some(_)) | (Some(_), None) => {
                    return shape(format!("{at}: a feed-forward in one of the configuration and the weights only"))
                }
                _ => return shape(format!("{at}: the feed-forward's weights are not the configuration's kind")),
            }
            blocks.push(state);
        }
        let dsa = if any_dsa {
            Some(DsaShared {
                table: match pool {
                    Some(pool) => BlockTable::pooled(slots, page_blocks, pool)?,
                    None => BlockTable::from_host(&(0..pages as i32).collect::<Vec<_>>(), page_blocks)?,
                },
                index_ws: IndexWorkspace::new(MAX_ROWS, page_blocks * nck_dsa::PAGE)?,
                attn_ws: AttnWorkspace::new_for(share.attn_heads().len(), MAX_ROWS)?,
            })
        } else {
            None
        };
        let rows = call_rows;
        let bf = |n: usize| DevBuf::zeroed(rows * n * 2);
        let iq = index_q(&d);
        let work = Work {
            x: bf(dim)?,
            streams: bf(share.row_elems())?,
            read_a: bf(dim)?,
            read_b: bf(dim)?,
            read_c: bf(dim)?,
            update: bf(dim)?,
            extra: bf(dim)?,
            q: bf(share.q_dim())?,
            k: bf(share.k_dim())?,
            v: bf(share.v_dim())?,
            qkv: bf(share.conv_dim())?,
            decay: bf(share.gdp_heads().len())?,
            beta: bf(share.gdp_heads().len() * gdp::UPDATES)?,
            gate: bf(share.gdp_out())?,
            o: bf(share.gdp_out())?,
            y: bf(share.whole_width(Columns::GdpOut))?,
            gdp_ws: DevBuf::zeroed(recurrence_of(cfg, &share).prefill_workspace_bytes(rows).max(4))?,
            xq: bf(dim)?,
            aq: bf(share.attn_q())?,
            ak: bf(DSA_KV)?,
            av: bf(DSA_KV)?,
            ao: bf(share.whole_width(Columns::AttnOut))?,
            iq_in: bf(dim)?,
            iq: bf(iq)?,
            ik: bf(nck_dsa::ID)?,
            iw: bf(d.index_heads)?,
            q8: DevBuf::zeroed(rows * iq)?,
            wq: DevBuf::zeroed(rows * d.index_heads * 4)?,
            idx: DevBuf::zeroed(rows * nck_dsa::TOPK * 4)?,
            count: DevBuf::zeroed(rows * 4)?,
            hidden: bf(widest_hidden.max(32))?,
            hidden_act: bf(widest_hidden.max(32))?,
            logits: DevBuf::zeroed((rows * nmc_ffn::EXPERTS * 4).max(MAX_ROWS * vocab * 4))?,
            pick: DevBuf::zeroed(rows * nmc_ffn::TOP_K * 4)?,
            weights: DevBuf::zeroed(rows * nmc_ffn::TOP_K * 4)?,
            z: bf(moe.latent)?,
            expert_y: DevBuf::zeroed(rows * nmc_ffn::TOP_K * moe.latent * 4)?,
            zn: bf(moe.latent)?,
            lin_ws: DevBuf::zeroed(ws_bytes.max(4))?,
            lin_f32: DevBuf::zeroed(rows * iq * 4)?,
        };
        Ok(Self {
            cfg: cfg.clone(),
            share,
            gather,
            w: weights,
            slots,
            window,
            pos: vec![0; slots],
            blocks,
            final_read: read_factor(&weights.final_read),
            work,
            expert_scratch,
            prompt_expert_scratch,
            dsa,
            pool: pool.map(|pages| super::pool::PagePool::new(pages, slots, page_blocks)),
            vocab,
            call_rows,
            probe: None,
            held: None,
            probe_inner: false,
            spec: None,
            id: super::graph::next_id(),
            poisoned: false,
        })
    }

    /// Turns the probe on or off. On, every call waits for the device after each step and keeps, as f32, per block `i`
    /// (names as the teacher's traces): `b<i>.read_a`, `b<i>.read_b` (MoE blocks), `b<i>.mixed` (the mixer's output),
    /// `b<i>.read_c`, `b<i>.upd` and `b<i>.ext` (the feed-forward's outputs); the streams (`[rows][3][dim]`) as `in`
    /// before the first sublayer and `s<NN>` after sublayer NN's write; then `hidden` and `logits`. For the comparison with the teacher, not for serving.
    pub fn probe(&mut self, on: bool) {
        self.probe = on.then(Vec::new);
    }

    /// The values kept since the probe was turned on or last taken.
    pub fn take_probe(&mut self) -> Vec<(String, Vec<f32>)> {
        self.probe.as_mut().map(std::mem::take).unwrap_or_default()
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Whether the probe is on (a call then waits for the device between steps, which a graph cannot hold).
    pub(super) fn probing(&self) -> bool {
        self.probe.is_some()
    }

    /// Rows `slot` has taken since it was last reset.
    pub fn position(&self, slot: usize) -> usize {
        self.pos[slot]
    }

    /// Empties `slot` for a new sequence: zeroes its recurrent state and its position (the attention caches are read up
    /// to a row's own position only, so they need no clearing). With a page pool its pages go back to the pool. Waits for the stream.
    pub fn reset_slot(&mut self, st: &Stream, slot: usize) -> R<()> {
        self.check_sound()?;
        if self.spec.as_ref().is_some_and(|sp| sp.awaiting()) {
            return shape("a verify window awaits its commit".into());
        }
        if slot >= self.slots {
            return shape(format!("slot {slot} of {}", self.slots));
        }
        let (s_bytes, c_bytes) = (self.share.state_elems() * 4, self.share.history_elems() * 2);
        let zero = DevBuf::zeroed(s_bytes.max(c_bytes))?;
        for b in &mut self.blocks {
            if let Some((s, conv)) = &mut b.gdp_pools {
                s.copy_2d_from(slot * s_bytes, s_bytes, &zero, 0, s_bytes, s_bytes, 1, st)?;
                conv.copy_2d_from(slot * c_bytes, c_bytes, &zero, 0, c_bytes, c_bytes, 1, st)?;
            }
        }
        st.sync()?;
        self.pos[slot] = 0;
        self.free_slot(slot);
        Ok(())
    }

    /// Runs `ids` (consecutive rows: `lens[i]` rows of the sequence in `slots[i]`, each slot once, at most [`MAX_ROWS`]
    /// rows in all) through the trunk, advancing each sequence's state, and leaves the fp32 logits of every row in
    /// [`Forward::logits`] (`[rows][vocab]`). The work is queued on `st`; the results are valid once it is done. A call
    /// first waits for the one before it (its row arrays are replaced); every call of one forward uses the same stream.
    pub fn advance(&mut self, st: &Stream, ids: &[u32], lens: &[usize], slots: &[usize]) -> R<()> {
        self.advance_with(st, ids, lens, slots, Head::All)
    }

    /// [`Forward::advance`] with the head on the rows `head` names. A call that keeps every row's logits takes up to
    /// [`MAX_ROWS`] rows; one that keeps the last row's or none takes up to [`Forward::call_rows`]. The hidden rows
    /// ([`Forward::hidden`]) are every row's either way.
    pub fn advance_with(&mut self, st: &Stream, ids: &[u32], lens: &[usize], slots: &[usize], head: Head) -> R<()> {
        self.advance_images(st, ids, lens, slots, head, &[])
    }

    /// [`Forward::advance_with`] with the rows of `images` in place of the embeddings of the positions they name. A call with images
    /// is waited for before it returns, so their buffers may go as soon as it has; without any it is the text call.
    pub fn advance_images(
        &mut self,
        st: &Stream,
        ids: &[u32],
        lens: &[usize],
        slots: &[usize],
        head: Head,
        images: &[ImagePart<'_>],
    ) -> R<()> {
        if images.is_empty() {
            return self.advance_call(st, ids, lens, slots, head, None);
        }
        self.check_images(ids.len(), images)?;
        let mut stage = HostStage::new();
        let ran = self.advance_call(st, ids, lens, slots, head, Some((images, &mut stage)));
        // also after an error: the copies already queued read the images' rows
        let waited = stage.sync(st);
        ran?;
        Ok(waited?)
    }

    fn advance_call(
        &mut self,
        st: &Stream,
        ids: &[u32],
        lens: &[usize],
        slots: &[usize],
        head: Head,
        images: Option<(&[ImagePart<'_>], &mut HostStage)>,
    ) -> R<()> {
        if head == Head::All && ids.len() > MAX_ROWS {
            return shape(format!("{} rows with every row's logits; such a call takes 1 to {MAX_ROWS} rows", ids.len()));
        }
        let (row_slot, row_pos) = self.check_call(ids, lens, slots)?;
        self.reserve_rows(st, lens, slots)?;
        let rows = ids.len();
        // the last call's row arrays may still be read by queued kernels: wait before they are replaced
        st.sync()?;
        self.held = None;
        let batch = BatchBuf::with_pool_slots(lens, slots, self.slots)?;
        // the attention kernels take MAX_ROWS rows a launch: one row list per piece of the call
        let mut dsa_rows = Vec::new();
        if self.dsa.is_some() {
            for (sl, ps) in row_slot.chunks(nck_dsa::MAX_ROWS).zip(row_pos.chunks(nck_dsa::MAX_ROWS)) {
                dsa_rows.push(Rows::from_host(sl, ps)?);
            }
        }
        self.embed(st, ids)?;
        if let Some((images, stage)) = images {
            self.splice(st, images, stage)?;
        }
        let done = self.trunk_with(st, rows, &batch.view(), &dsa_rows, head, true);
        // the call's kernels read the row arrays after this returns
        self.held = Some((batch, dsa_rows));
        done?;
        self.advance_positions(lens, slots);
        Ok(())
    }

    /// Refuses every call once a graph launch has failed (`poisoned`).
    pub(super) fn check_sound(&self) -> R<()> {
        if self.poisoned {
            return shape("a graph launch failed on this forward: its state is unknown and it takes no more calls".into());
        }
        Ok(())
    }

    /// Refuses a call [`Forward::advance`] does not take; else each row's slot and position.
    pub(super) fn check_call(&self, ids: &[u32], lens: &[usize], slots: &[usize]) -> R<(Vec<i32>, Vec<i32>)> {
        self.check_sound()?;
        if self.spec.as_ref().is_some_and(|sp| sp.awaiting()) {
            return shape("a verify window awaits its commit".into());
        }
        let rows = ids.len();
        if rows == 0 || rows > self.call_rows || lens.iter().sum::<usize>() != rows || lens.len() != slots.len() {
            return shape(format!(
                "{rows} rows in {} sequences ({} slots named); a call takes 1 to {} rows",
                lens.len(),
                slots.len(),
                self.call_rows
            ));
        }
        if let Some(bad) = ids.iter().find(|&&t| t as usize >= self.vocab) {
            return shape(format!("token {bad} is outside the vocabulary of {}", self.vocab));
        }
        let mut row_slot = Vec::with_capacity(rows);
        let mut row_pos = Vec::with_capacity(rows);
        for (i, (&s, &n)) in slots.iter().zip(lens).enumerate() {
            if s >= self.slots {
                return shape(format!("slot {s} of {}", self.slots));
            }
            if slots[..i].contains(&s) {
                return shape(format!("slot {s} is named twice in one call"));
            }
            if self.pos[s] + n > self.window {
                return shape(format!("slot {s} holds {} rows and {n} more pass its window of {}", self.pos[s], self.window));
            }
            for r in 0..n {
                row_slot.push(s as i32);
                row_pos.push((self.pos[s] + r) as i32);
            }
        }
        Ok((row_slot, row_pos))
    }

    /// Queues the embedding rows of `ids` into the call's input (one copy a row; the source offset is the token).
    pub(super) fn embed(&mut self, st: &Stream, ids: &[u32]) -> R<()> {
        let row_bytes = self.cfg.geom.dim * 2;
        for (r, &t) in ids.iter().enumerate() {
            self.work.x.copy_2d_from(
                r * row_bytes,
                row_bytes,
                &self.w.embed,
                t as usize * row_bytes,
                row_bytes,
                row_bytes,
                1,
                st,
            )?;
        }
        Ok(())
    }

    /// Refuses image rows that do not lie in a call of `rows` rows.
    fn check_images(&self, rows: usize, images: &[ImagePart<'_>]) -> R<()> {
        for im in images {
            let (cells, cols) = (im.features.grid().0 * im.features.grid().1, im.features.grid().1);
            for r in &im.runs {
                let more = r.lines.saturating_sub(1);
                if r.at + more * (cols + 1) + r.width > rows || r.from + more * cols + r.width > cells || r.width > cols {
                    return shape(format!("image rows {r:?} of a {:?} grid in a call of {rows} rows", im.features.grid()));
                }
            }
        }
        Ok(())
    }

    /// Queues the images' rows over the embeddings they replace in the call's input: a copy with a pitch for each run of rows on the
    /// device, one copy a row of cells through `stage` for rows on the host.
    fn splice(&mut self, st: &Stream, images: &[ImagePart<'_>], stage: &mut HostStage) -> R<()> {
        let row = self.cfg.geom.dim * 2;
        for im in images {
            let cols = im.features.grid().1;
            for r in &im.runs {
                match im.features.rows() {
                    ImageRows::Device(src) => {
                        let (to, from) = ((cols + 1) * row, cols * row);
                        self.work.x.copy_2d_from(r.at * row, to, src, r.from * row, from, r.width * row, r.lines, st)?;
                    }
                    ImageRows::Host { first, rows } => {
                        for l in 0..r.lines {
                            let from = (r.from + l * cols - first) * row;
                            let mut to = self.work.x.slice((r.at + l * (cols + 1)) * row, r.width * row);
                            stage.upload(&mut to, &rows[from..from + r.width * row], st)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The trunk's kernels for a call of `rows` rows whose embedding rows are in place: `batch` and `dsa_rows` name each
    /// row's sequence, slot and position on the device. Only queues device work (no wait, no allocation, no host copy)
    /// unless the probe is on, so a CUDA graph can capture it (`super::graph`).
    pub(super) fn trunk(&mut self, st: &Stream, rows: usize, batch: &Batch<'_>, dsa_rows: Option<&Rows>) -> R<()> {
        self.trunk_with(st, rows, batch, dsa_rows.map(std::slice::from_ref).unwrap_or(&[]), Head::All, false)
    }

    /// [`Forward::trunk`] with the attention's rows in pieces of at most `nck_dsa::MAX_ROWS` (in row order) and the head on
    /// the rows `head` names. `prompt`: the call never enters a graph, so the ranks of a group may share the indexer's scans
    /// ([`Gather::scan`]; a graph's replays keep the choice of the capture) and the attention may take another tile.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn trunk_with(
        &mut self,
        st: &Stream,
        rows: usize,
        batch: &Batch<'_>,
        dsa_rows: &[Rows],
        head: Head,
        prompt: bool,
    ) -> R<()> {
        wres::fill_for(self.cfg.geom, st, &self.work.x, &mut self.work.streams, rows)?;
        grab_streams(&mut self.probe, st, None, &self.work.streams, rows * self.share.row_elems())?;
        let (cfg, w) = (&self.cfg, self.w);
        let (dim, share, gather) = (cfg.geom.dim, self.share, &*self.gather);
        let row = rows * share.row_elems();
        let eps = cfg.norm_eps;
        for (bi, (bw, state)) in w.blocks.iter().zip(&mut self.blocks).enumerate() {
            let wk = &mut self.work;
            let probe = &mut self.probe;
            let (mixer_read, moe) = match (&bw.mixer, &bw.ffn) {
                (MixerWeights::Gdp(g), f) => (&g.read, f),
                (MixerWeights::Dsa(a), f) => (&a.read, f),
            };
            // reads A and B of the streams as they are
            {
                let a = wres::Read { factor: state.read, weight: &mixer_read.norm, eps, fp8: false, out: &mut wk.read_a };
                match (state.shortcut, moe) {
                    (Some(sc), Some(FfnWeights::Moe(m))) => {
                        let rb = wres::Read {
                            factor: sc,
                            weight: &m.shortcut_read.as_ref().expect("checked at build").norm,
                            eps,
                            fp8: false,
                            out: &mut wk.read_b,
                        };
                        wres::step_for(cfg.geom, st, &mut wk.streams, rows, None, &mut [a, rb])?;
                    }
                    _ => wres::step_for(cfg.geom, st, &mut wk.streams, rows, None, &mut [a])?,
                }
            }
            grab_bf16(probe, st, bi, "read_a", &wk.read_a, rows * dim)?;
            if state.shortcut.is_some() {
                grab_bf16(probe, st, bi, "read_b", &wk.read_b, rows * dim)?;
            }
            // the mixer, into `update`
            match &bw.mixer {
                MixerWeights::Gdp(g) => {
                    let (s_pool, conv_pool) = state.gdp_pools.as_mut().expect("a Gated DeltaProduct block has its pools");
                    let inner = if self.probe_inner { Some((&mut *probe, bi)) } else { None };
                    let window = self.spec.as_mut().and_then(|sp| sp.window_of(bi));
                    gdp_mixer(st, g, cfg, gather, wk, s_pool, conv_pool, batch, rows, inner, window)?;
                }
                MixerWeights::Dsa(a) => {
                    let ds = state.dsa.as_mut().expect("a sparse-attention block has its pages");
                    let shared = self.dsa.as_mut().expect("a sparse-attention block has the shared pieces");
                    if dsa_rows.iter().map(|r| r.n).sum::<usize>() != rows {
                        return shape("the attention's row lists do not cover the call".into());
                    }
                    let inner = if self.probe_inner { Some((&mut *probe, bi)) } else { None };
                    dsa_mixer(st, a, cfg, gather, ds, shared, wk, dsa_rows, rows, prompt, inner)?;
                }
            }
            grab_bf16(probe, st, bi, "mixed", &wk.update, rows * dim)?;
            // the mixer's write, and read C of the streams as written
            let mixer_write =
                wres::Write { update: &wk.update, extra: None, gain: state.write.gain, retention: state.write.retention };
            let Some(f) = &bw.ffn else {
                wres::step_for(cfg.geom, st, &mut wk.streams, rows, Some(&mixer_write), &mut [])?;
                grab_streams(probe, st, Some(cfg.blocks[bi].mixer_sublayer), &wk.streams, row)?;
                continue;
            };
            let (fr, fw) = (state.ffn_read.expect("checked at build"), state.ffn_write.expect("checked at build"));
            let ffn_norm = match f {
                FfnWeights::Dense(m) => &m.read.norm,
                FfnWeights::Moe(m) => &m.read.norm,
            };
            {
                let c = wres::Read { factor: fr, weight: ffn_norm, eps, fp8: cfg.fp8_linears, out: &mut wk.read_c };
                wres::step_for(cfg.geom, st, &mut wk.streams, rows, Some(&mixer_write), &mut [c])?;
            }
            grab_streams(probe, st, Some(cfg.blocks[bi].mixer_sublayer), &wk.streams, row)?;
            grab_bf16(probe, st, bi, "read_c", &wk.read_c, rows * dim)?;
            match f {
                FfnWeights::Dense(m) => {
                    let act = mlp_mode(cfg);
                    m.w1.run(cfg.geom, st, &wk.read_c, &mut wk.hidden, &mut wk.lin_ws, rows)?;
                    nmc_ffn::act(st, &wk.hidden, ActIn::Bf16, &mut wk.hidden_act, rows, m.w1.n, act)?;
                    gather.columns(st, Columns::DenseHidden, &mut wk.hidden_act, rows)?;
                    m.w2.run(cfg.geom, st, &wk.hidden_act, &mut wk.update, &mut wk.lin_ws, rows)?;
                    gather.columns(st, Columns::DenseOut, &mut wk.update, rows)?;
                    let write = wres::Write { update: &wk.update, extra: None, gain: fw.gain, retention: fw.retention };
                    wres::step_for(cfg.geom, st, &mut wk.streams, rows, Some(&write), &mut [])?;
                    grab_bf16(probe, st, bi, "upd", &wk.update, rows * dim)?;
                }
                FfnWeights::Moe(m) => {
                    let experts = state.experts.as_ref().expect("an MoE block has its experts");
                    let scratch = match self.prompt_expert_scratch.as_mut() {
                        Some(long) if rows > MAX_ROWS => long,
                        _ => self.expert_scratch.as_mut().expect("an MoE block has the expert scratch"),
                    };
                    let mut b = MoeBufs {
                        logits: &mut wk.logits,
                        pick: &mut wk.pick,
                        weights: &mut wk.weights,
                        z: &mut wk.z,
                        pairs: &mut wk.expert_y,
                        zn: &mut wk.zn,
                        hidden: &mut wk.hidden,
                        hidden_act: &mut wk.hidden_act,
                        lin_ws: &mut wk.lin_ws,
                    };
                    let k = MoeRun { cfg, m, experts, gather };
                    k.run(st, &wk.read_b, &wk.read_c, &mut b, scratch, &mut wk.update, &mut wk.extra, rows)?;
                    let write =
                        wres::Write { update: &wk.update, extra: Some(&wk.extra), gain: fw.gain, retention: fw.retention };
                    wres::step_for(cfg.geom, st, &mut wk.streams, rows, Some(&write), &mut [])?;
                    grab_bf16(probe, st, bi, "upd", &wk.update, rows * dim)?;
                    grab_bf16(probe, st, bi, "ext", &wk.extra, rows * dim)?;
                }
            }
            grab_streams(probe, st, cfg.blocks[bi].ffn.map(|f| f.1), &wk.streams, row)?;
        }
        // the final read and the head
        let wk = &mut self.work;
        {
            let read = wres::Read { factor: self.final_read, weight: &w.final_read.norm, eps, fp8: false, out: &mut wk.read_a };
            wres::step_for(cfg.geom, st, &mut wk.streams, rows, None, &mut [read])?;
        }
        match head {
            Head::All => {
                w.head.forward(&wk.read_a, &mut wk.logits, rows, Dtype::BF16, Dtype::F32, &mut wk.lin_ws, st)?;
                gather.logits(st, &mut wk.logits, rows, self.vocab)?
            }
            Head::Last => {
                let last = wk.read_a.slice((rows - 1) * dim * 2, dim * 2);
                w.head.forward(&last, &mut wk.logits, 1, Dtype::BF16, Dtype::F32, &mut wk.lin_ws, st)?;
                gather.logits(st, &mut wk.logits, 1, self.vocab)?
            }
            Head::Skip => {}
        }
        if let Some(p) = &mut self.probe {
            st.sync()?;
            let h: Vec<u16> = wk.read_a.to_vec()?;
            p.push(("hidden".into(), h[..rows * dim].iter().map(|&v| f32::from_bits((v as u32) << 16)).collect()));
            let l: Vec<f32> = wk.logits.to_vec()?;
            let kept = match head {
                Head::All => rows,
                Head::Last => 1,
                Head::Skip => 0,
            };
            p.push(("logits".into(), l[..kept * self.vocab].to_vec()));
        }
        Ok(())
    }

    /// Moves each sequence's position by its rows, unless a verify window runs (its positions move at the commit,
    /// `super::verify`).
    pub(super) fn advance_positions(&mut self, lens: &[usize], slots: &[usize]) {
        if self.spec.as_ref().is_none_or(|sp| !sp.running()) {
            for (&s, &n) in slots.iter().zip(lens) {
                self.pos[s] += n;
            }
        }
    }

    /// The most rows a call takes (the call buffers' rows).
    pub fn call_rows(&self) -> usize {
        self.call_rows
    }

    /// fp32 `[rows][vocab]` of the last [`Forward::advance`] (with [`Head::Last`]: the last row's at row 0), valid once its
    /// stream work is done.
    pub fn logits(&self) -> &DevBuf {
        &self.work.logits
    }

    /// BF16 `[rows][dim]`: the hidden rows the head read in the last [`Forward::advance`].
    pub fn hidden(&self) -> &DevBuf {
        &self.work.read_a
    }

    /// BF16 `[rows][dim]`: the rows the last [`Forward::advance`] took in, each token's embedding or its image row.
    pub fn input_rows(&self) -> &DevBuf {
        &self.work.x
    }

    /// The streams of the last call's rows, BF16 `[rows][3][dim]` (for tests and probes).
    pub fn streams(&self) -> &DevBuf {
        &self.work.streams
    }
}

/// Appends the call's streams (`n` values) to the probe as `s<NN>` (after sublayer NN's write) or `in` (before the first).
fn grab_streams(
    probe: &mut Option<Vec<(String, Vec<f32>)>>,
    st: &Stream,
    sublayer: Option<usize>,
    buf: &DevBuf,
    n: usize,
) -> R<()> {
    if let Some(p) = probe {
        st.sync()?;
        let v: Vec<u16> = buf.to_vec()?;
        let name = sublayer.map_or("in".to_string(), |s| format!("s{s:02}"));
        p.push((name, v[..n].iter().map(|&x| f32::from_bits((x as u32) << 16)).collect()));
    }
    Ok(())
}

/// Appends the positions each of `n` rows attends to, `nck_dsa::TOPK` a row, -1 past the row's count (one entry a block, whatever
/// pieces the call is cut into).
fn grab_selection(
    probe: &mut Vec<(String, Vec<f32>)>,
    st: &Stream,
    block: usize,
    idx: &DevBuf,
    count: &DevBuf,
    n: usize,
) -> R<()> {
    st.sync()?;
    let (idx, count): (Vec<i32>, Vec<i32>) = (idx.to_vec()?, count.to_vec()?);
    let rows = idx.chunks_exact(nck_dsa::TOPK).zip(&count).take(n);
    let flat = rows.flat_map(|(r, &c)| r.iter().enumerate().map(move |(j, &p)| if (j as i32) < c { p as f32 } else { -1.0 }));
    let name = format!("b{block}.dsa_sel");
    match probe.last_mut().filter(|p| p.0 == name) {
        Some(p) => p.1.extend(flat),
        None => probe.push((name, flat.collect())),
    }
    Ok(())
}

/// Appends `n` BF16 values of `buf` to the probe as f32, after the device has finished what is queued.
fn grab_bf16(
    probe: &mut Option<Vec<(String, Vec<f32>)>>,
    st: &Stream,
    block: usize,
    name: &str,
    buf: &DevBuf,
    n: usize,
) -> R<()> {
    if let Some(p) = probe {
        st.sync()?;
        let v: Vec<u16> = buf.to_vec()?;
        p.push((format!("b{block}.{name}"), v[..n].iter().map(|&x| f32::from_bits((x as u32) << 16)).collect()));
    }
    Ok(())
}

impl BlockState {
    fn new(
        read: &ReadWeights,
        write: &WriteWeights,
        max_forget: f32,
        gdp_pools: Option<(DevBuf, DevBuf)>,
        dsa: Option<DsaState>,
    ) -> Self {
        Self {
            read: read_factor(read),
            write: write_factor(write, max_forget),
            gdp_pools,
            dsa,
            ffn_read: None,
            ffn_write: None,
            shortcut: None,
            experts: None,
        }
    }
}

fn check_gdp(at: &str, g: &GdpWeights, s: &Share) -> R<()> {
    let (dim, heads) = (s.geom.dim, s.gdp_heads().len());
    check_read(&format!("{at}: mixer norm"), &g.read, dim)?;
    g.wq.check(&format!("{at}: wq"), dim, s.q_dim())?;
    g.wk.check(&format!("{at}: wk"), dim, s.k_dim())?;
    g.wv.check(&format!("{at}: wv"), dim, s.v_dim())?;
    g.wo_gate.check(&format!("{at}: wo_gate"), dim, s.gdp_out())?;
    g.wo.check(&format!("{at}: wo"), s.whole_width(Columns::GdpOut), dim)?;
    check_buf(&format!("{at}: w_decay"), &g.w_decay, heads * dim * 2)?;
    check_buf(&format!("{at}: w_beta"), &g.w_beta, heads * s.gdp.updates * dim * 2)?;
    check_buf(&format!("{at}: conv filters"), &g.conv_w, s.conv_dim() * s.gdp.conv_taps * 2)?;
    check_buf(&format!("{at}: A_log"), &g.a_log, heads * 4)?;
    check_buf(&format!("{at}: dt_bias"), &g.dt_bias, heads * 4)?;
    check_buf(&format!("{at}: o_norm"), &g.o_norm, s.gdp_out() * 4)
}

pub(super) fn check_dsa(at: &str, a: &DsaWeights, d: &DsaShape, s: &Share) -> R<()> {
    let dim = s.geom.dim;
    check_read(&format!("{at}: mixer norm"), &a.read, dim)?;
    a.wq.check(&format!("{at}: wq"), dim, s.attn_q())?;
    a.wk.check(&format!("{at}: wk"), dim, DSA_KV)?;
    a.wv.check(&format!("{at}: wv"), dim, DSA_KV)?;
    a.wo.check(&format!("{at}: wo"), s.whole_width(Columns::AttnOut), dim)?;
    let i = &a.indexer;
    let iq = index_q(d);
    check_buf(&format!("{at}: indexer wq_b"), &i.wq_b, iq * dim * 2)?;
    if let Some(scale) = &i.wq_b_scale {
        check_buf(&format!("{at}: indexer wq_b scales"), scale, iq * (dim / wres::ACT_BLOCK) * 4)?;
    }
    check_buf(&format!("{at}: indexer wk"), &i.wk, d.index_dim * dim * 2)?;
    check_buf(&format!("{at}: indexer weights_proj"), &i.weights_proj, d.index_heads * dim * 2)?;
    check_buf(&format!("{at}: indexer k_norm weight"), &i.k_norm_w, d.index_dim * 4)?;
    check_buf(&format!("{at}: indexer k_norm bias"), &i.k_norm_b, d.index_dim * 4)?;
    check_buf(&format!("{at}: indexer q_input_norm weight"), &i.q_norm_w, dim * 4)?;
    check_buf(&format!("{at}: indexer q_input_norm bias"), &i.q_norm_b, dim * 4)
}

/// The MoE block's weights against the configuration and the share. `shortcut_read` is the caller's to require: the trunk's blocks
/// have one, the drafter's block only where the configuration says so.
pub(super) fn check_moe(at: &str, m: &MoeWeights, cfg: &NemoChonkConfig, s: &Share) -> R<()> {
    let (moe, dim) = (cfg.moe, cfg.geom.dim);
    check_read(&format!("{at}: feed-forward norm"), &m.read, dim)?;
    if let Some(r) = &m.shortcut_read {
        check_read(&format!("{at}: shortcut norm"), r, dim)?;
    }
    check_buf(&format!("{at}: gate"), &m.gate, moe.experts * dim * 2)?;
    check_buf(&format!("{at}: router biases"), &m.router_bias, moe.experts * 4)?;
    check_buf(&format!("{at}: expert norm"), &m.expert_norm, moe.latent * 4)?;
    m.down.check(&format!("{at}: down projection"), dim, moe.latent)?;
    m.up.check(&format!("{at}: up projection"), moe.latent, dim)?;
    m.shared_w1.check(&format!("{at}: shared expert: w1"), dim, moe.hidden)?;
    m.shared_w2.check(&format!("{at}: shared expert: w2"), moe.hidden, s.ffn_out().len())?;
    let held = s.experts().len();
    if m.expert_w1.len() != held || m.expert_w2.len() != held {
        return shape(format!(
            "{at}: {} and {} expert matrices for {held} of {} experts",
            m.expert_w1.len(),
            m.expert_w2.len(),
            moe.experts
        ));
    }
    for (e, (w1, w2)) in m.expert_w1.iter().zip(&m.expert_w2).enumerate() {
        let e = s.experts().start + e;
        check_expert(&format!("{at}: expert {e} w1"), w1, moe.latent, moe.hidden)?;
        check_expert(&format!("{at}: expert {e} w2"), w2, moe.hidden, moe.latent)?;
    }
    Ok(())
}

/// The Gated DeltaProduct kernels of this rank's heads, with the checkpoint's decay floor.
pub(super) fn recurrence_of(cfg: &NemoChonkConfig, s: &Share) -> Gdp {
    Gdp { heads: s.gdp_heads().len(), decay_floor: cfg.decay_floor }
}

/// A layer's experts as this rank runs them: every one, or its own under the layer's global picks (the pairs of the others then
/// come out as `-0.0`, [`Gather::experts`]).
pub(super) fn rank_experts(w1: &[&Exl3Weights], w2: &[&Exl3Weights], cfg: &NemoChonkConfig, s: &Share) -> R<Experts> {
    let (top, clamp) = (cfg.moe.top, cfg.relu2_clamp);
    if s.is_whole() {
        return Ok(Experts::new(w1, w2, top, clamp)?);
    }
    let own = ExpertOwnership::range(cfg.moe.experts, s.rank, s.ranks).map_err(|e| ForwardError::Shape(e.to_string()))?;
    if own.owned().first().map(|&e| e as usize) != Some(s.experts().start) || own.local() != s.experts().len() {
        return shape(format!("the experts' ownership is not the share's {:?}", s.experts()));
    }
    Ok(Experts::new_owned(w1, w2, top, clamp, own)?)
}

/// The feed-forward activation between `w1` and `w2`: rounded to FP8 for `w2` where the checkpoint quantizes its linears.
pub(super) fn mlp_mode(cfg: &NemoChonkConfig) -> ActMode {
    ActMode { fp8: cfg.fp8_linears, ..ActMode::mlp(cfg.relu2_clamp) }
}

/// Calls of more sums (rows times outputs) than this take the kernel of eight rows a block. Measured on a GB10 at every shape of both
/// models: up to here a launch of one row a block is the faster one or within 2 us of it (decode: 4 to 10 us against 6 to 17).
const ROWS_KERNEL_OVER: usize = 3072;

/// `y = bf16(x . w^T)` for BF16 `x` `[rows][dim]` and `w` `[n][dim]`: one fixed order of the sum at every row count, then one
/// rounding. The two kernels give the same bits, so the size of a call moves its time only (`tests/nck_bf16_rows.rs` in gb-cuda).
/// (`mla_gated::bf16_linear` is not used: above four rows it calls a library GEMM whose low bits depend on the row count.)
#[allow(clippy::too_many_arguments)]
pub(super) fn bf16_linear(
    st: &Stream,
    x: &DevBuf,
    w: &DevBuf,
    y: &mut DevBuf,
    sums: &mut DevBuf,
    rows: usize,
    dim: usize,
    n: usize,
) -> R<()> {
    if rows * n > ROWS_KERNEL_OVER {
        nmc_ffn::bf16_rows(st, x, w, sums, rows, dim, n)?;
    } else {
        mla_gated::bf16_linear_f32(x, w, sums, rows, dim, n, st)?;
    }
    Ok(gb_cuda::fmoe::cast_f32_to_bf16(sums, y, rows * n, st)?)
}

/// The Gated DeltaProduct mixer on `read_a`, into `update`; advances the state and the convolution history of the batch.
#[allow(clippy::too_many_arguments)]
fn gdp_mixer(
    st: &Stream,
    g: &GdpWeights,
    cfg: &NemoChonkConfig,
    gather: &dyn Gather,
    wk: &mut Work,
    s_pool: &mut DevBuf,
    conv_pool: &mut DevBuf,
    batch: &Batch<'_>,
    rows: usize,
    mut inner: Option<(&mut Option<Vec<(String, Vec<f32>)>>, usize)>,
    window: Option<&mut super::verify::GdpWindow>,
) -> R<()> {
    let s = gather.share();
    let (dim, heads, out) = (s.geom.dim, s.gdp_heads().len(), s.gdp_out());
    let kernels = recurrence_of(cfg, s);
    let (qd, kd, vd, conv) = (s.q_dim(), s.k_dim(), s.v_dim(), s.conv_dim());
    g.wq.run(cfg.geom, st, &wk.read_a, &mut wk.q, &mut wk.lin_ws, rows)?;
    g.wk.run(cfg.geom, st, &wk.read_a, &mut wk.k, &mut wk.lin_ws, rows)?;
    g.wv.run(cfg.geom, st, &wk.read_a, &mut wk.v, &mut wk.lin_ws, rows)?;
    let pitch = conv * 2;
    wk.qkv.copy_2d_from(0, pitch, &wk.q, 0, qd * 2, qd * 2, rows, st)?;
    wk.qkv.copy_2d_from(qd * 2, pitch, &wk.k, 0, kd * 2, kd * 2, rows, st)?;
    wk.qkv.copy_2d_from((qd + kd) * 2, pitch, &wk.v, 0, vd * 2, vd * 2, rows, st)?;
    bf16_linear(st, &wk.read_a, &g.w_decay, &mut wk.decay, &mut wk.lin_f32, rows, dim, heads)?;
    bf16_linear(st, &wk.read_a, &g.w_beta, &mut wk.beta, &mut wk.lin_f32, rows, dim, heads * gdp::UPDATES)?;
    g.wo_gate.run(cfg.geom, st, &wk.read_a, &mut wk.gate, &mut wk.lin_ws, rows)?;
    if let Some((p, bi)) = inner.as_mut() {
        grab_bf16(p, st, *bi, "gdp_q", &wk.q, rows * qd)?;
        grab_bf16(p, st, *bi, "gdp_k", &wk.k, rows * kd)?;
        grab_bf16(p, st, *bi, "gdp_v", &wk.v, rows * vd)?;
        grab_bf16(p, st, *bi, "gdp_qkv", &wk.qkv, rows * conv)?;
        grab_bf16(p, st, *bi, "gdp_decay", &wk.decay, rows * heads)?;
        grab_bf16(p, st, *bi, "gdp_beta", &wk.beta, rows * heads * gdp::UPDATES)?;
        grab_bf16(p, st, *bi, "gdp_gate", &wk.gate, rows * out)?;
    }
    let x = gdp::PreInputs { qkv: &wk.qkv, a: &wk.decay, b: &wk.beta };
    let pw = gdp::PreWeights { conv_w: &g.conv_w, a_log: &g.a_log, dt_bias: &g.dt_bias };
    super::verify::recurrence(kernels, st, &x, &pw, s_pool, conv_pool, batch, &mut wk.gdp_ws, &mut wk.o, window)?;
    if let Some((p, bi)) = inner.as_mut() {
        grab_bf16(p, st, *bi, "gdp_o", &wk.o, rows * out)?;
    }
    kernels.out_norm(st, &wk.o, &wk.gate, &g.o_norm, cfg.norm_eps, &mut wk.y, rows)?;
    if let Some((p, bi)) = inner.as_mut() {
        grab_bf16(p, st, *bi, "gdp_y", &wk.y, rows * out)?;
    }
    gather.columns(st, Columns::GdpOut, &mut wk.y, rows)?;
    g.wo.run(cfg.geom, st, &wk.y, &mut wk.update, &mut wk.lin_ws, rows)
}

/// The sparse-attention mixer on `read_a`, into `update`: every row's keys go into the caches at its position, then
/// every row selects among the positions up to its own and attends to them.
fn dsa_mixer(
    st: &Stream,
    a: &DsaWeights,
    cfg: &NemoChonkConfig,
    gather: &dyn Gather,
    ds: &mut DsaState,
    shared: &mut DsaShared,
    wk: &mut Work,
    pieces: &[Rows],
    rows: usize,
    prompt: bool,
    mut inner: Option<(&mut Option<Vec<(String, Vec<f32>)>>, usize)>,
) -> R<()> {
    let i = &a.indexer;
    let (dim, ih, iqw, q) = (cfg.geom.dim, cfg.dsa.index_heads, index_q(&cfg.dsa), gather.share().attn_q());
    let heads = gather.share().attn_heads().len();
    // the attention's q, k, v from the read, FP8-rounded where the checkpoint quantizes its linears
    if cfg.fp8_linears {
        wk.xq.copy_2d_from(0, dim * 2, &wk.read_a, 0, dim * 2, dim * 2, rows, st)?;
        wres::act_quant(st, &mut wk.xq, rows, dim)?;
    }
    let xq = if cfg.fp8_linears { &wk.xq } else { &wk.read_a };
    a.wq.run(cfg.geom, st, xq, &mut wk.aq, &mut wk.lin_ws, rows)?;
    a.wk.run(cfg.geom, st, xq, &mut wk.ak, &mut wk.lin_ws, rows)?;
    a.wv.run(cfg.geom, st, xq, &mut wk.av, &mut wk.lin_ws, rows)?;
    // the indexer: the query from the normed read, rounded the same way; the key and the head weights from the read itself
    nck_dsa::q_norm_for(cfg.geom, st, &wk.read_a, dim, &i.q_norm_w, &i.q_norm_b, DSA_NORM_EPS, &mut wk.iq_in, dim, rows)?;
    if cfg.fp8_linears {
        wres::act_quant(st, &mut wk.iq_in, rows, dim)?;
    }
    bf16_linear(st, &wk.iq_in, ds.wq_b.as_ref().unwrap_or(&i.wq_b), &mut wk.iq, &mut wk.lin_f32, rows, dim, iqw)?;
    bf16_linear(st, &wk.read_a, &i.wk, &mut wk.ik, &mut wk.lin_f32, rows, dim, nck_dsa::ID)?;
    bf16_linear(st, &wk.read_a, &i.weights_proj, &mut wk.iw, &mut wk.lin_f32, rows, dim, ih)?;
    // the keys, the selection and the attention a piece of the call at a time (each row reads positions up to its own only,
    // all of them written by its piece or one before it)
    let mut at = 0;
    for r in pieces {
        let n = r.n;
        let ik = wk.ik.slice(at * nck_dsa::ID * 2, n * nck_dsa::ID * 2);
        let iq = wk.iq.slice(at * iqw * 2, n * iqw * 2);
        let iw = wk.iw.slice(at * ih * 2, n * ih * 2);
        let ak = wk.ak.slice(at * DSA_KV * 2, n * DSA_KV * 2);
        let av = wk.av.slice(at * DSA_KV * 2, n * DSA_KV * 2);
        let aq = wk.aq.slice(at * q * 2, n * q * 2);
        let mut ao = wk.ao.slice(at * q * 2, n * q * 2);
        nck_dsa::ik_write(st, &ik, nck_dsa::ID, &i.k_norm_w, &i.k_norm_b, DSA_NORM_EPS, &mut ds.ik_pages, &shared.table, r)?;
        nck_dsa::iq_quant_for(cfg.geom, st, &iq, iqw, &iw, ih, &mut wk.q8, &mut wk.wq, n)?;
        // each rank scores its rows of the piece, or all of them
        let own = if prompt { gather.scan(n, r.n_max) } else { None };
        let at_rows = own.clone().unwrap_or(0..n);
        let part = |b: &DevBuf, row: usize| b.slice(at_rows.start * row, at_rows.len() * row);
        nck_dsa::index_for(
            cfg.geom,
            st,
            &part(&wk.q8, iqw),
            &part(&wk.wq, ih * 4),
            &ds.ik_pages,
            &shared.table,
            &r.part(at_rows.clone()),
            &mut shared.index_ws,
            &mut part(&wk.idx, nck_dsa::TOPK * 4),
            &mut part(&wk.count, 4),
        )?;
        if let Some(own) = own {
            Path::SharedScan.taken(n);
            gather.selection(st, own, &mut wk.idx, &mut wk.count, n)?;
        }
        if let Some((Some(p), bi)) = inner.as_mut() {
            grab_selection(p, st, *bi, &wk.idx, &wk.count, n)?;
        }
        // the attention over the selection
        nck_dsa::kv_write(st, &ak, DSA_KV, &av, DSA_KV, &mut ds.kv_pages, &shared.table, r)?;
        // the 422B model's heads read a selection sixteen at a time; a call a graph may hold keeps the kernel it had
        let tile = if prompt && cfg.geom == Geom::FLASH { AttnTile::for_rows(n) } else { AttnTile::Heads4 };
        if tile == AttnTile::Heads16 {
            Path::Heads16.taken(n);
        }
        nck_dsa::attn_tiled(
            KvRows::Fp8,
            heads,
            tile,
            st,
            &aq,
            q,
            &ds.kv_pages,
            &shared.table,
            r,
            &wk.idx,
            &wk.count,
            &mut shared.attn_ws,
            &mut ao,
            q,
        )?;
        at += n;
    }
    // the output projection of the attention's output, rounded the same way
    gather.columns(st, Columns::AttnOut, &mut wk.ao, rows)?;
    if cfg.fp8_linears {
        wres::act_quant(st, &mut wk.ao, rows, gather.share().whole_width(Columns::AttnOut))?;
    }
    a.wo.run(cfg.geom, st, &wk.ao, &mut wk.update, &mut wk.lin_ws, rows)
}

/// The buffers of an MoE block: the router's logits, picks and weights, the latent rows, the pairs' outputs, the combined latent
/// row, the shared expert's hidden rows, and the linears' workspace.
pub(super) struct MoeBufs<'a> {
    pub logits: &'a mut DevBuf,
    pub pick: &'a mut DevBuf,
    pub weights: &'a mut DevBuf,
    pub z: &'a mut DevBuf,
    pub pairs: &'a mut DevBuf,
    pub zn: &'a mut DevBuf,
    pub hidden: &'a mut DevBuf,
    pub hidden_act: &'a mut DevBuf,
    pub lin_ws: &'a mut DevBuf,
}

/// One MoE block's feed-forward (the trunk's and the drafter's).
pub(super) struct MoeRun<'a> {
    pub cfg: &'a NemoChonkConfig,
    pub m: &'a MoeWeights,
    pub experts: &'a Experts,
    pub gather: &'a dyn Gather,
}

impl MoeRun<'_> {
    /// The routed experts on `routed_in` into `routed_out`, and the shared expert on `shared_in` into `shared_out` (BF16
    /// `[rows][dim]` each). On one rank the shared expert runs last; in a group it runs before the combine, because its columns
    /// travel in the experts' exchange. The two read nothing of each other's, so the order moves no bit.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        st: &Stream,
        routed_in: &DevBuf,
        shared_in: &DevBuf,
        b: &mut MoeBufs<'_>,
        scratch: &mut Scratch,
        routed_out: &mut DevBuf,
        shared_out: &mut DevBuf,
        rows: usize,
    ) -> R<()> {
        self.pairs(st, routed_in, b, scratch, rows)?;
        if self.gather.share().is_whole() {
            self.combine(st, b, None, routed_out, rows)?;
            return self.shared(st, shared_in, b, shared_out, rows);
        }
        self.shared(st, shared_in, b, shared_out, rows)?;
        self.combine(st, b, Some(shared_out), routed_out, rows)
    }

    /// The router on `x`, and the picked experts this rank holds on the latent row: one output a pair, uncombined.
    pub fn pairs(&self, st: &Stream, x: &DevBuf, b: &mut MoeBufs<'_>, scratch: &mut Scratch, rows: usize) -> R<()> {
        let m = self.m;
        let space = match self.cfg.bias_space {
            BiasSpace::Score => nmc_ffn::BiasSpace::Score,
            BiasSpace::Logit => nmc_ffn::BiasSpace::Logit,
        };
        nmc_ffn::router_logits_for(self.cfg.geom, st, x, &m.gate, b.logits, rows)?;
        nmc_ffn::route_in(space, st, b.logits, &m.router_bias, self.cfg.moe.routed_scale, b.pick, b.weights, rows)?;
        m.down.run(self.cfg.geom, st, x, b.z, b.lin_ws, rows)?;
        // the experts are FP8 in every checkpoint, so their input is
        wres::act_quant(st, b.z, rows, self.cfg.geom.latent)?;
        Ok(self.experts.run(b.z, Dtype::BF16, b.pick, rows, b.pairs, scratch, st)?)
    }

    /// The weighted sum of a row's pairs, its norm and the up projection. In a group the ranks' pairs meet here, and `shared` (this
    /// rank's columns of the shared expert's output, made whole) travels with them ([`Gather::routed`]).
    pub fn combine(&self, st: &Stream, b: &mut MoeBufs<'_>, shared: Option<&mut DevBuf>, out: &mut DevBuf, rows: usize) -> R<()> {
        let (norm, eps) = (&self.m.expert_norm, self.cfg.norm_eps);
        if self.gather.share().is_whole() {
            nmc_ffn::combine_norm_for(self.cfg.geom, st, b.pairs, b.weights, norm, eps, b.zn, rows)?;
        } else {
            let r = Routed { pick: b.pick, weights: b.weights, pairs: b.pairs, norm, eps };
            self.gather.routed(st, r, b.zn, shared, rows)?;
        }
        self.m.up.run(self.cfg.geom, st, b.zn, out, b.lin_ws, rows)
    }

    /// The shared expert: `w2 . act(w1 . x)`, this rank's output columns.
    pub fn shared(&self, st: &Stream, x: &DevBuf, b: &mut MoeBufs<'_>, out: &mut DevBuf, rows: usize) -> R<()> {
        let m = self.m;
        m.shared_w1.run(self.cfg.geom, st, x, b.hidden, b.lin_ws, rows)?;
        nmc_ffn::act(st, b.hidden, ActIn::Bf16, b.hidden_act, rows, m.shared_w1.n, mlp_mode(self.cfg))?;
        m.shared_w2.run(self.cfg.geom, st, b.hidden_act, out, b.lin_ws, rows)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::config::tests::{flash, real};
    use super::super::config::Block;
    use super::super::config::{DrafterKv, MtpShape};
    use super::super::weights::{DenseWeights, IndexerWeights};
    use super::*;
    use gb_cuda::nck_geom::Geom;
    use gb_exl3::checkpoint::{Group, LoadedGroup};
    use gb_exl3::f16::{f16_to_f64, f64_to_f16};
    use gb_exl3::{Bits, Codebook};

    thread_local! {
        /// The geometry this thread's synthetic trunks have ([`on_flash`]).
        static FLASH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// The form this thread's drafters keep their K and V rows in ([`on_bf16_rows`]).
        static KV: std::cell::Cell<DrafterKv> = const { std::cell::Cell::new(DrafterKv::Fp8) };
    }

    /// [`on_flash`] with the drafter's K and V rows kept in BF16.
    pub(crate) fn on_bf16_rows(test: impl FnOnce()) {
        struct Back;
        impl Drop for Back {
            fn drop(&mut self) {
                KV.set(DrafterKv::Fp8);
            }
        }
        let _back = Back;
        KV.set(DrafterKv::Bf16);
        on_flash(test);
    }

    /// Runs `test` with every synthetic trunk, drafter and width of this module at Flash's geometry: the same checks, over
    /// Flash's kernels and Flash's differences (BF16 linear inputs, the router's bias on the logits, the decay floor, no shortcut
    /// in the drafter), at a pack's widths of 5 bits for the trunk, 8 for the latent projections and 3 and 2 for the experts.
    pub(crate) fn on_flash(test: impl FnOnce()) {
        struct Back;
        impl Drop for Back {
            fn drop(&mut self) {
                FLASH.set(false);
            }
        }
        let _back = Back;
        FLASH.set(true);
        test();
    }

    /// The whole model's configuration at this thread's geometry.
    pub(crate) fn model() -> NemoChonkConfig {
        if FLASH.get() {
            let mut cfg = flash();
            cfg.mtp = cfg.mtp.map(|m| MtpShape { kv: KV.get(), ..m });
            cfg
        } else {
            real()
        }
    }

    /// The stream width at this thread's geometry.
    pub(crate) fn dim() -> usize {
        if FLASH.get() {
            Geom::FLASH.dim
        } else {
            Geom::NANO.dim
        }
    }

    /// The named tests of a module once more at Flash's geometry ([`on_flash`]), as `flash::<name>`.
    macro_rules! also_on_flash {
        ($($test:ident),+ $(,)?) => {
            mod flash {
                $(
                    #[test]
                    fn $test() {
                        crate::families::nemochonk::forward::tests::on_flash(super::$test)
                    }
                )+
            }
        };
    }
    pub(crate) use also_on_flash;

    thread_local! {
        /// Whether the tests' forwards keep their attention pages in one pool (`super::super::pool`).
        static POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Runs `test` with the page pool ([`pooled`]).
    pub(crate) fn in_the_pool(test: impl FnOnce()) {
        struct Back;
        impl Drop for Back {
            fn drop(&mut self) {
                POOL.set(false);
            }
        }
        let _back = Back;
        POOL.set(true);
        test()
    }

    /// Whether the running test is one of [`in_the_pool`].
    pub(crate) fn pooled() -> bool {
        POOL.get()
    }

    /// The named tests of a module once more over the page pool ([`in_the_pool`]), as `in_pool::<name>`.
    macro_rules! also_in_the_pool {
        ($($test:ident),+ $(,)?) => {
            mod in_pool {
                $(
                    #[test]
                    fn $test() {
                        crate::families::nemochonk::forward::tests::in_the_pool(super::$test)
                    }
                )+
            }
        };
    }
    pub(crate) use also_in_the_pool;

    /// The named tests of a module once more with BF16 rows in the drafter ([`on_bf16_rows`]), as `bf16_rows::<name>`.
    macro_rules! also_on_bf16_rows {
        ($($test:ident),+ $(,)?) => {
            mod bf16_rows {
                $(
                    #[test]
                    fn $test() {
                        crate::families::nemochonk::forward::tests::on_bf16_rows(super::$test)
                    }
                )+
            }
        };
    }
    pub(crate) use also_on_bf16_rows;

    /// Bits a weight of the synthetic linears: the trunk's and the latent projections'.
    fn rates() -> (usize, usize) {
        if FLASH.get() {
            (5, 8)
        } else {
            (4, 4)
        }
    }

    const IDX_Q: usize = nck_dsa::IH * nck_dsa::ID;

    /// A dense feed-forward as the trunk runs it on one rank.
    #[allow(clippy::too_many_arguments)]
    fn mlp(
        geom: Geom,
        st: &Stream,
        w1: &Linear,
        w2: &Linear,
        x: &DevBuf,
        hidden: &mut DevBuf,
        hidden_act: &mut DevBuf,
        out: &mut DevBuf,
        ws: &mut DevBuf,
        rows: usize,
        mode: ActMode,
    ) -> R<()> {
        w1.run(geom, st, x, hidden, ws, rows)?;
        nmc_ffn::act(st, hidden, ActIn::Bf16, hidden_act, rows, w1.n, mode)?;
        w2.run(geom, st, hidden_act, out, ws, rows)
    }

    pub(crate) struct Rng(pub(crate) u64);
    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        pub(crate) fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * ((self.next() >> 40) as f32 / 16_777_216.0)
        }
    }

    pub(crate) fn f32_to_bf16(x: f32) -> u16 {
        let b = x.to_bits();
        (((b as u64) + 0x7FFF + ((b >> 16) & 1) as u64) >> 16) as u16
    }

    /// A random packed EXL3 linear with f16-exact scales, in the checkpoint's tile layout.
    pub(crate) fn exl3(r: &mut Rng, k: usize, n: usize, bits: usize) -> Exl3Weights {
        let words = (k / 16) * (n / 16) * 16 * bits;
        let trellis: Vec<i16> = (0..words).map(|_| r.next() as i16).collect();
        let mut scales = |len: usize, mag: f64| -> Vec<f64> {
            (0..len)
                .map(|_| {
                    let sign = if r.next() & 1 == 1 { -1.0 } else { 1.0 };
                    f16_to_f64(f64_to_f16(sign * mag * (0.5 + (r.next() >> 40) as f64 / 16_777_216.0)))
                })
                .collect()
        };
        let group = Group {
            prefix: "synthetic".into(),
            bits: Bits::from_twice(2 * bits as u8).unwrap(),
            codebook: Codebook::Mul1,
            k,
            n,
            in_scales: "suh",
            out_scales: "svh",
            bias: false,
            files: vec![],
            bytes: 0,
        };
        let svh = scales(n, 1.0 / (k as f64).sqrt());
        let suh = scales(k, 1.0);
        Exl3Weights::from_loaded(&LoadedGroup { group, trellis, kt: k / 16, nt: n / 16, suh, svh, bias: None }).unwrap()
    }

    pub(crate) fn bf16_buf(r: &mut Rng, n: usize, mag: f32) -> DevBuf {
        let v: Vec<u16> = (0..n).map(|_| f32_to_bf16(r.uniform(-mag, mag))).collect();
        DevBuf::from_slice(&v).unwrap()
    }

    pub(crate) fn f32_buf(r: &mut Rng, n: usize, lo: f32, hi: f32) -> DevBuf {
        let v: Vec<f32> = (0..n).map(|_| r.uniform(lo, hi)).collect();
        DevBuf::from_slice(&v).unwrap()
    }

    pub(crate) fn read(r: &mut Rng) -> ReadWeights {
        ReadWeights {
            logit: [r.uniform(-1.0, 1.0), r.uniform(-1.0, 1.0), r.uniform(-1.0, 1.0)],
            norm: f32_buf(r, dim(), 0.5, 1.5),
        }
    }

    pub(crate) fn write(r: &mut Rng) -> WriteWeights {
        let mut three = || [r.uniform(-1.0, 1.0), r.uniform(-1.0, 1.0), r.uniform(-1.0, 1.0)];
        WriteWeights { write_logit: three(), retention_logit: three() }
    }

    pub(crate) fn gdp_weights(r: &mut Rng) -> GdpWeights {
        let (s, dim, bits) = (Share::whole(&model()), dim(), rates().0);
        let heads = s.gdp_heads().len();
        GdpWeights {
            read: read(r),
            write: write(r),
            wq: exl3(r, dim, s.q_dim(), bits).into(),
            wk: exl3(r, dim, s.k_dim(), bits).into(),
            wv: exl3(r, dim, s.v_dim(), bits).into(),
            w_decay: bf16_buf(r, heads * dim, 0.02),
            w_beta: bf16_buf(r, heads * gdp::UPDATES * dim, 0.02),
            conv_w: bf16_buf(r, s.conv_dim() * gdp::CONV_TAPS, 0.5),
            a_log: f32_buf(r, heads, -1.0, 0.0),
            dt_bias: f32_buf(r, heads, -1.0, 1.0),
            o_norm: f32_buf(r, s.gdp_out(), 0.5, 1.5),
            wo_gate: exl3(r, dim, s.gdp_out(), bits).into(),
            wo: exl3(r, s.gdp_out(), dim, bits).into(),
        }
    }

    pub(crate) fn dsa_weights(r: &mut Rng) -> DsaWeights {
        let (cfg, dim, bits) = (model(), dim(), rates().0);
        let (q, iq, ih) = (Share::whole(&cfg).attn_q(), index_q(&cfg.dsa), cfg.dsa.index_heads);
        let scales = vec![2f32.powi(-11); iq * (dim / 32)];
        DsaWeights {
            read: read(r),
            write: write(r),
            wq: exl3(r, dim, q, bits).into(),
            wk: exl3(r, dim, DSA_KV, bits).into(),
            wv: exl3(r, dim, DSA_KV, bits).into(),
            wo: exl3(r, q, dim, bits).into(),
            indexer: IndexerWeights {
                wq_b: bf16_buf(r, iq * dim, 0.05),
                wq_b_scale: cfg.fp8_linears.then(|| DevBuf::from_slice(&scales).unwrap()),
                wk: bf16_buf(r, nck_dsa::ID * dim, 0.05),
                weights_proj: bf16_buf(r, ih * dim, 0.05),
                k_norm_w: f32_buf(r, nck_dsa::ID, 0.5, 1.5),
                k_norm_b: f32_buf(r, nck_dsa::ID, -0.1, 0.1),
                q_norm_w: f32_buf(r, dim, 0.5, 1.5),
                q_norm_b: f32_buf(r, dim, -0.1, 0.1),
            },
        }
    }

    pub(crate) fn dense_weights(r: &mut Rng, hidden: usize) -> DenseWeights {
        let (dim, bits) = (dim(), rates().0);
        DenseWeights {
            read: read(r),
            write: write(r),
            w1: exl3(r, dim, hidden, bits).into(),
            w2: exl3(r, hidden, dim, bits).into(),
        }
    }

    pub(crate) fn moe_weights(r: &mut Rng, cfg: &NemoChonkConfig) -> MoeWeights {
        moe_weights_at(r, cfg, if FLASH.get() { (3, 2) } else { (4, 4) }, true)
    }

    /// The drafter's MoE: the experts of a pack's narrowest layer at Flash's geometry, and the shortcut where the model has it.
    pub(crate) fn mtp_moe_weights(r: &mut Rng, cfg: &NemoChonkConfig) -> MoeWeights {
        moe_weights_at(r, cfg, if FLASH.get() { (2, 2) } else { (4, 4) }, !FLASH.get())
    }

    fn moe_weights_at(r: &mut Rng, cfg: &NemoChonkConfig, (b1, b2): (usize, usize), shortcut: bool) -> MoeWeights {
        let (m, dim, (bits, latent)) = (cfg.moe, dim(), rates());
        MoeWeights {
            read: read(r),
            write: write(r),
            gate: bf16_buf(r, m.experts * dim, 0.05),
            router_bias: f32_buf(r, m.experts, -0.1, 0.1),
            down: exl3(r, dim, m.latent, latent).into(),
            up: exl3(r, m.latent, dim, latent).into(),
            expert_w1: (0..m.experts).map(|_| exl3(r, m.latent, m.hidden, b1)).collect(),
            expert_w2: (0..m.experts).map(|_| exl3(r, m.hidden, m.latent, b2)).collect(),
            expert_norm: f32_buf(r, m.latent, 0.5, 1.5),
            shared_w1: exl3(r, dim, m.hidden, bits).into(),
            shared_w2: exl3(r, m.hidden, dim, bits).into(),
            shortcut_read: shortcut.then(|| read(r)),
        }
    }

    pub(crate) const VOCAB: usize = 4096;
    pub(crate) const WINDOW: usize = 4096;

    /// A three-block trunk with every piece of the model: a Gated DeltaProduct mixer with a dense feed-forward, one
    /// alone, and sparse attention with an MoE (the order of the model's first seven sublayers); a 4,096-token vocabulary.
    pub(crate) fn small() -> (NemoChonkConfig, NemoChonkWeights) {
        let mut cfg = model();
        cfg.blocks = vec![
            Block { mixer: MixerKind::Gdp, mixer_sublayer: 0, ffn: Some((FfnKind::Dense, 1)) },
            Block { mixer: MixerKind::Gdp, mixer_sublayer: 2, ffn: None },
            Block { mixer: MixerKind::Dsa, mixer_sublayer: 3, ffn: Some((FfnKind::LatentMoe, 4)) },
        ];
        if !FLASH.get() {
            cfg.mtp = None;
        }
        let mut r = Rng(0x6e6d_6301);
        let mut blocks = Vec::new();
        for b in cfg.blocks.clone() {
            let mixer = match b.mixer {
                MixerKind::Gdp => MixerWeights::Gdp(Box::new(gdp_weights(&mut r))),
                MixerKind::Dsa => MixerWeights::Dsa(Box::new(dsa_weights(&mut r))),
            };
            let ffn = match b.ffn {
                None => None,
                Some((FfnKind::Dense, _)) => Some(FfnWeights::Dense(Box::new(dense_weights(&mut r, cfg.dense_hidden)))),
                Some((FfnKind::LatentMoe, _)) => Some(FfnWeights::Moe(Box::new(moe_weights(&mut r, &cfg)))),
            };
            blocks.push(BlockWeights { mixer, ffn });
        }
        let w = NemoChonkWeights {
            embed: bf16_buf(&mut r, VOCAB * dim(), 0.05),
            blocks,
            final_read: read(&mut r),
            head: exl3(&mut r, dim(), VOCAB, rates().0).into(),
        };
        (cfg, w)
    }

    pub(crate) fn ids(r: &mut Rng, n: usize) -> Vec<u32> {
        (0..n).map(|_| (r.next() % VOCAB as u64) as u32).collect()
    }

    /// The logits of `ids` for one sequence in `slot`, cut into calls of the sizes in `cuts` (repeated).
    pub(crate) fn run(f: &mut Forward, st: &Stream, ids: &[u32], slot: usize, cuts: &[usize]) -> Vec<u32> {
        let mut out = Vec::new();
        let (mut at, mut c) = (0, 0);
        while at < ids.len() {
            let n = cuts[c % cuts.len()].min(ids.len() - at);
            f.advance(st, &ids[at..at + n], &[n], &[slot]).unwrap();
            st.sync().unwrap();
            out.extend_from_slice(&f.logits().to_vec::<u32>().unwrap()[..n * VOCAB]);
            at += n;
            c += 1;
        }
        out
    }

    pub(crate) fn assert_same(what: &str, got: &[u32], want: &[u32]) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
            panic!("{what}: first difference at logit {i} (row {}): {:08x} != {:08x}", i / VOCAB, got[i], want[i]);
        }
    }

    /// THE composition check of this forward: a prompt run as one call, as one row a call (decode), and in uneven
    /// slices gives the same logits, every bit, for every row; so does a sequence run beside another one. The state a
    /// sequence leaves is checked by the rows that follow it. The outputs are finite and differ from row to row, so the
    /// comparison is not of saturated values. It says nothing about the order of the steps inside a block: that is the
    /// comparison with the teacher.
    #[test]
    fn a_prompt_cut_anywhere_and_batched_gives_the_same_bits() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 3, WINDOW).unwrap();
        assert_eq!(f.vocab(), VOCAB);
        let mut r = Rng(0x6e6d_6302);
        let (a, b) = (ids(&mut r, 41), ids(&mut r, 23));
        let whole = run(&mut f, &st, &a, 0, &[MAX_ROWS]);
        assert_eq!(f.position(0), 41);
        assert!(whole.iter().all(|&x| f32::from_bits(x).is_finite()), "logits are not finite");
        assert_ne!(whole[..VOCAB], whole[VOCAB..2 * VOCAB], "two rows have the same logits");
        assert_ne!(whole[..VOCAB], whole[40 * VOCAB..], "the first and last rows have the same logits");
        // a new sequence in another slot: one row a call, then uneven slices after a reset
        assert_same("one row a call", &run(&mut f, &st, &a, 1, &[1]), &whole);
        f.reset_slot(&st, 1).unwrap();
        assert_same("slices of 5, 1, 17, 2", &run(&mut f, &st, &a, 1, &[5, 1, 17, 2]), &whole);
        // the same slot again without a reset is a longer sequence, not the same one
        let again = run(&mut f, &st, &a, 1, &[MAX_ROWS]);
        assert_ne!(again, whole, "a second pass over a slot ignored its state");
        // two sequences in one call, the later slot first, against each alone
        f.reset_slot(&st, 0).unwrap();
        let b_alone = run(&mut f, &st, &b, 2, &[MAX_ROWS]);
        let mut both: Vec<u32> = b.clone();
        both.extend_from_slice(&a);
        f.reset_slot(&st, 2).unwrap();
        f.advance(&st, &both, &[b.len(), a.len()], &[2, 0]).unwrap();
        st.sync().unwrap();
        let got = f.logits().to_vec::<u32>().unwrap();
        assert_same("batched: first sequence", &got[..b.len() * VOCAB], &b_alone);
        assert_same("batched: second sequence", &got[b.len() * VOCAB..(b.len() + a.len()) * VOCAB], &whole);
    }

    /// Past 2,048 tokens a row attends to the positions its indexer selects. A 2,300-token prompt in full calls and in
    /// uneven ones gives the same bits for every row, the selecting rows included, and those rows do not see what a
    /// dense row would (a prompt whose first token differs changes them).
    #[test]
    fn a_prompt_past_the_selection_size_cut_anywhere_gives_the_same_bits() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        let mut r = Rng(0x6e6d_6303);
        let a = ids(&mut r, 2300);
        let whole = run(&mut f, &st, &a, 0, &[MAX_ROWS]);
        assert!(whole.iter().all(|&x| f32::from_bits(x).is_finite()), "logits are not finite");
        assert_same("slices of 97, 1, 128, 33, 7", &run(&mut f, &st, &a, 1, &[97, 1, 128, 33, 7]), &whole);
        // the cache is live: another first token moves the last row
        let mut c = a.clone();
        c[0] = (c[0] + 1) % VOCAB as u32;
        f.reset_slot(&st, 1).unwrap();
        let other = run(&mut f, &st, &c, 1, &[MAX_ROWS]);
        assert_ne!(other[2299 * VOCAB..], whole[2299 * VOCAB..], "the last row does not depend on the first token");
    }

    fn fnv64(h: u64, bytes: &[u8]) -> u64 {
        bytes.iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
    }
    fn h_u32(v: &[u32]) -> u64 {
        v.iter().fold(0xcbf29ce484222325, |h, x| fnv64(h, &x.to_le_bytes()))
    }
    fn h_u16(v: &[u16]) -> u64 {
        v.iter().fold(0xcbf29ce484222325, |h, x| fnv64(h, &x.to_le_bytes()))
    }

    /// Golden hashes of the trunk forward on the synthetic three-block trunk ([`small`]: a Gated DeltaProduct mixer with the dense
    /// feed-forward, one alone, the sparse attention with the latent MoE, the final read and the head), no pack needed: every row's
    /// logits and hidden row of a 41-token prompt and of a 2,300-token one (past the 2,048-position selection, so the indexer
    /// selects), then four greedy decode rows after each. Every kernel of the trunk feeds them: the wide residual and its FP8
    /// rounding, GDP prefill and decode, the DSA key and indexer writes, the selection and the attention, the router, the experts
    /// and the combine, the dense MLP, the EXL3 linears and the head. `scripts/gpu_gate.sh` diffs the output against
    /// `testdata/gpu/golden_nemochonk_forward.txt`, so a change meant to keep every bit is caught by name.
    ///
    ///     REXL3_GOLDEN_OUT=testdata/gpu/golden_nemochonk_forward.txt cargo test --release -p gb-model --lib golden_nemochonk_forward_hashes -- --ignored
    #[test]
    #[ignore]
    fn golden_nemochonk_forward_hashes() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let path = std::env::var("REXL3_GOLDEN_OUT").expect("REXL3_GOLDEN_OUT");
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        let mut r = Rng(0x676f_6c64_6677);
        let mut out = String::new();
        for (case, n) in [41usize, 2300].into_iter().enumerate() {
            let a = ids(&mut r, n);
            let logits = run(&mut f, &st, &a, 0, &[MAX_ROWS]);
            let (hidden, last) = run_prompt(&mut f, &st, &a, 1, &[MAX_ROWS]);
            assert_same(&format!("case {case}: the last row of both runs"), &last, &logits[(n - 1) * VOCAB..]);
            out += &format!("case {case} prompt {n} logits {:016x} hidden {:016x}\n", h_u32(&logits), h_u16(&hidden));
            let mut row = logits[(n - 1) * VOCAB..].to_vec();
            for step in 0..4 {
                let t = (0..VOCAB)
                    .max_by(|&i, &j| f32::from_bits(row[i]).total_cmp(&f32::from_bits(row[j])).then(j.cmp(&i)))
                    .unwrap();
                f.advance(&st, &[t as u32], &[1], &[0]).unwrap();
                st.sync().unwrap();
                row = f.logits().to_vec::<u32>().unwrap()[..VOCAB].to_vec();
                let hid = f.hidden().to_vec::<u16>().unwrap()[..dim()].to_vec();
                out += &format!("case {case} decode {step} token {t} logits {:016x} hidden {:016x}\n", h_u32(&row), h_u16(&hid));
            }
            f.reset_slot(&st, 0).unwrap();
            f.reset_slot(&st, 1).unwrap();
        }
        std::fs::write(path, out).unwrap();
    }

    /// [`golden_nemochonk_forward_hashes`] at the 422B model's widths, against `testdata/gpu/golden_nemochonk_flash_forward.txt`.
    #[test]
    #[ignore]
    fn golden_nemochonk_flash_forward_hashes() {
        on_flash(golden_nemochonk_forward_hashes)
    }

    /// Every row's hidden row (what the head reads) and the logits of the last row, for one sequence in `slot` cut into
    /// calls of the sizes in `cuts` (repeated); a call of more than [`MAX_ROWS`] rows keeps the last row's logits or none,
    /// as a prompt call does.
    pub(crate) fn run_prompt(f: &mut Forward, st: &Stream, ids: &[u32], slot: usize, cuts: &[usize]) -> (Vec<u16>, Vec<u32>) {
        let (mut hidden, mut last) = (Vec::new(), Vec::new());
        let (mut at, mut c) = (0, 0);
        while at < ids.len() {
            let n = cuts[c % cuts.len()].min(ids.len() - at);
            let end = at + n == ids.len();
            let head = if n <= MAX_ROWS && !end {
                Head::All
            } else if end {
                Head::Last
            } else {
                Head::Skip
            };
            f.advance_with(st, &ids[at..at + n], &[n], &[slot], head).unwrap();
            st.sync().unwrap();
            // the call's rows alone: the buffer holds 4,096, and one-row calls would spend minutes reading them back
            let from = hidden.len();
            hidden.resize(from + n * dim(), 0u16);
            f.hidden().download_range(0, &mut hidden[from..]).unwrap();
            if end {
                last = f.logits().to_vec::<u32>().unwrap()[..VOCAB].to_vec();
            }
            at += n;
            c += 1;
        }
        (hidden, last)
    }

    /// The logits of `n` decoded rows after a prompt (one row a call, every row's own token), which read the state the prompt left.
    pub(crate) fn decode_after(f: &mut Forward, st: &Stream, slot: usize, toks: &[u32]) -> Vec<u32> {
        let mut out = Vec::new();
        for &t in toks {
            f.advance(st, &[t], &[1], &[slot]).unwrap();
            st.sync().unwrap();
            out.extend_from_slice(&f.logits().to_vec::<u32>().unwrap()[..VOCAB]);
        }
        out
    }

    /// A prompt call of up to 4,096 rows (the routed experts' grouped path at that row count, the large-row linear, the
    /// attention in pieces of 128) gives every row the bits of 128-row calls: the hidden rows, the last row's logits, and
    /// the state (the decoded rows after it), for calls of 1,024 and 4,096 rows and uneven cuts, past the selection size, for
    /// a sequence alone and beside another in one call.
    #[test]
    fn a_prompt_in_calls_of_up_to_4096_rows_gives_the_bits_of_128_row_calls() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut r = Rng(0x6e6d_6305);
        let (a, b, tail) = (ids(&mut r, 2300), ids(&mut r, 700), ids(&mut r, 3));
        let mut f = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        let (want_h, want_l) = run_prompt(&mut f, &st, &a, 0, &[MAX_ROWS]);
        let want_d = decode_after(&mut f, &st, 0, &tail);
        assert!(want_l.iter().all(|&x| f32::from_bits(x).is_finite()), "logits are not finite");
        let mut b_ref = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        let (b_h, _) = run_prompt(&mut b_ref, &st, &b, 1, &[MAX_ROWS]);
        for call_rows in [1024, PREFILL_MAX_ROWS] {
            let mut g = Forward::with_call_rows(&cfg, &w, 2, WINDOW, call_rows).unwrap();
            assert_eq!(g.call_rows(), call_rows);
            for cuts in [vec![call_rows], vec![call_rows - 24, 37, 129, 1, call_rows], vec![MAX_ROWS], vec![1]] {
                g.reset_slot(&st, 0).unwrap();
                let what = format!("calls of up to {call_rows} rows cut {cuts:?}");
                let (h, l) = run_prompt(&mut g, &st, &a, 0, &cuts);
                assert_eq!(h, want_h, "{what}: hidden rows");
                assert_same(&format!("{what}: last row"), &l, &want_l);
                assert_same(&format!("{what}: decoded after"), &decode_after(&mut g, &st, 0, &tail), &want_d);
            }
            // two sequences in one call (b in slot 1 first), against each alone
            g.reset_slot(&st, 0).unwrap();
            g.reset_slot(&st, 1).unwrap();
            let first = 1024.min(call_rows) - b.len();
            let mut both = b.clone();
            both.extend_from_slice(&a[..first]);
            g.advance_with(&st, &both, &[b.len(), first], &[1, 0], Head::Skip).unwrap();
            st.sync().unwrap();
            let h = g.hidden().to_vec::<u16>().unwrap();
            assert_eq!(h[..b.len() * dim()], b_h[..], "batched: first sequence");
            assert_eq!(h[b.len() * dim()..(b.len() + first) * dim()], want_h[..first * dim()], "batched: second sequence");
            let (rest_h, l) = run_prompt(&mut g, &st, &a[first..], 0, &[call_rows]);
            assert_eq!(rest_h, want_h[first * dim()..], "batched, then the rest: hidden rows");
            assert_same("batched, then the rest: last row", &l, &want_l);
        }
        // every row's logits are a call of at most 128 rows; any call is at most the forward's rows
        let mut g = Forward::with_call_rows(&cfg, &w, 1, WINDOW, 1024).unwrap();
        let e = g.advance(&st, &a[..129], &[129], &[0]).err().unwrap().to_string();
        assert!(e.contains("129 rows with every row's logits"), "{e}");
        let e = g.advance_with(&st, &a[..1025], &[1025], &[0], Head::Skip).err().unwrap().to_string();
        assert!(e.contains("a call takes 1 to 1024 rows"), "{e}");
        assert!(Forward::with_call_rows(&cfg, &w, 1, WINDOW, 4097).err().unwrap().to_string().contains("calls of 4097 rows"));
        // equal bits do not show which way a call went: the 422B model's took the banded linears and the wide tile, Nano's neither
        let [banded, heads16, _] = Path::uses();
        assert_eq!((banded > 0, heads16 > 0), (FLASH.get(), FLASH.get()));
    }

    /// The memory model prices a prompt row's call buffers at `memory::scratch_row_allowance` (Nano's is
    /// `memory::SCRATCH_ROW_ALLOWANCE`): what a forward of 4,096-row calls
    /// allocates beyond one of 128-row calls (its call buffers, the experts' scratch, the recurrence's and the linears'
    /// workspaces; the shapes are the model's) is within it, measured as the device's free bytes.
    #[test]
    fn the_call_buffers_of_long_prompt_calls_are_within_the_priced_allowance() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let free = || gb_cuda::rt::mem_info().unwrap().0 as u64;
        let taken = |rows: usize| {
            let before = free();
            let f = Forward::with_call_rows(&cfg, &w, 1, WINDOW, rows).unwrap();
            let after = free();
            drop(f);
            before - after
        };
        let (small_calls, long_calls) = (taken(MAX_ROWS), taken(PREFILL_MAX_ROWS));
        let per_row = (long_calls - small_calls) / (PREFILL_MAX_ROWS - MAX_ROWS) as u64;
        eprintln!("call buffers: {small_calls} B at {MAX_ROWS} rows, {long_calls} B at {PREFILL_MAX_ROWS}: {per_row} B a row");
        let priced = super::super::memory::scratch_row_allowance(&cfg, &Share::whole(&cfg));
        assert!(per_row <= priced, "{per_row} B a row, {priced} priced");
    }

    #[test]
    fn calls_and_weights_that_do_not_fit_are_refused_by_name() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        {
            let mut f = Forward::new(&cfg, &w, 2, 256).unwrap();
            let e = |r: R<()>| r.unwrap_err().to_string();
            assert!(e(f.advance(&st, &[], &[], &[])).contains("1 to 128 rows"));
            assert!(e(f.advance(&st, &[1, 2], &[1], &[0])).contains("2 rows in 1 sequences"));
            assert!(e(f.advance(&st, &[VOCAB as u32], &[1], &[0])).contains("outside the vocabulary"));
            assert!(e(f.advance(&st, &[1], &[1], &[2])).contains("slot 2 of 2"));
            assert!(e(f.advance(&st, &[1, 2], &[1, 1], &[1, 1])).contains("slot 1 is named twice"));
            assert!(e(f.reset_slot(&st, 5)).contains("slot 5 of 2"));
            // the window: 256 rows fit, one more does not, and a refused call moves nothing
            let ids = vec![3u32; 128];
            f.advance(&st, &ids, &[128], &[0]).unwrap();
            f.advance(&st, &ids, &[128], &[0]).unwrap();
            st.sync().unwrap();
            assert!(e(f.advance(&st, &[1], &[1], &[0])).contains("slot 0 holds 256 rows and 1 more pass its window of 256"));
            assert_eq!((f.position(0), f.position(1)), (256, 0));
        }
        assert!(Forward::new(&cfg, &w, 0, 256).err().unwrap().to_string().contains("0 sequence slots"));
        // a block short, a wrong width, and a mixer of the other kind
        let mut short = cfg.clone();
        short.blocks.pop();
        assert!(Forward::new(&short, &w, 1, 256).err().unwrap().to_string().contains("3 blocks of weights for 2"));
        let mut wide = cfg.clone();
        wide.dense_hidden = 8192;
        let e = Forward::new(&wide, &w, 1, 256).err().unwrap().to_string();
        assert!(e.contains("block 0: dense feed-forward: w1 is 3072 -> 12288"), "{e}");
        let mut other = cfg.clone();
        other.blocks[1].mixer = MixerKind::Dsa;
        let e = Forward::new(&other, &w, 1, 256).err().unwrap().to_string();
        assert!(e.contains("block 1: the mixer's weights are not the configuration's kind"), "{e}");
    }

    /// The indexer's query weight is the stored value rounded to E4M3 under its block scale.
    #[test]
    fn the_indexer_query_weight_is_rounded_as_the_model_serves_it() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let mut stored = vec![0u16; IDX_Q * dim()];
        // 0.3 under scale 1/16: 4.8 rounds to 5 (steps of 0.5 between 4 and 8), so 0.3125
        stored[0] = f32_to_bf16(0.3);
        // past the clamp: 448 * scale
        stored[1] = f32_to_bf16(100.0);
        stored[dim() + 32] = f32_to_bf16(-0.3);
        let mut scales = vec![0.0625f32; IDX_Q * (dim() / 32)];
        scales[dim() / 32 + 1] = 0.125;
        let (sd, cd) = (DevBuf::from_slice(&stored).unwrap(), DevBuf::from_slice(&scales).unwrap());
        let got: Vec<u16> = served_wq_b("t", &sd, &cd, IDX_Q, dim()).unwrap().to_vec().unwrap();
        let f = |v: u16| f32::from_bits((v as u32) << 16);
        assert_eq!((f(got[0]), f(got[1]), f(got[2])), (0.3125, 28.0, 0.0));
        // -0.3 under 1/8: -2.4 rounds to -2.5 (steps of 0.25 between 2 and 4), so -0.3125
        assert_eq!(f(got[dim() + 32]), -0.3125);
        scales[7] = 0.3;
        let bad = DevBuf::from_slice(&scales).unwrap();
        assert!(served_wq_b("t", &sd, &bad, IDX_Q, dim())
            .err()
            .unwrap()
            .to_string()
            .contains("not a positive normal power of two"));
    }
    /// The seven-sublayer bring-up pack through the loader and this forward, when `NEMOCHONK_TRUNC7_PACK_GPU` names it:
    /// every sublayer kind of the model on a pack's own tensors. The logits are finite, differ from row to row, and are
    /// the same bits one row a call. (The pack's weights are synthetic: this is a boot, not a quality check.)
    #[test]
    fn the_bring_up_pack_runs_when_present() {
        let Some(dir) = std::env::var_os("NEMOCHONK_TRUNC7_PACK_GPU") else {
            eprintln!("NEMOCHONK_TRUNC7_PACK_GPU is not set: not run");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        let pack = crate::pack::Pack::open(&dir).unwrap();
        let mut ctx = crate::loadctx::LoadCtx::new(crate::loadctx::LoadMode::Pipeline);
        let w = NemoChonkWeights::load(&mut ctx, &pack, &cfg).unwrap();
        ctx.finish().unwrap();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 2, 4096).unwrap();
        let vocab = f.vocab();
        let mut r = Rng(0x6e6d_6304);
        let ids: Vec<u32> = (0..48).map(|_| (r.next() % vocab as u64) as u32).collect();
        let t0 = std::time::Instant::now();
        f.advance(&st, &ids, &[ids.len()], &[0]).unwrap();
        st.sync().unwrap();
        let whole: Vec<u32> = f.logits().to_vec::<u32>().unwrap()[..ids.len() * vocab].to_vec();
        eprintln!("bring-up pack: 48 rows in one call, {:.1} ms (first call)", t0.elapsed().as_secs_f64() * 1e3);
        assert!(whole.iter().all(|&x| f32::from_bits(x).is_finite()), "logits are not finite");
        assert_ne!(whole[..vocab], whole[vocab..2 * vocab], "two rows have the same logits");
        let t0 = std::time::Instant::now();
        for (i, &t) in ids.iter().enumerate() {
            f.advance(&st, &[t], &[1], &[1]).unwrap();
            st.sync().unwrap();
            let row = f.logits().to_vec::<u32>().unwrap();
            assert_eq!(row[..vocab], whole[i * vocab..(i + 1) * vocab], "row {i} one row a call");
        }
        eprintln!(
            "bring-up pack: 48 one-row calls with the logits read back, {:.2} ms a row",
            t0.elapsed().as_secs_f64() * 1e3 / 48.0
        );
        let top: Vec<usize> = (0..4)
            .map(|i| {
                let row = &whole[i * vocab..(i + 1) * vocab];
                (0..vocab).max_by(|&a, &b| f32::from_bits(row[a]).total_cmp(&f32::from_bits(row[b]))).unwrap()
            })
            .collect();
        eprintln!("bring-up pack: argmax of the first four rows {top:?}");
    }
    /// The probe changes no bit and names every value of every block.
    #[test]
    fn the_probe_keeps_every_step_and_moves_no_bit() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        let a = ids(&mut Rng(0x6e6d_6305), 9);
        let plain = run(&mut f, &st, &a, 0, &[MAX_ROWS]);
        f.probe(true);
        let probed = run(&mut f, &st, &a, 1, &[MAX_ROWS]);
        assert_same("probed", &probed, &plain);
        let p = f.take_probe();
        let names: Vec<&str> = p.iter().map(|(n, _)| n.as_str()).collect();
        let want = [
            "in",
            "b0.read_a",
            "b0.mixed",
            "s00",
            "b0.read_c",
            "b0.upd",
            "s01",
            "b1.read_a",
            "b1.mixed",
            "s02",
            "b2.read_a",
            "b2.read_b",
            "b2.mixed",
            "s03",
            "b2.read_c",
            "b2.upd",
            "b2.ext",
            "s04",
            "hidden",
            "logits",
        ];
        assert_eq!(names, want);
        for (n, v) in &p {
            let per_row = if n == "in" || n.starts_with('s') {
                3 * dim()
            } else if n == "logits" {
                VOCAB
            } else {
                dim()
            };
            assert_eq!(v.len(), 9 * per_row, "{n}");
            assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|&x| x != 0.0), "{n} is zero or not finite");
        }
        let logits: Vec<u32> = p.last().unwrap().1.iter().map(|x| x.to_bits()).collect();
        assert_same("probe logits", &logits, &plain);
        assert!(f.take_probe().is_empty());
    }

    /// The dump for the comparison with the teacher, when asked: `NEMOCHONK_DUMP_PACK` (a pack folder),
    /// `NEMOCHONK_DUMP_IDS` (token ids, u32 little-endian, the sequences one after another), `NEMOCHONK_DUMP_LENS` (their
    /// lengths, comma-separated; each starts at position 0) and `NEMOCHONK_DUMP_OUT` (a folder). Appends every probe value
    /// to `<name>.f32` (little-endian, rows in order; 128 rows a call) and writes `index.json`.
    #[test]
    fn dump_for_the_teacher_comparison_when_asked() {
        use std::io::Write;
        let var = std::env::var_os;
        let (Some(pack), Some(ids), Some(lens), Some(out)) =
            (var("NEMOCHONK_DUMP_PACK"), var("NEMOCHONK_DUMP_IDS"), var("NEMOCHONK_DUMP_LENS"), var("NEMOCHONK_DUMP_OUT"))
        else {
            eprintln!("NEMOCHONK_DUMP_PACK, _IDS, _LENS and _OUT are not set: not run");
            return;
        };
        let (dir, out) = (std::path::PathBuf::from(pack), std::path::PathBuf::from(out));
        let raw = std::fs::read(&ids).unwrap();
        let ids: Vec<u32> = raw.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let lens: Vec<usize> = lens.to_str().unwrap().split(',').map(|l| l.trim().parse().unwrap()).collect();
        assert_eq!(lens.iter().sum::<usize>(), ids.len(), "the lengths do not add up to the ids");
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        let pack = crate::pack::Pack::open(&dir).unwrap();
        let mut ctx = crate::loadctx::LoadCtx::new(crate::loadctx::LoadMode::Pipeline);
        let w = NemoChonkWeights::load(&mut ctx, &pack, &cfg).unwrap();
        ctx.finish().unwrap();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 1, *lens.iter().max().unwrap()).unwrap();
        f.probe(true);
        // `NEMOCHONK_DUMP_INNER`: the mixers' own steps too
        f.probe_inner = var("NEMOCHONK_DUMP_INNER").is_some();
        std::fs::create_dir_all(&out).unwrap();
        let mut files: Vec<(String, std::io::BufWriter<std::fs::File>, usize)> = Vec::new();
        let mut at = 0;
        for &len in &lens {
            f.reset_slot(&st, 0).unwrap();
            for chunk in ids[at..at + len].chunks(MAX_ROWS) {
                f.advance(&st, chunk, &[chunk.len()], &[0]).unwrap();
                for (i, (name, v)) in f.take_probe().into_iter().enumerate() {
                    if files.len() <= i {
                        let file = std::fs::File::create(out.join(format!("{name}.f32"))).unwrap();
                        files.push((name.clone(), std::io::BufWriter::new(file), v.len() / chunk.len()));
                    }
                    assert_eq!(files[i].0, name);
                    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    files[i].1.write_all(&bytes).unwrap();
                }
            }
            at += len;
        }
        let mut index = Vec::new();
        for (name, file, width) in &mut files {
            file.flush().unwrap();
            index.push(format!("    {{\"name\": \"{name}\", \"rows\": {}, \"width\": {width}}}", ids.len()));
        }
        let json = format!(
            "{{\n  \"tokens\": {},\n  \"lens\": {:?},\n  \"vocab\": {},\n  \"values\": [\n{}\n  ]\n}}\n",
            ids.len(),
            lens,
            f.vocab(),
            index.join(",\n")
        );
        std::fs::write(out.join("index.json"), json).unwrap();
        eprintln!("dump: {} values of {} tokens in {}", files.len(), ids.len(), out.display());
    }

    /// A real pack's prompt in calls over 128 rows gives the bits of calls of at most 128: every hidden row, the last row's logits, and
    /// the logits of 16 decoded rows after it (so the state, the history and the cache rows are the same). When `NEMOCHONK_LONG_PACK`
    /// (a pack) and `NEMOCHONK_LONG_IDS` (raw little-endian u32) name the inputs.
    #[test]
    fn a_packs_long_calls_equal_its_short_ones_when_asked() {
        let var = std::env::var_os;
        let (Some(dir), Some(ids)) = (var("NEMOCHONK_LONG_PACK"), var("NEMOCHONK_LONG_IDS")) else {
            eprintln!("NEMOCHONK_LONG_PACK and NEMOCHONK_LONG_IDS are not set: not run");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let raw = std::fs::read(ids).unwrap();
        let ids: Vec<u32> = raw.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let (prompt, tail) = ids.split_at(ids.len() - 16);
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        let pack = crate::pack::Pack::open(&dir).unwrap();
        let mut ctx = crate::loadctx::LoadCtx::new(crate::loadctx::LoadMode::Pipeline);
        let w = NemoChonkWeights::load(&mut ctx, &pack, &cfg).unwrap();
        ctx.finish().unwrap();
        let st = Stream::new().unwrap();
        let mut f = Forward::with_call_rows(&cfg, &w, 1, ids.len(), PREFILL_MAX_ROWS).unwrap();
        let mut take = |cuts: &[usize]| {
            f.reset_slot(&st, 0).unwrap();
            // the geometry of the pack, for the helpers that size a hidden row
            FLASH.set(cfg.geom == Geom::FLASH);
            let (hidden, last) = run_prompt(&mut f, &st, prompt, 0, cuts);
            (hidden, last, run(&mut f, &st, tail, 0, &[1]))
        };
        let short = take(&[MAX_ROWS]);
        for cuts in [&[129usize][..], &[1000, 37, 512], &[2048], &[4096]] {
            let long = take(cuts);
            assert!(short.0 == long.0, "calls of {cuts:?}: a hidden row differs");
            assert_same(&format!("calls of {cuts:?}: the last row"), &short.1, &long.1);
            assert_same(&format!("calls of {cuts:?}: the decoded rows"), &short.2, &long.2);
        }
        FLASH.set(false);
        eprintln!("long calls: {} prompt rows and {} decoded rows, 4 cuts equal calls of {MAX_ROWS}", prompt.len(), tail.len());
    }

    /// Every probed value of a prompt, row by row, with the calls cut as `cuts`.
    fn probed(f: &mut Forward, st: &Stream, ids: &[u32], slot: usize, cuts: &[usize]) -> Vec<(String, Vec<f32>)> {
        f.reset_slot(st, slot).unwrap();
        f.probe(true);
        let mut all: Vec<(String, Vec<f32>)> = Vec::new();
        let (mut at, mut c) = (0, 0);
        while at < ids.len() {
            let n = cuts[c % cuts.len()].min(ids.len() - at);
            f.advance(st, &ids[at..at + n], &[n], &[slot]).unwrap();
            for (i, (name, v)) in f.take_probe().into_iter().enumerate() {
                if all.len() <= i {
                    all.push((name, v));
                } else {
                    all[i].1.extend(v);
                }
            }
            at += n;
            c += 1;
        }
        f.probe(false);
        all
    }

    /// Step by step, no value of any row depends on where the calls are cut: names the first step and row that does.
    #[test]
    fn no_step_of_any_block_depends_on_the_cut() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        f.probe_inner = true;
        let a = ids(&mut Rng(0x6e6d_6302), 300);
        let whole = probed(&mut f, &st, &a, 0, &[MAX_ROWS]);
        for cuts in [&[5usize, 1, 17, 2][..], &[97, 1, 128, 33][..], &[1][..]] {
            let cut = probed(&mut f, &st, &a, 1, cuts);
            for ((name, x), (_, y)) in whole.iter().zip(&cut) {
                let width = x.len() / a.len();
                if let Some(i) = (0..x.len()).find(|&i| x[i].to_bits() != y[i].to_bits()) {
                    panic!(
                        "cuts {cuts:?}: {name} differs first at row {} element {}: {:e} != {:e}",
                        i / width,
                        i % width,
                        y[i],
                        x[i]
                    );
                }
            }
        }
    }
    /// The MoE of the pack's last block alone, on the teacher's own streams, when asked: `NEMOCHONK_ISO_PACK` (a pack
    /// folder) and `NEMOCHONK_ISO_TEACHER` (the folder holding `out/streams/sNN.f32`, f32 `[tokens][3][3072]`). The
    /// shortcut read takes the teacher's streams before the block's mixer wrote, the feed-forward read those after it,
    /// and the result is compared with the teacher's streams after the MoE: what is left is this sublayer's own error.
    #[test]
    fn the_moe_alone_on_the_teachers_streams_when_asked() {
        let (Some(pack), Some(teacher)) = (std::env::var_os("NEMOCHONK_ISO_PACK"), std::env::var_os("NEMOCHONK_ISO_TEACHER"))
        else {
            eprintln!("NEMOCHONK_ISO_PACK and NEMOCHONK_ISO_TEACHER are not set: not run");
            return;
        };
        let (dir, teacher) = (std::path::PathBuf::from(pack), std::path::PathBuf::from(teacher));
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        let pack = crate::pack::Pack::open(&dir).unwrap();
        let mut ctx = crate::loadctx::LoadCtx::new(crate::loadctx::LoadMode::Pipeline);
        let w = NemoChonkWeights::load(&mut ctx, &pack, &cfg).unwrap();
        ctx.finish().unwrap();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 1, 256).unwrap();
        let bi = cfg.blocks.len() - 1;
        let (mixer_sub, ffn_sub) = (cfg.blocks[bi].mixer_sublayer, cfg.blocks[bi].ffn.unwrap().1);
        let Some(FfnWeights::Moe(m)) = &w.blocks[bi].ffn else { panic!("the last block has no MoE") };
        let load = |sub: usize| -> Vec<u16> {
            let raw = std::fs::read(teacher.join(format!("out/streams/s{sub:02}.f32"))).unwrap();
            raw.chunks_exact(4)
                .map(|b| {
                    let bits = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    assert_eq!(bits & 0xffff, 0, "a teacher stream value is not a BF16 value");
                    (bits >> 16) as u16
                })
                .collect()
        };
        let (before, after, want) = (load(mixer_sub - 1), load(mixer_sub), load(ffn_sub));
        let row = STREAMS * cfg.geom.dim;
        let tokens = before.len() / row;
        let val = |v: u16| f32::from_bits((v as u32) << 16) as f64;
        // per stream: squared error and reference of the streams, and of the sublayer's own change to them
        let (mut e, mut r, mut de, mut dr) = ([0f64; 3], [0f64; 3], [0f64; 3], [0f64; 3]);
        let eps = cfg.norm_eps;
        for at in (0..tokens).step_by(MAX_ROWS) {
            let rows = MAX_ROWS.min(tokens - at);
            let span = at * row..(at + rows) * row;
            let state = &f.blocks[bi];
            let (sc, fr, fw) = (state.shortcut.unwrap(), state.ffn_read.unwrap(), state.ffn_write.unwrap());
            let wk = &mut f.work;
            wk.streams.upload(&before[span.clone()]).unwrap();
            let rb =
                wres::Read { factor: sc, weight: &m.shortcut_read.as_ref().unwrap().norm, eps, fp8: false, out: &mut wk.read_b };
            wres::step_for(cfg.geom, &st, &mut wk.streams, rows, None, &mut [rb]).unwrap();
            st.sync().unwrap();
            wk.streams.upload(&after[span.clone()]).unwrap();
            let rc = wres::Read { factor: fr, weight: &m.read.norm, eps, fp8: cfg.fp8_linears, out: &mut wk.read_c };
            wres::step_for(cfg.geom, &st, &mut wk.streams, rows, None, &mut [rc]).unwrap();
            let experts = state.experts.as_ref().unwrap();
            let mut b = MoeBufs {
                logits: &mut wk.logits,
                pick: &mut wk.pick,
                weights: &mut wk.weights,
                z: &mut wk.z,
                pairs: &mut wk.expert_y,
                zn: &mut wk.zn,
                hidden: &mut wk.hidden,
                hidden_act: &mut wk.hidden_act,
                lin_ws: &mut wk.lin_ws,
            };
            let k = MoeRun { cfg: &cfg, m, experts, gather: &*f.gather };
            let scratch = f.expert_scratch.as_mut().unwrap();
            k.run(&st, &wk.read_b, &wk.read_c, &mut b, scratch, &mut wk.update, &mut wk.extra, rows).unwrap();
            let write = wres::Write { update: &wk.update, extra: Some(&wk.extra), gain: fw.gain, retention: fw.retention };
            wres::step_for(cfg.geom, &st, &mut wk.streams, rows, Some(&write), &mut []).unwrap();
            st.sync().unwrap();
            let got: Vec<u16> = wk.streams.to_vec().unwrap();
            for (i, j) in span.enumerate() {
                let s = (i % row) / cfg.geom.dim;
                let (g, t, a) = (val(got[i]), val(want[j]), val(after[j]));
                e[s] += (g - t) * (g - t);
                r[s] += t * t;
                de[s] += (g - t) * (g - t);
                dr[s] += (t - a) * (t - a);
            }
        }
        for s in 0..3 {
            eprintln!(
                "moe alone, stream {s}: relative L2 of the streams after it {:.3e}; of its own change {:.3e} (change norm {:.1})",
                (e[s] / r[s]).sqrt(),
                (de[s] / dr[s]).sqrt(),
                dr[s].sqrt()
            );
        }
    }
    /// Each BF16 linear of the forward gives a row the same bits at any row count (the library GEMM behind
    /// `mla_gated::bf16_linear` does not, above four rows), and its cost at a full call is printed beside the GEMM's.
    #[test]
    fn a_bf16_linear_row_is_the_same_at_any_row_count() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let st = Stream::new().unwrap();
        let mut r = Rng(0x6e6d_6310);
        let xh: Vec<u16> = (0..MAX_ROWS * dim()).map(|_| f32_to_bf16(r.uniform(-1.0, 1.0))).collect();
        let x = DevBuf::from_slice(&xh).unwrap();
        let cfg = model();
        let (heads, iq) = (cfg.geom.gdp_heads, index_q(&cfg.dsa));
        let mut sums = DevBuf::zeroed(MAX_ROWS * iq * 4).unwrap();
        let (mut fixed_us, mut gemm_us) = (0.0, 0.0);
        for n in [heads, heads * gdp::UPDATES, iq, nck_dsa::ID, cfg.dsa.index_heads] {
            let w = bf16_buf(&mut r, n * dim(), 0.05);
            let mut y = DevBuf::zeroed(MAX_ROWS * n * 2).unwrap();
            let mut one = Vec::new();
            for row in 0..MAX_ROWS {
                let xr = DevBuf::from_slice(&xh[row * dim()..(row + 1) * dim()]).unwrap();
                bf16_linear(&st, &xr, &w, &mut y, &mut sums, 1, dim(), n).unwrap();
                st.sync().unwrap();
                one.extend_from_slice(&y.to_vec::<u16>().unwrap()[..n]);
            }
            for m in [2usize, 3, 4, 5, 7, 8, 9, 16, 17, 33, 64, 97, 127, 128] {
                bf16_linear(&st, &x, &w, &mut y, &mut sums, m, dim(), n).unwrap();
                st.sync().unwrap();
                let got = y.to_vec::<u16>().unwrap();
                assert_eq!(&got[..m * n], &one[..m * n], "{}->{n} at {m} rows", dim());
            }
            // each kernel once to warm (the library creates its handle on first use), then the mean of 200 full calls
            // of each, synchronised once at the end
            let reps = 200;
            for (pass, gemm) in [(0, false), (0, true), (1, false), (1, true)] {
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    if gemm {
                        mla_gated::bf16_linear(&x, &w, &mut y, MAX_ROWS, dim(), n, &st).unwrap();
                    } else {
                        bf16_linear(&st, &x, &w, &mut y, &mut sums, MAX_ROWS, dim(), n).unwrap();
                    }
                }
                st.sync().unwrap();
                let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
                if pass == 0 {
                    continue;
                }
                let name = if gemm { "library GEMM" } else { "fixed order" };
                eprintln!("bf16 linear {}->{n}, {MAX_ROWS} rows, {name}: {us:.1} us a call", dim());
                if gemm {
                    gemm_us += us
                } else {
                    fixed_us += us
                }
            }
        }
        eprintln!("the five BF16 linears at {MAX_ROWS} rows, summed: fixed order {fixed_us:.1} us, library GEMM {gemm_us:.1} us");
    }

    /// Every dense feed-forward of the pack alone, on the teacher's own streams, when asked (the variables of the MoE
    /// run): the teacher's streams after the block's mixer in, compared with its streams after the feed-forward.
    #[test]
    fn the_dense_alone_on_the_teachers_streams_when_asked() {
        let (Some(pack), Some(teacher)) = (std::env::var_os("NEMOCHONK_ISO_PACK"), std::env::var_os("NEMOCHONK_ISO_TEACHER"))
        else {
            eprintln!("NEMOCHONK_ISO_PACK and NEMOCHONK_ISO_TEACHER are not set: not run");
            return;
        };
        let (dir, teacher) = (std::path::PathBuf::from(pack), std::path::PathBuf::from(teacher));
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        let pack = crate::pack::Pack::open(&dir).unwrap();
        let mut ctx = crate::loadctx::LoadCtx::new(crate::loadctx::LoadMode::Pipeline);
        let w = NemoChonkWeights::load(&mut ctx, &pack, &cfg).unwrap();
        ctx.finish().unwrap();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 1, 256).unwrap();
        let load = |sub: usize| -> Vec<u16> {
            let raw = std::fs::read(teacher.join(format!("out/streams/s{sub:02}.f32"))).unwrap();
            raw.chunks_exact(4).map(|b| (u32::from_le_bytes([b[0], b[1], b[2], b[3]]) >> 16) as u16).collect()
        };
        let val = |v: u16| f32::from_bits((v as u32) << 16) as f64;
        let row = STREAMS * cfg.geom.dim;
        for (bi, b) in cfg.blocks.iter().enumerate() {
            let (Some((FfnKind::Dense, ffn_sub)), Some(FfnWeights::Dense(m))) = (b.ffn, &w.blocks[bi].ffn) else { continue };
            let (after, want) = (load(b.mixer_sublayer), load(ffn_sub));
            let tokens = after.len() / row;
            let (mut e, mut r, mut dr) = ([0f64; 3], [0f64; 3], [0f64; 3]);
            let mut worst = (0f64, 0usize);
            for at in (0..tokens).step_by(MAX_ROWS) {
                let rows = MAX_ROWS.min(tokens - at);
                let span = at * row..(at + rows) * row;
                let (fr, fw) = (f.blocks[bi].ffn_read.unwrap(), f.blocks[bi].ffn_write.unwrap());
                let wk = &mut f.work;
                wk.streams.upload(&after[span.clone()]).unwrap();
                let rc =
                    wres::Read { factor: fr, weight: &m.read.norm, eps: cfg.norm_eps, fp8: cfg.fp8_linears, out: &mut wk.read_c };
                wres::step_for(cfg.geom, &st, &mut wk.streams, rows, None, &mut [rc]).unwrap();
                let (h, ha) = (&mut wk.hidden, &mut wk.hidden_act);
                mlp(cfg.geom, &st, &m.w1, &m.w2, &wk.read_c, h, ha, &mut wk.update, &mut wk.lin_ws, rows, mlp_mode(&cfg))
                    .unwrap();
                let write = wres::Write { update: &wk.update, extra: None, gain: fw.gain, retention: fw.retention };
                wres::step_for(cfg.geom, &st, &mut wk.streams, rows, Some(&write), &mut []).unwrap();
                st.sync().unwrap();
                let got: Vec<u16> = wk.streams.to_vec().unwrap();
                for (i, j) in span.enumerate() {
                    let s = (i % row) / cfg.geom.dim;
                    let (g, t, a) = (val(got[i]), val(want[j]), val(after[j]));
                    e[s] += (g - t) * (g - t);
                    r[s] += t * t;
                    dr[s] += (t - a) * (t - a);
                    if (g - t).abs() > worst.0 {
                        worst = ((g - t).abs(), j);
                    }
                }
            }
            for s in 0..3 {
                eprintln!(
                    "dense alone s{ffn_sub:02}, stream {s}: relative L2 of the streams after it {:.3e}; of its own change {:.3e} (change norm {:.1})",
                    (e[s] / r[s]).sqrt(),
                    (e[s] / dr[s]).sqrt(),
                    dr[s].sqrt()
                );
            }
            eprintln!(
                "dense alone s{ffn_sub:02}: gain {:?}; worst element {:.3e} at token {} stream {} dim {}",
                f.blocks[bi].ffn_write.unwrap().gain,
                worst.0,
                worst.1 / row,
                (worst.1 % row) / cfg.geom.dim,
                worst.1 % cfg.geom.dim
            );
        }
    }

    /// The first dense feed-forward one step at a time against the teacher's own inner values, when asked
    /// (`NEMOCHONK_ISO_PACK`, `NEMOCHONK_ISO_INNER` = the teacher's `s01` folder): each step is fed the TEACHER's input,
    /// so a step's figure is that step's own difference; the last line is the chain on our own values.
    #[test]
    fn the_first_dense_step_by_step_against_the_teacher_when_asked() {
        let (Some(pack), Some(inner)) = (std::env::var_os("NEMOCHONK_ISO_PACK"), std::env::var_os("NEMOCHONK_ISO_INNER")) else {
            eprintln!("NEMOCHONK_ISO_PACK and NEMOCHONK_ISO_INNER are not set: not run");
            return;
        };
        let (dir, inner) = (std::path::PathBuf::from(pack), std::path::PathBuf::from(inner));
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        let pack = crate::pack::Pack::open(&dir).unwrap();
        let mut ctx = crate::loadctx::LoadCtx::new(crate::loadctx::LoadMode::Pipeline);
        let w = NemoChonkWeights::load(&mut ctx, &pack, &cfg).unwrap();
        ctx.finish().unwrap();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 1, 256).unwrap();
        let load = |name: &str| -> Vec<u16> {
            let raw = std::fs::read(inner.join(name)).unwrap();
            raw.chunks_exact(4).map(|b| (u32::from_le_bytes([b[0], b[1], b[2], b[3]]) >> 16) as u16).collect()
        };
        let val = |v: u16| f32::from_bits((v as u32) << 16) as f64;
        let bi = cfg.blocks.iter().position(|b| matches!(b.ffn, Some((FfnKind::Dense, _)))).unwrap();
        let Some(FfnWeights::Dense(m)) = &w.blocks[bi].ffn else { unreachable!() };
        let hid = cfg.dense_hidden;
        let (t_c16, t_c, t_w1, t_a8, t_w2) =
            (load("read_c_bf16.f32"), load("read_c.f32"), load("mlp_w1.f32"), load("mlp_act8.f32"), load("mlp_w2.f32"));
        let tokens = t_c.len() / cfg.geom.dim;
        // name -> (squared error, squared reference, values that differ, values)
        let mut acc: Vec<(&str, f64, f64, usize, usize)> = Vec::new();
        let mut add = |name: &'static str, got: &[u16], want: &[u16]| {
            let k = match acc.iter().position(|a| a.0 == name) {
                Some(k) => k,
                None => {
                    acc.push((name, 0.0, 0.0, 0, 0));
                    acc.len() - 1
                }
            };
            for (&g, &t) in got.iter().zip(want) {
                let (g, t) = (val(g), val(t));
                acc[k].1 += (g - t) * (g - t);
                acc[k].2 += t * t;
                acc[k].3 += usize::from(g != t);
                acc[k].4 += 1;
            }
        };
        for at in (0..tokens).step_by(MAX_ROWS) {
            let rows = MAX_ROWS.min(tokens - at);
            let (x, h) = (at * cfg.geom.dim..(at + rows) * cfg.geom.dim, at * hid..(at + rows) * hid);
            let wk = &mut f.work;
            // the E4M3 rounding of the read, on the teacher's unrounded read
            wk.read_c.upload(&t_c16[x.clone()]).unwrap();
            if cfg.fp8_linears {
                wres::act_quant(&st, &mut wk.read_c, rows, cfg.geom.dim).unwrap();
            }
            st.sync().unwrap();
            add("1 fp8 of the teacher's read", &wk.read_c.to_vec::<u16>().unwrap()[..rows * cfg.geom.dim], &t_c[x.clone()]);
            // w1 on the teacher's rounded read
            wk.read_c.upload(&t_c[x.clone()]).unwrap();
            m.w1.run(cfg.geom, &st, &wk.read_c, &mut wk.hidden, &mut wk.lin_ws, rows).unwrap();
            st.sync().unwrap();
            add("2 w1 on the teacher's read", &wk.hidden.to_vec::<u16>().unwrap()[..rows * hid], &t_w1[h.clone()]);
            // the activation and its rounding on the teacher's w1 output
            wk.hidden.upload(&t_w1[h.clone()]).unwrap();
            nmc_ffn::act(&st, &wk.hidden, ActIn::Bf16, &mut wk.hidden_act, rows, hid, mlp_mode(&cfg)).unwrap();
            st.sync().unwrap();
            add(
                "3 activation on the teacher's w1 output",
                &wk.hidden_act.to_vec::<u16>().unwrap()[..rows * hid],
                &t_a8[h.clone()],
            );
            // w2 on the teacher's rounded activation
            wk.hidden_act.upload(&t_a8[h.clone()]).unwrap();
            m.w2.run(cfg.geom, &st, &wk.hidden_act, &mut wk.update, &mut wk.lin_ws, rows).unwrap();
            st.sync().unwrap();
            add("4 w2 on the teacher's activation", &wk.update.to_vec::<u16>().unwrap()[..rows * cfg.geom.dim], &t_w2[x.clone()]);
            // the chain on our own values from the teacher's rounded read
            wk.read_c.upload(&t_c[x.clone()]).unwrap();
            let (hb, ha) = (&mut wk.hidden, &mut wk.hidden_act);
            mlp(cfg.geom, &st, &m.w1, &m.w2, &wk.read_c, hb, ha, &mut wk.update, &mut wk.lin_ws, rows, mlp_mode(&cfg)).unwrap();
            st.sync().unwrap();
            add("5 chain: our activation", &wk.hidden_act.to_vec::<u16>().unwrap()[..rows * hid], &t_a8[h.clone()]);
            add("6 chain: our w2 output", &wk.update.to_vec::<u16>().unwrap()[..rows * cfg.geom.dim], &t_w2[x]);
        }
        for (name, e, r, d, n) in acc {
            eprintln!("dense step {name}: relative L2 {:.3e}; {d} of {n} values differ", (e / r).sqrt());
        }
    }

    /// Every difference between the two models beside their sizes reaches the kernels: the recurrence's head count and decay bound
    /// are the kernels' own constants for each model, and a trunk whose configuration says the other model's bias space or linear
    /// inputs gives other logits.
    #[test]
    fn the_models_differences_reach_the_kernels() {
        for (cfg, kernels) in [(real(), Gdp::NANO), (flash(), Gdp::FLASH)] {
            let r = recurrence_of(&cfg, &Share::whole(&cfg));
            assert_eq!((r.heads, r.decay_floor), (kernels.heads, kernels.decay_floor));
        }
        assert_eq!((mlp_mode(&real()).fp8, mlp_mode(&flash()).fp8), (true, false));
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        on_flash(|| {
            let (cfg, w) = small();
            let st = Stream::new().unwrap();
            let a = ids(&mut Rng(0x6e6d_6330), 40);
            let of = |cfg: &NemoChonkConfig| run(&mut Forward::new(cfg, &w, 1, 256).unwrap(), &st, &a, 0, &[MAX_ROWS]);
            let want = of(&cfg);
            assert!(want.iter().all(|&x| f32::from_bits(x).is_finite()));
            assert_ne!(want, of(&NemoChonkConfig { bias_space: BiasSpace::Score, ..cfg.clone() }), "the bias space");
            assert_ne!(want, of(&NemoChonkConfig { fp8_linears: true, ..cfg.clone() }), "the linears' inputs");
        });
    }

    also_on_flash! {
        a_prompt_cut_anywhere_and_batched_gives_the_same_bits,
        a_prompt_past_the_selection_size_cut_anywhere_gives_the_same_bits,
        a_prompt_in_calls_of_up_to_4096_rows_gives_the_bits_of_128_row_calls,
        the_call_buffers_of_long_prompt_calls_are_within_the_priced_allowance,
        the_probe_keeps_every_step_and_moves_no_bit,
        no_step_of_any_block_depends_on_the_cut,
        a_bf16_linear_row_is_the_same_at_any_row_count,
    }
}
