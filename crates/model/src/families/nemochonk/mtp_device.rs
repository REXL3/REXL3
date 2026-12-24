//! The device half of the NemoChonk MTP drafter: [`DeviceMtp`] implements [`MtpOps`] over the trunk's kernels, so the glue in
//! [`super::mtp`] (the step's order, the chain, the cursor and [`super::mtp::draft_round`]) drives the real block.
//!
//! **Where each part runs.** The heavy parts run on the device with the kernels the trunk uses, each row-invariant at every
//! row count (EXL3 `forward_any`, the fixed-order BF16 linear): `mtp_linear`, the sparse-attention layer (lane E's
//! [`nck_dsa::sublayer`] with the block's own indexer and its own FP8 cache class), the router and the routed experts, the
//! shared expert, and the trunk's head. The norms and the FP8 activation rounding of the step's host rows run on the host with
//! the glue's [`rms_plain`] and the wide-residual kernels' host mirror ([`wres::reference::act_quant`]), which is the kernel's
//! arithmetic operation for operation. The head's argmax and margin are read on the host from the fp32 logits.
//!
//! **The block's cache.** One class of pages (FP8 K/V rows, 528 B, plus the FP8 indexer key, 132 B: 660 B a token) for every
//! slot, addressed through an identity table of `window / 256` pages a slot, like the trunk's first-boot cache. Rows are keyed by
//! (slot, position): a speculative row is overwritten at its position by the next round's catch-up, and a row reads only
//! positions up to its own, so nothing is copied on a rejection. The served engine's shared page pool takes the table's place.
//!
//! **Calls.** Every entry point takes any number of rows and runs them in calls of at most [`MAX_ROWS`]; a stream's rows are in
//! position order and the attention writes a call's rows before it selects, so the chunking changes no bit.
//!
//! **Prompts.** A prompt call's rows go through [`DeviceMtp::feed_rows`]: only the cache writes, on the device, from the trunk's
//! hidden rows in place. Rows the host holds still take the host path, with one wait for the device a part.

use super::config::{NemoChonkConfig, DIM};
use super::forward::{
    bf16_linear, check_buf, check_dsa, check_linear, check_moe, linear, mlp, served_wq_b, shape, DSA_KV, DSA_NORM_EPS, DSA_Q,
    IDX_Q, MAX_ROWS, R,
};
use super::mtp::{bf16, rms_plain, KvClass, MtpCursor, MtpOps, Norm, MAX_DEPTH};
use super::weights::MtpWeights;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::nck_dsa::{self, BlockTable, DsaInputs, DsaPages, DsaScratch, DsaSelection, IndexerInputs, Rows, Select};
use gb_cuda::nck_mtp::{self, NormIn};
use gb_cuda::nmc_ffn;
use gb_cuda::nmc_moe::{Experts, Scratch};
use gb_cuda::rt::{Block, DevBuf, HostStage, Stream};
use gb_cuda::wres;
use gb_engine::Proposal;

fn to_bf16_bits(x: &[f32]) -> Vec<u16> {
    x.iter().map(|&v| (bf16(v).to_bits() >> 16) as u16).collect()
}

fn from_bf16_bits(x: &[u16]) -> Vec<f32> {
    x.iter().map(|&v| f32::from_bits((v as u32) << 16)).collect()
}

/// `n` values of `src` from byte `off`, read back through the pinned `stage`: the host path's read-backs reuse one pinned block
/// instead of a fresh allocation a call (a fresh one of 128 MiB, faulted in page by page by the driver, cost up to 1.3 s on a GB10).
fn staged<'a, T: Copy>(stage: &'a mut Block, src: &DevBuf, off: usize, n: usize) -> R<&'a [T]> {
    let bytes = n * std::mem::size_of::<T>();
    if bytes > stage.bytes() {
        return shape(format!("a read-back of {bytes} bytes through a stage of {}", stage.bytes()));
    }
    // SAFETY: the stage is pinned host memory of `stage.bytes()` bytes, page-aligned, borrowed mutably for the slice's life
    let out = unsafe { std::slice::from_raw_parts_mut(stage.host_ptr_at(0) as *mut T, n) };
    src.download_range(off, out)?;
    Ok(out)
}

/// Host f32 copy of a device f32 buffer of `n` values.
fn host_f32(b: &DevBuf, n: usize) -> R<Vec<f32>> {
    check_buf("a norm weight", b, n * 4)?;
    Ok(b.to_vec::<f32>()?[..n].to_vec())
}

/// Refuses a job of `slot` whose catch-up rows `rows` are not all rows of a hidden buffer that holds `held`.
fn check_hidden_rows(slot: usize, rows: &[usize], held: usize) -> R<()> {
    match rows.iter().find(|&&r| r >= held) {
        Some(r) => shape(format!("slot {slot}: hidden row {r} of a buffer of {held} rows")),
        None => Ok(()),
    }
}

/// Per-call buffers, sized for [`MAX_ROWS`] rows.
struct Bufs {
    input: DevBuf,
    cat: DevBuf,
    out: DevBuf,
    xq: DevBuf,
    aq: DevBuf,
    ak: DevBuf,
    av: DevBuf,
    ao: DevBuf,
    iq_in: DevBuf,
    iq: DevBuf,
    ik: DevBuf,
    iw: DevBuf,
    hidden: DevBuf,
    hidden_act: DevBuf,
    logits: DevBuf,
    pick: DevBuf,
    weights: DevBuf,
    z: DevBuf,
    expert_y: DevBuf,
    zn: DevBuf,
    lin_ws: DevBuf,
    lin_f32: DevBuf,
}

/// What a device round ([`DeviceMtp::round`]) holds besides the call buffers: bf16 `[MAX_ROWS][3072]` rows of the step and
/// the round's i32 / f32 arrays, written in the stream's order.
struct RoundBufs {
    x0: DevBuf,
    n2: DevBuf,
    r1: DevBuf,
    shared: DevBuf,
    o: DevBuf,
    head_in: DevBuf,
    /// i32 `[MAX_ROWS]`: the step's tokens (the catch-up's, then each depth's picks).
    tok: DevBuf,
    /// i32 `[MAX_ROWS]`: the catch-up rows' rows of the hidden buffer, and each stream's last catch-up row.
    h_idx: DevBuf,
    last: DevBuf,
    /// Rows of the hidden buffer the entries of `h_idx` may name (the largest entry + 1).
    h_rows: usize,
    /// i32 / f32 `[MAX_ROWS][MAX_DEPTH + 1]`: per stream its slot 0 (the token the next verify window starts with, written
    /// by the caller) and its picks and margins of depth 1, 2, ...: stream `j` of a round of depth `d` holds them at
    /// `j * (d + 1) + 1 + k`, so the picks of a round are, in place, the token rows of the verify window that checks them.
    picks: DevBuf,
    margins: DevBuf,
    /// Each depth's rows (slot and position).
    rows: Vec<Rows>,
    stage: HostStage,
}

impl RoundBufs {
    fn new() -> R<Self> {
        let row = || DevBuf::zeroed(MAX_ROWS * DIM * 2);
        let idx = || DevBuf::zeroed(MAX_ROWS * 4);
        let zeros = vec![0i32; MAX_ROWS];
        Ok(Self {
            x0: row()?,
            n2: row()?,
            r1: row()?,
            shared: row()?,
            o: row()?,
            head_in: row()?,
            tok: idx()?,
            h_idx: idx()?,
            last: idx()?,
            h_rows: 0,
            picks: DevBuf::zeroed((MAX_DEPTH + 1) * MAX_ROWS * 4)?,
            margins: DevBuf::zeroed((MAX_DEPTH + 1) * MAX_ROWS * 4)?,
            rows: (0..MAX_DEPTH).map(|_| Rows::from_host(&zeros, &zeros)).collect::<Result<_, _>>()?,
            stage: HostStage::new(),
        })
    }

    fn device_bufs(&self) -> Vec<&DevBuf> {
        let mut v = vec![
            &self.x0,
            &self.n2,
            &self.r1,
            &self.shared,
            &self.o,
            &self.head_in,
            &self.tok,
            &self.h_idx,
            &self.last,
            &self.picks,
            &self.margins,
        ];
        for r in &self.rows {
            v.push(&r.slot);
            v.push(&r.pos);
        }
        v
    }
}

/// One stream's job for [`DeviceMtp::round`]: [`super::mtp::DraftJob`] with its catch-up hidden rows given as rows of a device
/// buffer (the trunk's hidden rows after a verify, or rows a prefill left), in position order.
pub struct DeviceJob<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub hidden_rows: &'a [usize],
    pub depth: usize,
}

/// The shape of a device round: its catch-up rows, its streams and its depth (also what a graph of it is keyed by).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RoundShape {
    pub catch_up: usize,
    pub streams: usize,
    pub depth: usize,
    /// Each depth's indexer `n_max` (the largest `pos + 1` of its rows), depth-major; unused depths 0.
    pub n_max: [usize; MAX_DEPTH],
}

/// The MTP block on the device, for `slots` sequences of up to `window` positions.
pub struct DeviceMtp<'w> {
    w: &'w MtpWeights,
    /// The trunk's embedding (BF16 `[vocab][3072]`) and head.
    embed: &'w DevBuf,
    head: &'w Exl3Weights,
    vocab: usize,
    eps: f32,
    clamp: f32,
    routed_scale: f32,
    slots: usize,
    /// Positions a slot holds; a slot owns pages `slot * window.div_ceil(256) ..` of the identity table.
    pub(super) window: usize,
    /// Host norm weights: `mtp_norm_e`, `mtp_norm_h`, `attention_norm`, `ffn_norm`, `shortcut_moe_pre_norm`, `mtp_norm`.
    norms: [Vec<f32>; 6],
    /// The block's own cache pages (FP8 K/V with scales, then indexer keys), identity layout: page `i` of slot `s` is page
    /// `s * window.div_ceil(256) + i` (prefix-cache snapshots copy a slot's pages).
    pub(super) kv_pages: DevBuf,
    pub(super) ik_pages: DevBuf,
    table: BlockTable,
    wq_b: DevBuf,
    experts: Experts,
    expert_scratch: Scratch,
    dsa_scratch: DsaScratch,
    selection: DsaSelection,
    b: Bufs,
    round: RoundBufs,
    st: Stream,
    /// Pinned host staging for the host path's read-backs: one head row, or `MAX_ROWS` rows of the block's output.
    stage: Block,
    /// This drafter among the process's (graphs captured over its buffers replay only on it).
    pub(super) id: u64,
}

impl<'w> DeviceMtp<'w> {
    /// The block over `w`, reading the trunk's `embed` and `head`; every slot's cache empty. Checks every shape against the
    /// configuration and allocates everything it will use.
    pub fn new(
        cfg: &NemoChonkConfig,
        w: &'w MtpWeights,
        embed: &'w DevBuf,
        head: &'w Exl3Weights,
        slots: usize,
        window: usize,
    ) -> R<Self> {
        if slots == 0 || window == 0 {
            return shape(format!("{slots} drafter slots of {window} positions"));
        }
        let d = cfg.mtp.as_ref().map_or(cfg.dsa, |m| m.dsa);
        if !nck_dsa::supports(d.heads, d.kv_heads, d.head_dim, d.top_k, d.index_heads, d.index_dim) {
            return shape(format!("the MTP block's sparse-attention shape {d:?} is not the kernels'"));
        }
        let vocab = head.n;
        check_linear("the head", head, DIM, vocab)?;
        check_buf("the embedding", embed, vocab * DIM * 2)?;
        check_linear("mtp_linear", &w.linear, 2 * DIM, DIM)?;
        check_dsa("the MTP block", &w.attention)?;
        check_moe("the MTP block", &w.moe, cfg)?;
        let moe = cfg.moe;
        let norms = [
            host_f32(&w.norm_e, DIM)?,
            host_f32(&w.norm_h, DIM)?,
            host_f32(&w.attention.read.norm, DIM)?,
            host_f32(&w.moe.read.norm, DIM)?,
            host_f32(&w.moe.shortcut_read.norm, DIM)?,
            host_f32(&w.norm_out, DIM)?,
        ];
        let page_blocks = window.div_ceil(nck_dsa::PAGE);
        let ids: Vec<i32> = (0..(slots * page_blocks) as i32).collect();
        let w1: Vec<&Exl3Weights> = w.moe.expert_w1.iter().collect();
        let w2: Vec<&Exl3Weights> = w.moe.expert_w2.iter().collect();
        let experts = Experts::new(&w1, &w2, moe.top, cfg.relu2_clamp)?;
        let expert_scratch = Scratch::new(&experts, MAX_ROWS)?;
        let m = &w.moe;
        let a = &w.attention;
        let ws = [&w.linear, head, &a.wq, &a.wk, &a.wv, &a.wo, &m.down, &m.up, &m.shared_w1, &m.shared_w2]
            .iter()
            .map(|l| l.workspace_bytes(MAX_ROWS))
            .max()
            .unwrap_or(0);
        let rows = MAX_ROWS;
        let bf = |n: usize| DevBuf::zeroed(rows * n * 2);
        let b = Bufs {
            input: bf(DIM)?,
            cat: bf(2 * DIM)?,
            out: bf(DIM)?,
            xq: bf(DIM)?,
            aq: bf(DSA_Q)?,
            ak: bf(DSA_KV)?,
            av: bf(DSA_KV)?,
            ao: bf(DSA_Q)?,
            iq_in: bf(DIM)?,
            iq: bf(IDX_Q)?,
            ik: bf(nck_dsa::ID)?,
            iw: bf(nck_dsa::IH)?,
            hidden: bf(moe.hidden)?,
            hidden_act: bf(moe.hidden)?,
            logits: DevBuf::zeroed((rows * nmc_ffn::EXPERTS * 4).max(rows * vocab * 4))?,
            pick: DevBuf::zeroed(rows * nmc_ffn::TOP_K * 4)?,
            weights: DevBuf::zeroed(rows * nmc_ffn::TOP_K * 4)?,
            z: bf(nmc_ffn::LATENT)?,
            expert_y: DevBuf::zeroed(rows * nmc_ffn::TOP_K * nmc_ffn::LATENT * 4)?,
            zn: bf(nmc_ffn::LATENT)?,
            lin_ws: DevBuf::zeroed(ws.max(4))?,
            lin_f32: DevBuf::zeroed(rows * IDX_Q * 4)?,
        };
        Ok(Self {
            w,
            embed,
            head,
            vocab,
            eps: cfg.norm_eps,
            clamp: cfg.relu2_clamp,
            routed_scale: moe.routed_scale,
            slots,
            window,
            norms,
            kv_pages: DevBuf::zeroed(slots * page_blocks * nck_dsa::KV_PAGE_BYTES)?,
            ik_pages: DevBuf::zeroed(slots * page_blocks * nck_dsa::IK_PAGE_BYTES)?,
            table: BlockTable::from_host(&ids, page_blocks)?,
            wq_b: served_wq_b("the MTP block", &a.indexer.wq_b, &a.indexer.wq_b_scale)?,
            experts,
            expert_scratch,
            dsa_scratch: DsaScratch::new(MAX_ROWS, page_blocks * nck_dsa::PAGE)?,
            selection: DsaSelection::new(MAX_ROWS)?,
            b,
            round: RoundBufs::new()?,
            st: Stream::new()?,
            stage: Block::alloc_mapped_host((vocab * 4).max(MAX_ROWS * DIM * 2))?,
            id: super::graph::next_id(),
        })
    }

    /// Positions a slot's drafter cache holds.
    pub fn window(&self) -> usize {
        self.window
    }

    /// Device bytes the block allocated, as (call buffers and workspaces, block table, cache pages): what
    /// `memory::drafter_buffer_lines`, `memory::drafter_table_bytes_per_slot` and the 660 B a token class price.
    pub fn allocated_bytes(&self) -> (usize, usize, usize) {
        let b = &self.b;
        let bufs = [
            &b.input,
            &b.cat,
            &b.out,
            &b.xq,
            &b.aq,
            &b.ak,
            &b.av,
            &b.ao,
            &b.iq_in,
            &b.iq,
            &b.ik,
            &b.iw,
            &b.hidden,
            &b.hidden_act,
            &b.logits,
            &b.pick,
            &b.weights,
            &b.z,
            &b.expert_y,
            &b.zn,
            &b.lin_ws,
            &b.lin_f32,
        ];
        let x = &self.experts;
        let ds = &self.dsa_scratch;
        let buffers = bufs.iter().map(|d| d.bytes()).sum::<usize>()
            + Scratch::bytes_for(x.experts, x.topk, x.latent, x.hidden, MAX_ROWS)
            + [&ds.q8, &ds.wq, &ds.index.buf, &ds.attn.buf, &self.selection.idx, &self.selection.count, &self.wq_b]
                .iter()
                .map(|d| d.bytes())
                .sum::<usize>()
            + self.round.device_bufs().iter().map(|d| d.bytes()).sum::<usize>();
        (buffers, self.table.ids.bytes(), self.kv_pages.bytes() + self.ik_pages.bytes())
    }

    /// The deepest round a sequence of `len` tokens may draft: its rows are written at positions `len - 2 ..= len + depth - 3`,
    /// which must stay inside the window (the caller clamps a job's depth with it; a row past the window is refused).
    pub fn max_depth(&self, len: usize) -> usize {
        (self.window + 2).saturating_sub(len).min(super::mtp::MAX_DEPTH)
    }

    /// One round of drafting on the device: [`super::mtp::draft_round`] for `jobs`, every bit (tokens, margins, cache rows), with
    /// no host step inside it. Queues its work on `st` (the trunk's stream): the catch-up rows' hidden rows are read from
    /// `hidden` (BF16 rows of 3072) as the stream reaches them. Every job drafts the same depth and the catch-up rows of all jobs
    /// fit one call (a prefill's longer catch-up goes through `draft_round`). Moves the cursors; [`DeviceMtp::proposals`] reads
    /// the drafts once the stream is done.
    pub fn round(&mut self, st: &Stream, cursors: &mut [MtpCursor], jobs: &[DeviceJob<'_>], hidden: &DevBuf) -> R<RoundShape> {
        let shape = self.round_inputs(st, cursors, jobs, hidden)?;
        self.round_kernels(st, &shape, hidden)?;
        for j in jobs {
            cursors[j.slot].finish(j.tokens.len());
        }
        Ok(shape)
    }

    /// Checks a round and writes its arrays in `st`'s order (tokens, hidden-row indices, each depth's slots and positions);
    /// moves no cursor. `hidden` is the buffer the round will read: a job's hidden row outside it is refused.
    pub fn round_inputs(&mut self, st: &Stream, cursors: &[MtpCursor], jobs: &[DeviceJob<'_>], hidden: &DevBuf) -> R<RoundShape> {
        if jobs.is_empty() || jobs.len() > MAX_ROWS {
            return shape(format!("a device round of {} streams (1 to {MAX_ROWS})", jobs.len()));
        }
        let depth = jobs[0].depth;
        if depth == 0 || depth > MAX_DEPTH || jobs.iter().any(|j| j.depth != depth) {
            return shape(format!("a device round drafts one depth (1 to {MAX_DEPTH}) for every stream"));
        }
        let (mut tok, mut h_idx, mut last) = (vec![], vec![], vec![]);
        let mut place: Vec<(Vec<i32>, Vec<i32>)> = vec![(vec![], vec![]); depth];
        for (i, j) in jobs.iter().enumerate() {
            if j.slot >= self.slots || jobs[..i].iter().any(|o| o.slot == j.slot) {
                return shape(format!("slot {} in a round over {} slots (each once)", j.slot, self.slots));
            }
            let Some(p) = cursors[j.slot].plan(j.tokens.len(), depth) else {
                return shape(format!("slot {}: {} tokens, nothing to draft from", j.slot, j.tokens.len()));
            };
            if p.spec.len() + 1 != depth || j.hidden_rows.len() != p.catch_up.len() {
                return shape(format!(
                    "slot {}: depth {depth} with {} speculative rows, {} hidden rows for {} catch-up rows",
                    j.slot,
                    p.spec.len(),
                    j.hidden_rows.len(),
                    p.catch_up.len()
                ));
            }
            check_hidden_rows(j.slot, j.hidden_rows, hidden.bytes() / (DIM * 2))?;
            let top = p.spec.last().copied().unwrap_or(p.catch_up.end - 1);
            if top >= self.window {
                return shape(format!("slot {}: a drafter row at position {top} past the window of {}", j.slot, self.window));
            }
            for (k, pos) in p.catch_up.clone().enumerate() {
                let t = j.tokens[pos + 1];
                if t as usize >= self.vocab {
                    return shape(format!("token {t} is outside the vocabulary of {}", self.vocab));
                }
                tok.push(t as i32);
                h_idx.push(j.hidden_rows[k] as i32);
                place[0].0.push(j.slot as i32);
                place[0].1.push(pos as i32);
            }
            last.push(tok.len() as i32 - 1);
            for (k, &pos) in p.spec.iter().enumerate() {
                place[k + 1].0.push(j.slot as i32);
                place[k + 1].1.push(pos as i32);
            }
        }
        if tok.len() > MAX_ROWS {
            return shape(format!("{} catch-up rows in a device round (at most {MAX_ROWS})", tok.len()));
        }
        let rb = &mut self.round;
        rb.h_rows = h_idx.iter().map(|&h| h as usize + 1).max().unwrap_or(0);
        rb.stage.sync(st)?;
        rb.stage.upload(&mut rb.tok, &tok, st)?;
        rb.stage.upload(&mut rb.h_idx, &h_idx, st)?;
        rb.stage.upload(&mut rb.last, &last, st)?;
        let mut n_max = [0; MAX_DEPTH];
        for (k, (slot, pos)) in place.iter().enumerate() {
            let r = &mut rb.rows[k];
            rb.stage.upload(&mut r.slot, slot, st)?;
            rb.stage.upload(&mut r.pos, pos, st)?;
            r.n = pos.len();
            r.n_max = pos.iter().map(|&p| p as usize + 1).max().expect("a row a stream");
            r.max_slot = slot.iter().map(|&s| s as usize).max().expect("a row a stream");
            n_max[k] = r.n_max;
        }
        Ok(RoundShape { catch_up: tok.len(), streams: jobs.len(), depth, n_max })
    }

    /// The round's kernels, depth after depth (see [`super::mtp::step`]), reading the arrays [`DeviceMtp::round_inputs`]
    /// wrote and `hidden`. Only queues device work on `st`, so a graph can capture it (each depth's `n_max` as the shape
    /// says: a graph replays with a bucket at least the rows').
    pub fn round_kernels(&mut self, st: &Stream, shape: &RoundShape, hidden: &DevBuf) -> R<()> {
        let w = self.w;
        let (eps, vocab, jobs) = (self.eps, self.vocab, shape.streams);
        for k in 0..shape.depth {
            self.round.rows[k].n_max = shape.n_max[k];
            let n = if k == 0 { shape.catch_up } else { jobs };
            let rb = &mut self.round;
            let b = &mut self.b;
            // [rms(embed(t), mtp_norm_e) ; rms(h, mtp_norm_h)], FP8-rounded, through mtp_linear
            let e = NormIn::Rows { a: self.embed, stride: DIM, src: Some((&rb.tok, vocab)) };
            nck_mtp::norm(st, e, &w.norm_e, eps, &mut b.cat, 0, 2 * DIM, n)?;
            let h = match k {
                0 => NormIn::Rows { a: hidden, stride: DIM, src: Some((&rb.h_idx, rb.h_rows)) },
                1 => NormIn::Rows { a: &rb.head_in, stride: DIM, src: None },
                _ => NormIn::Rows { a: &rb.o, stride: DIM, src: None },
            };
            nck_mtp::norm(st, h, &w.norm_h, eps, &mut b.cat, DIM, 2 * DIM, n)?;
            wres::act_quant(st, &mut b.cat, n, 2 * DIM)?;
            linear(st, &w.linear, &b.cat, &mut rb.x0, &mut b.lin_ws, n)?;
            // the attention on rms(x0)
            let x0 = NormIn::Rows { a: &rb.x0, stride: DIM, src: None };
            nck_mtp::norm(st, x0, &w.attention.read.norm, eps, &mut b.input, 0, DIM, n)?;
            attention_kernels(
                st,
                w,
                &self.wq_b,
                b,
                &mut self.kv_pages,
                &mut self.ik_pages,
                &self.table,
                &mut self.selection,
                &mut self.dsa_scratch,
                &rb.rows[k],
                n,
            )?;
            // s = x0 + A: the shared expert reads q8(rms(s)), the residual keeps bf16(s)
            let sum = NormIn::Sum { a: &rb.x0, b: &b.out, rounded: &mut rb.r1 };
            nck_mtp::norm(st, sum, &w.moe.read.norm, eps, &mut rb.n2, 0, DIM, n)?;
            wres::act_quant(st, &mut rb.n2, n, DIM)?;
            // the routed experts on rms(x0), the shared expert on n2
            let x0 = NormIn::Rows { a: &rb.x0, stride: DIM, src: None };
            nck_mtp::norm(st, x0, &w.moe.shortcut_read.norm, eps, &mut b.input, 0, DIM, n)?;
            let routed = Routed { w: &w.moe, experts: &self.experts, scale: self.routed_scale, eps };
            routed.run(st, b, &mut self.expert_scratch, n)?;
            let m = &w.moe;
            mlp(
                st,
                &m.shared_w1,
                &m.shared_w2,
                &rb.n2,
                &mut b.hidden,
                &mut b.hidden_act,
                &mut rb.shared,
                &mut b.lin_ws,
                n,
                self.clamp,
            )?;
            // o = rms(bf16(routed + shared) + r1, mtp_norm)
            let fin = NormIn::SumThenAdd { a: &b.out, b: &rb.shared, c: &rb.r1 };
            nck_mtp::norm(st, fin, &w.norm_out, eps, &mut rb.o, 0, DIM, n)?;
            // the head on each stream's row; its pick is the next depth's token
            let head_in = if k == 0 {
                nck_mtp::gather(st, &rb.o, &rb.last, DIM, &mut rb.head_in, jobs)?;
                &rb.head_in
            } else {
                &rb.o
            };
            self.head.forward_any(head_in, &mut b.logits, jobs, Dtype::BF16, Dtype::F32, &mut b.lin_ws, st)?;
            let (picks, margins) = (&mut rb.picks, &mut rb.margins);
            nck_mtp::argmax(st, &b.logits, vocab, jobs, picks, margins, 1 + k, shape.depth + 1, Some(&mut rb.tok))?;
        }
        Ok(())
    }

    /// Depth 1 of the block over committed rows of `slot` whose outputs nothing reads (a prompt call's rows but the last): only
    /// what the rows leave in the block's cache, their K/V and indexer keys, is computed, with [`DeviceMtp::round_kernels`]'
    /// depth-0 kernels on the same inputs, so the cache holds the bits [`super::mtp::step`] leaves over the same rows (the query,
    /// the selection, the attention, the experts and the head of these rows are not run: no state keeps them). Fed row `j` sits
    /// at position `start + j`, reads token `tokens[j]` (the token after it) and its hidden row from `first` (`j == 0`, a row the
    /// host held) or from row `j - first.is_some()` of `hidden` (BF16 rows of 3072, the trunk's last call). Only queues device
    /// work on `st` (the trunk's stream), with one host-to-device copy a part for the part's arrays.
    pub fn feed_rows(
        &mut self,
        st: &Stream,
        slot: usize,
        start: usize,
        tokens: &[u32],
        first: Option<&[f32]>,
        hidden: &DevBuf,
    ) -> R<()> {
        let fed = tokens.len();
        if slot >= self.slots || start + fed > self.window {
            return shape(format!(
                "drafter rows {start}..{} of slot {slot}: {} slots of {}",
                start + fed,
                self.slots,
                self.window
            ));
        }
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= self.vocab) {
            return shape(format!("token {t} is outside the vocabulary of {}", self.vocab));
        }
        if first.is_some_and(|h| h.len() != DIM) {
            return shape(format!("a carried hidden row of {} values (the model is {DIM} wide)", first.map_or(0, |h| h.len())));
        }
        let lead = usize::from(first.is_some());
        let row = DIM * 2;
        let w = self.w;
        let (eps, vocab) = (self.eps, self.vocab);
        for at in (0..fed).step_by(MAX_ROWS) {
            let n = MAX_ROWS.min(fed - at);
            let tok: Vec<i32> = tokens[at..at + n].iter().map(|&t| t as i32).collect();
            let pos: Vec<i32> = (start + at..start + at + n).map(|p| p as i32).collect();
            let rb = &mut self.round;
            rb.stage.sync(st)?;
            rb.stage.upload(&mut rb.tok, &tok, st)?;
            let r = &mut rb.rows[0];
            rb.stage.upload(&mut r.slot, &vec![slot as i32; n], st)?;
            rb.stage.upload(&mut r.pos, &pos, st)?;
            (r.n, r.n_max, r.max_slot) = (n, start + at + n, slot);
            // the part's hidden rows into `o`: the carried row first (in the first part), then the trunk's rows in order
            let carried = if at == 0 { lead } else { 0 };
            if carried == 1 {
                rb.stage.upload(&mut rb.o, &to_bf16_bits(first.expect("carried")), st)?;
            }
            let from = at + carried - lead;
            if n > carried {
                rb.o.copy_2d_from(carried * row, row, hidden, from * row, row, row, n - carried, st)?;
            }
            let b = &mut self.b;
            let e = NormIn::Rows { a: self.embed, stride: DIM, src: Some((&rb.tok, vocab)) };
            nck_mtp::norm(st, e, &w.norm_e, eps, &mut b.cat, 0, 2 * DIM, n)?;
            let h = NormIn::Rows { a: &rb.o, stride: DIM, src: None };
            nck_mtp::norm(st, h, &w.norm_h, eps, &mut b.cat, DIM, 2 * DIM, n)?;
            wres::act_quant(st, &mut b.cat, n, 2 * DIM)?;
            linear(st, &w.linear, &b.cat, &mut rb.x0, &mut b.lin_ws, n)?;
            let x0 = NormIn::Rows { a: &rb.x0, stride: DIM, src: None };
            nck_mtp::norm(st, x0, &w.attention.read.norm, eps, &mut b.input, 0, DIM, n)?;
            cache_writes(st, w, b, &mut self.kv_pages, &mut self.ik_pages, &self.table, &rb.rows[0], n)?;
        }
        Ok(())
    }

    /// The head's fp32 logits of the last depth of the last round, `[streams][vocab]`, once its stream work is done (each
    /// depth's head overwrites the one before); for tests.
    #[cfg(test)]
    pub(super) fn head_logits(&self, streams: usize) -> R<Vec<f32>> {
        let mut v = vec![0f32; streams * self.vocab];
        self.b.logits.download_range(0, &mut v)?;
        Ok(v)
    }

    /// The drafter's cache pages (kv, indexer keys), for tests.
    #[cfg(test)]
    pub(super) fn cache_bytes(&self) -> R<(Vec<u8>, Vec<u8>)> {
        Ok((self.kv_pages.to_vec::<u8>()?, self.ik_pages.to_vec::<u8>()?))
    }

    /// The round's picks in the verify window's layout (i32 `[streams][depth + 1]`, see [`RoundBufs`]): the token rows of
    /// the window that checks them, once each stream's first row is written ([`DeviceMtp::stage_window_starts`]).
    pub(super) fn window_ids(&self) -> &DevBuf {
        &self.round.picks
    }

    /// Writes, in `st`'s order, each stream's first window row (`starts[j]`, the token the trunk sampled last) into the
    /// window layout of a round of `depth`; the round's picks fill the other rows.
    pub(super) fn stage_window_starts(&mut self, st: &Stream, starts: &[u32], depth: usize) -> R<()> {
        let mut v = vec![0i32; starts.len() * (depth + 1)];
        for (j, &t) in starts.iter().enumerate() {
            v[j * (depth + 1)] = t as i32;
        }
        let rb = &mut self.round;
        rb.stage.upload(&mut rb.picks, &v, st)?;
        Ok(())
    }

    /// The window rows of the last round of `shape` as tokens (each stream's first row, then its drafts), once its
    /// stream work is done.
    pub fn window_tokens(&self, shape: &RoundShape) -> R<Vec<u32>> {
        let v: Vec<i32> = self.round.picks.to_vec::<i32>()?;
        Ok(v[..shape.streams * (shape.depth + 1)].iter().map(|&t| t as u32).collect())
    }

    /// The drafts of the last round of `shape`, once its stream work is done: one proposal a stream, in the jobs' order.
    pub fn proposals(&self, shape: &RoundShape) -> R<Vec<Proposal>> {
        let n = (shape.depth + 1) * shape.streams;
        let picks: Vec<i32> = self.round.picks.to_vec::<i32>()?;
        let margins: Vec<f32> = self.round.margins.to_vec::<f32>()?;
        Ok((0..shape.streams)
            .map(|j| {
                let at = |k: usize| j * (shape.depth + 1) + 1 + k;
                debug_assert!(at(shape.depth - 1) < n);
                Proposal {
                    tokens: (0..shape.depth).map(|k| picks[at(k)] as u32).collect(),
                    margin: (0..shape.depth).map(|k| margins[at(k)]).collect(),
                    ..Default::default()
                }
            })
            .collect())
    }

    /// Runs `f` over `x` (`[n][width_in]` host rows) in calls of at most [`MAX_ROWS`] rows: uploads a call's rows as BF16 into
    /// `input`, runs `f(self, first_row, rows)`, reads `width_out` BF16 values a row from `out`.
    fn chunked(
        &mut self,
        x: &[f32],
        width_in: usize,
        width_out: usize,
        mut f: impl FnMut(&mut Self, usize, usize) -> R<()>,
    ) -> R<Vec<f32>> {
        let n = x.len() / width_in;
        let mut out = Vec::with_capacity(n * width_out);
        for at in (0..n).step_by(MAX_ROWS) {
            let rows = MAX_ROWS.min(n - at);
            let into = if width_in == 2 * DIM { &mut self.b.cat } else { &mut self.b.input };
            into.upload(&to_bf16_bits(&x[at * width_in..(at + rows) * width_in]))?;
            f(self, at, rows)?;
            self.st.sync()?;
            out.extend(from_bf16_bits(staged::<u16>(&mut self.stage, &self.b.out, 0, rows * width_out)?));
        }
        Ok(out)
    }

    fn try_embed_norm(&mut self, tokens: &[u32]) -> R<Vec<f32>> {
        let row = DIM * 2;
        let mut out = Vec::with_capacity(tokens.len() * DIM);
        for chunk in tokens.chunks(MAX_ROWS) {
            for (r, &t) in chunk.iter().enumerate() {
                if t as usize >= self.vocab {
                    return shape(format!("token {t} is outside the vocabulary of {}", self.vocab));
                }
                self.b.input.copy_2d_from(r * row, row, self.embed, t as usize * row, row, row, 1, &self.st)?;
            }
            self.st.sync()?;
            let e = from_bf16_bits(staged::<u16>(&mut self.stage, &self.b.input, 0, chunk.len() * DIM)?);
            let mut n = vec![0f32; e.len()];
            for (x, o) in e.chunks_exact(DIM).zip(n.chunks_exact_mut(DIM)) {
                rms_plain(x, &self.norms[0], self.eps, o);
            }
            out.extend(n);
        }
        Ok(out)
    }

    fn try_attention(&mut self, rows: &[(usize, usize)], x: &[f32]) -> R<Vec<f32>> {
        for &(s, p) in rows {
            if s >= self.slots || p >= self.window {
                return shape(format!("a drafter row at slot {s} position {p}: {} slots of {}", self.slots, self.window));
            }
        }
        let place: Vec<(i32, i32)> = rows.iter().map(|&(s, p)| (s as i32, p as i32)).collect();
        self.chunked(x, DIM, DIM, |m, at, n| {
            let (slot, pos): (Vec<i32>, Vec<i32>) = place[at..at + n].iter().copied().unzip();
            let r = Rows::from_host(&slot, &pos)?;
            let (st, b) = (&m.st, &mut m.b);
            attention_kernels(
                st,
                m.w,
                &m.wq_b,
                b,
                &mut m.kv_pages,
                &mut m.ik_pages,
                &m.table,
                &mut m.selection,
                &mut m.dsa_scratch,
                &r,
                n,
            )?;
            // the rows' arrays are read by the queued kernels: wait before they are dropped
            st.sync()?;
            Ok(())
        })
    }

    /// The router and the routed experts on the shortcut input (the trunk's `routed` step for step), into `out`.
    fn try_routed(&mut self, shortcut: &[f32]) -> R<Vec<f32>> {
        self.chunked(shortcut, DIM, DIM, |m, _, n| {
            let k = Routed { w: &m.w.moe, experts: &m.experts, scale: m.routed_scale, eps: m.eps };
            k.run(&m.st, &mut m.b, &mut m.expert_scratch, n)
        })
    }

    fn try_shared(&mut self, n2: &[f32]) -> R<Vec<f32>> {
        self.chunked(n2, DIM, DIM, |m, _, n| {
            let (w, b) = (&m.w.moe, &mut m.b);
            mlp(
                &m.st,
                &w.shared_w1,
                &w.shared_w2,
                &b.input,
                &mut b.hidden,
                &mut b.hidden_act,
                &mut b.out,
                &mut b.lin_ws,
                n,
                m.clamp,
            )
        })
    }

    fn try_mtp_linear(&mut self, cat: &[f32]) -> R<Vec<f32>> {
        self.chunked(cat, 2 * DIM, DIM, |m, _, n| linear(&m.st, &m.w.linear, &m.b.cat, &mut m.b.out, &mut m.b.lin_ws, n))
    }

    /// The head's fp32 logits of each row, its argmax (the lowest id among equal maxima) and the gap to the runner-up.
    fn try_head(&mut self, o: &[f32]) -> R<Vec<(u32, f32)>> {
        let n = o.len() / DIM;
        let mut out = Vec::with_capacity(n);
        for at in (0..n).step_by(MAX_ROWS) {
            let rows = MAX_ROWS.min(n - at);
            self.b.input.upload(&to_bf16_bits(&o[at * DIM..(at + rows) * DIM]))?;
            self.head.forward_any(
                &self.b.input,
                &mut self.b.logits,
                rows,
                Dtype::BF16,
                Dtype::F32,
                &mut self.b.lin_ws,
                &self.st,
            )?;
            self.st.sync()?;
            // the call's rows only, one at a time through the pinned stage: the buffer holds MAX_ROWS rows (128 MiB)
            for r in 0..rows {
                out.push(argmax_margin(staged::<f32>(&mut self.stage, &self.b.logits, r * self.vocab * 4, self.vocab)?));
            }
        }
        Ok(out)
    }
}

/// The block's sparse attention on `b.input` (normed rows) for `r`'s rows, into `b.out`: q, k, v from the FP8-rounded input; the
/// indexer's query from its LayerNorm, FP8-rounded; its key and head weights from the input itself (the trunk's sparse-attention
/// mixer, step for step). Only queues device work.
#[allow(clippy::too_many_arguments)]
fn attention_kernels(
    st: &Stream,
    w: &MtpWeights,
    wq_b: &DevBuf,
    b: &mut Bufs,
    kv_pages: &mut DevBuf,
    ik_pages: &mut DevBuf,
    table: &BlockTable,
    selection: &mut DsaSelection,
    dsa_scratch: &mut DsaScratch,
    r: &Rows,
    n: usize,
) -> R<()> {
    let a = &w.attention;
    let i = &a.indexer;
    // q, k, v from the FP8-rounded normed input; the indexer's query from its LayerNorm, FP8-rounded; its key and
    // head weights from the input itself (the trunk's sparse-attention mixer, step for step)
    b.xq.copy_2d_from(0, DIM * 2, &b.input, 0, DIM * 2, DIM * 2, n, st)?;
    wres::act_quant(st, &mut b.xq, n, DIM)?;
    linear(st, &a.wq, &b.xq, &mut b.aq, &mut b.lin_ws, n)?;
    linear(st, &a.wk, &b.xq, &mut b.ak, &mut b.lin_ws, n)?;
    linear(st, &a.wv, &b.xq, &mut b.av, &mut b.lin_ws, n)?;
    nck_dsa::q_norm(st, &b.input, DIM, &i.q_norm_w, &i.q_norm_b, DSA_NORM_EPS, &mut b.iq_in, DIM, n)?;
    wres::act_quant(st, &mut b.iq_in, n, DIM)?;
    bf16_linear(st, &b.iq_in, wq_b, &mut b.iq, &mut b.lin_f32, n, IDX_Q)?;
    bf16_linear(st, &b.input, &i.wk, &mut b.ik, &mut b.lin_f32, n, nck_dsa::ID)?;
    bf16_linear(st, &b.input, &i.weights_proj, &mut b.iw, &mut b.lin_f32, n, nck_dsa::IH)?;
    let inputs = DsaInputs {
        q: (&b.aq, DSA_Q),
        k: (&b.ak, DSA_KV),
        v: (&b.av, DSA_KV),
        indexer: Some(IndexerInputs {
            ik: (&b.ik, nck_dsa::ID),
            iw: (&b.iw, nck_dsa::IH),
            iq: (&b.iq, IDX_Q),
            ln_w: &i.k_norm_w,
            ln_b: &i.k_norm_b,
            eps: DSA_NORM_EPS,
        }),
    };
    let pages = DsaPages { kv: kv_pages, ik: Some(ik_pages) };
    let sel = Select::Own(selection);
    nck_dsa::sublayer(st, pages, table, r, &inputs, sel, dsa_scratch, &mut b.ao, DSA_Q)?;
    wres::act_quant(st, &mut b.ao, n, DSA_Q)?;
    linear(st, &a.wo, &b.ao, &mut b.out, &mut b.lin_ws, n)?;
    Ok(())
}

/// What [`attention_kernels`] writes into the block's cache for `r`'s rows of `b.input`, and nothing else: k and v from the
/// FP8-rounded input, the indexer's key from the input, then [`nck_dsa::kv_write`] and [`nck_dsa::ik_write`] as
/// [`nck_dsa::sublayer`] runs them (it writes a call's rows before it selects, and the writes read only the row itself).
#[allow(clippy::too_many_arguments)]
fn cache_writes(
    st: &Stream,
    w: &MtpWeights,
    b: &mut Bufs,
    kv_pages: &mut DevBuf,
    ik_pages: &mut DevBuf,
    table: &BlockTable,
    r: &Rows,
    n: usize,
) -> R<()> {
    let a = &w.attention;
    let i = &a.indexer;
    b.xq.copy_2d_from(0, DIM * 2, &b.input, 0, DIM * 2, DIM * 2, n, st)?;
    wres::act_quant(st, &mut b.xq, n, DIM)?;
    linear(st, &a.wk, &b.xq, &mut b.ak, &mut b.lin_ws, n)?;
    linear(st, &a.wv, &b.xq, &mut b.av, &mut b.lin_ws, n)?;
    bf16_linear(st, &b.input, &i.wk, &mut b.ik, &mut b.lin_f32, n, nck_dsa::ID)?;
    nck_dsa::kv_write(st, &b.ak, DSA_KV, &b.av, DSA_KV, kv_pages, table, r)?;
    nck_dsa::ik_write(st, &b.ik, nck_dsa::ID, &i.k_norm_w, &i.k_norm_b, DSA_NORM_EPS, ik_pages, table, r)?;
    Ok(())
}

/// The router and the routed experts of the block on `b.input` (the shortcut rows), into `b.out` (the trunk's `routed` step
/// for step). Only queues device work.
struct Routed<'a> {
    w: &'a super::weights::MoeWeights,
    experts: &'a Experts,
    scale: f32,
    eps: f32,
}

impl Routed<'_> {
    fn run(&self, st: &Stream, b: &mut Bufs, scratch: &mut Scratch, n: usize) -> R<()> {
        let w = self.w;
        nmc_ffn::router_logits(st, &b.input, &w.gate, &mut b.logits, n)?;
        nmc_ffn::route(st, &b.logits, &w.router_bias, self.scale, &mut b.pick, &mut b.weights, n)?;
        linear(st, &w.down, &b.input, &mut b.z, &mut b.lin_ws, n)?;
        wres::act_quant(st, &mut b.z, n, nmc_ffn::LATENT)?;
        self.experts.run(&b.z, Dtype::BF16, &b.pick, n, &mut b.expert_y, scratch, st)?;
        nmc_ffn::combine_norm(st, &b.expert_y, &b.weights, &w.expert_norm, self.eps, &mut b.zn, n)?;
        linear(st, &w.up, &b.zn, &mut b.out, &mut b.lin_ws, n)
    }
}

/// The argmax of a row (the lowest id among equal maxima; NaN never wins) and its gap to the runner-up.
pub fn argmax_margin(r: &[f32]) -> (u32, f32) {
    let (mut best, mut first, mut second) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in r.iter().enumerate() {
        if v > first {
            second = first;
            first = v;
            best = i;
        } else if v > second {
            second = v;
        }
    }
    (best as u32, first - second)
}

/// [`MtpOps`] has no error channel (the glue is pure arithmetic order): a device failure is a panic with the error, as the
/// engine's backends report a lost device.
impl MtpOps for DeviceMtp<'_> {
    fn dim(&self) -> usize {
        DIM
    }
    fn embed_norm(&mut self, tokens: &[u32]) -> Vec<f32> {
        self.try_embed_norm(tokens).unwrap_or_else(|e| panic!("{e}"))
    }
    fn norm(&mut self, norm: Norm, x: &[f32]) -> Vec<f32> {
        let w = match norm {
            Norm::Hidden => &self.norms[1],
            Norm::Attention => &self.norms[2],
            Norm::Ffn => &self.norms[3],
            Norm::Shortcut => &self.norms[4],
            Norm::Out => &self.norms[5],
        };
        let mut out = vec![0f32; x.len()];
        for (r, o) in x.chunks_exact(DIM).zip(out.chunks_exact_mut(DIM)) {
            rms_plain(r, w, self.eps, o);
        }
        out
    }
    fn act_quant(&mut self, x: &mut [f32], width: usize) {
        assert_eq!(x.len() % width, 0);
        let mut v = to_bf16_bits(x);
        wres::reference::act_quant(&mut v);
        x.copy_from_slice(&from_bf16_bits(&v));
    }
    fn mtp_linear(&mut self, cat: &[f32]) -> Vec<f32> {
        self.try_mtp_linear(cat).unwrap_or_else(|e| panic!("{e}"))
    }
    fn attention(&mut self, class: KvClass, rows: &[(usize, usize)], x: &[f32]) -> Vec<f32> {
        assert_eq!(class, KvClass::Mtp, "the drafter's block attends over its own cache only");
        self.try_attention(rows, x).unwrap_or_else(|e| panic!("{e}"))
    }
    fn moe_routed(&mut self, shortcut: &[f32]) -> Vec<f32> {
        self.try_routed(shortcut).unwrap_or_else(|e| panic!("{e}"))
    }
    fn moe_shared(&mut self, n2: &[f32]) -> Vec<f32> {
        self.try_shared(n2).unwrap_or_else(|e| panic!("{e}"))
    }
    fn head(&mut self, o: &[f32]) -> Vec<(u32, f32)> {
        self.try_head(o).unwrap_or_else(|e| panic!("{e}"))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::forward::tests::{dsa_weights, exl3, f32_buf, ids, moe_weights, small, Rng, VOCAB, WINDOW};
    use super::super::forward::Forward;
    use super::super::mtp::{draft_round, DraftJob, MtpCursor};
    use super::super::weights::NemoChonkWeights;
    use super::*;
    use gb_engine::Proposal;

    const DEPTH: usize = 3;

    fn mtp_weights(r: &mut Rng, cfg: &NemoChonkConfig) -> MtpWeights {
        MtpWeights {
            linear: exl3(r, 2 * DIM, DIM, 4),
            norm_e: f32_buf(r, DIM, 0.5, 1.5),
            norm_h: f32_buf(r, DIM, 0.5, 1.5),
            norm_out: f32_buf(r, DIM, 0.5, 1.5),
            attention: dsa_weights(r),
            moe: moe_weights(r, cfg),
        }
    }

    pub(crate) fn setup() -> (NemoChonkConfig, NemoChonkWeights, MtpWeights) {
        let (cfg, w) = small();
        let m = mtp_weights(&mut Rng(0x6d74_7031), &cfg);
        (cfg, w, m)
    }

    #[test]
    fn a_hidden_row_outside_the_buffer_is_refused() {
        assert!(check_hidden_rows(0, &[0, 6, 7], 8).is_ok());
        assert!(check_hidden_rows(0, &[], 0).is_ok());
        let e = check_hidden_rows(3, &[0, 8, 1], 8).unwrap_err().to_string();
        assert!(e.contains("slot 3: hidden row 8 of a buffer of 8 rows"), "{e}");
    }

    /// A round checks its jobs' hidden rows against the buffer it reads, before it writes anything.
    #[test]
    fn a_round_refuses_a_hidden_row_outside_its_buffer() {
        if !gb_cuda::rt::device_available() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let (cfg, w, mw) = setup();
        let st = Stream::new().unwrap();
        let mut m = DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, 1, WINDOW).unwrap();
        let hidden = DevBuf::zeroed(4 * DIM * 2).unwrap();
        let cursors = [MtpCursor::default()];
        let mut inputs = |rows: &[usize]| {
            let job = DeviceJob { slot: 0, tokens: &[1, 2, 3], hidden_rows: rows, depth: 1 };
            m.round_inputs(&st, &cursors, &[job], &hidden)
        };
        assert!(inputs(&[0, 3]).is_ok());
        let e = inputs(&[0, 4]).unwrap_err().to_string();
        assert!(e.contains("hidden row 4 of a buffer of 4 rows"), "{e}");
        st.sync().unwrap();
    }

    fn row_bits(f: &Forward, st: &Stream, row: usize) -> Vec<u32> {
        st.sync().unwrap();
        f.logits().to_vec::<u32>().unwrap()[row * VOCAB..(row + 1) * VOCAB].to_vec()
    }

    fn pick(bits: &[u32]) -> u32 {
        let r: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
        argmax_margin(&r).0
    }

    fn hidden_rows(f: &Forward, st: &Stream, rows: usize) -> Vec<f32> {
        st.sync().unwrap();
        from_bf16_bits(&f.hidden().to_vec::<u16>().unwrap()[..rows * DIM])
    }

    /// Greedy serial decode, one row a call after a 128-row-call prompt: the sequence and, per generated token, the bits of the
    /// logits row it was taken from.
    fn serial(f: &mut Forward, st: &Stream, prompt: &[u32], slot: usize, gen: usize) -> (Vec<u32>, Vec<Vec<u32>>) {
        f.reset_slot(st, slot).unwrap();
        let mut last = vec![];
        for c in prompt.chunks(128) {
            f.advance(st, c, &[c.len()], &[slot]).unwrap();
            last = row_bits(f, st, c.len() - 1);
        }
        let mut toks = prompt.to_vec();
        let mut rows = vec![];
        for _ in 0..gen {
            let t = pick(&last);
            toks.push(t);
            rows.push(last);
            f.advance(st, &[t], &[1], &[slot]).unwrap();
            last = row_bits(f, st, 0);
        }
        (toks, rows)
    }

    /// One stream of a drafted run.
    struct Stream1 {
        slot: usize,
        toks: Vec<u32>,
        rows: Vec<Vec<u32>>,
        pending: Vec<f32>,
        proposals: Vec<Proposal>,
        /// The serial run's sequence: drafts are replaced by its tokens at random (the forced arm), so every keep happens.
        oracle: Option<(Vec<u32>, Rng)>,
        keeps: Vec<usize>,
        /// Where `pending` sits in the trunk's hidden rows after the last verify (a device round reads them there).
        hidden_at: Option<usize>,
    }

    /// Drafted decode of several streams together until each has `gen` generated tokens: the prompts are prefilled (the drafter
    /// fed every prompt row's hidden row), then each round drafts with the MTP block, verifies every stream's window in one
    /// trunk call, accepts greedily and commits.
    #[allow(clippy::too_many_arguments)]
    fn drafted(
        f: &mut Forward,
        mtp: &mut DeviceMtp,
        st: &Stream,
        prompts: &[&[u32]],
        slots: &[usize],
        gen: usize,
        oracles: Vec<Option<(Vec<u32>, Rng)>>,
        device: bool,
    ) -> (Vec<Stream1>, Vec<MtpCursor>) {
        let mut cursors = vec![MtpCursor::default(); mtp.slots];
        let mut ss: Vec<Stream1> = Vec::new();
        for ((p, &slot), oracle) in prompts.iter().zip(slots).zip(oracles) {
            f.reset_slot(st, slot).unwrap();
            let (mut pending, mut last) = (vec![], vec![]);
            for c in p.chunks(97) {
                f.advance(st, c, &[c.len()], &[slot]).unwrap();
                pending.extend(hidden_rows(f, st, c.len()));
                last = row_bits(f, st, c.len() - 1);
            }
            let mut toks = p.to_vec();
            toks.push(pick(&last));
            ss.push(Stream1 { slot, toks, rows: vec![last], pending, proposals: vec![], oracle, keeps: vec![], hidden_at: None });
        }
        let start: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
        while ss.iter().zip(&start).any(|(s, &p)| s.toks.len() - p < gen) {
            let live: Vec<usize> = (0..ss.len()).filter(|&i| ss[i].toks.len() - start[i] < gen).collect();
            let props: Vec<Option<Proposal>> = if device {
                // after a verify the catch-up rows are the trunk's own hidden rows; after the prefill, uploaded ones
                let upload = live.iter().any(|&i| ss[i].hidden_at.is_none());
                let mut host = vec![];
                let mut idx: Vec<Vec<usize>> = vec![];
                for &i in &live {
                    let n = ss[i].pending.len() / DIM;
                    let at = if upload { host.len() / DIM } else { ss[i].hidden_at.unwrap() };
                    idx.push((at..at + n).collect());
                    host.extend_from_slice(&ss[i].pending);
                }
                let up = DevBuf::from_slice(&to_bf16_bits(&host)).unwrap();
                let jobs: Vec<DeviceJob> = live
                    .iter()
                    .zip(&idx)
                    .map(|(&i, ix)| DeviceJob { slot: ss[i].slot, tokens: &ss[i].toks, hidden_rows: ix, depth: DEPTH })
                    .collect();
                let shape = mtp.round(st, &mut cursors, &jobs, if upload { &up } else { f.hidden() }).unwrap();
                st.sync().unwrap();
                mtp.proposals(&shape).unwrap().into_iter().map(Some).collect()
            } else {
                let jobs: Vec<DraftJob> = live
                    .iter()
                    .map(|&i| DraftJob { slot: ss[i].slot, tokens: &ss[i].toks, hidden: &ss[i].pending, depth: DEPTH })
                    .collect();
                draft_round(mtp, &mut cursors, &jobs)
            };
            let (mut ids, mut lens, mut vslots, mut drafts) = (vec![], vec![], vec![], vec![]);
            for (&i, p) in live.iter().zip(props) {
                let s = &mut ss[i];
                let p = p.expect("every stream has a token to draft from");
                s.proposals.push(p.clone());
                let mut d = p.tokens;
                if let Some((o, r)) = &mut s.oracle {
                    let at = s.toks.len();
                    for (k, t) in d.iter_mut().enumerate() {
                        let x = r.next();
                        *t = match (x % 4, o.get(at + k)) {
                            (0, _) | (_, None) => (x >> 8) as u32 % VOCAB as u32,
                            (_, Some(&t)) => t,
                        };
                    }
                }
                ids.push(*s.toks.last().unwrap());
                ids.extend_from_slice(&d);
                lens.push(d.len() + 1);
                vslots.push(s.slot);
                drafts.push(d);
            }
            f.verify(st, &ids, &lens, &vslots).unwrap();
            let mut base = 0;
            let mut keeps = vec![];
            let mut news = vec![];
            for (d, &n) in drafts.iter().zip(&lens) {
                let rows: Vec<Vec<u32>> = (0..n).map(|k| row_bits(f, st, base + k)).collect();
                let mut acc = 0;
                while acc < d.len() && pick(&rows[acc]) == d[acc] {
                    acc += 1;
                }
                let mut new: Vec<u32> = d[..acc].to_vec();
                new.push(pick(&rows[acc]));
                keeps.push(acc + 1);
                news.push((new, rows[..=acc].to_vec(), base));
                base += n;
            }
            let hid = hidden_rows(f, st, base);
            f.commit(st, &keeps).unwrap();
            for ((&i, (new, rows, b)), &k) in live.iter().zip(news).zip(&keeps) {
                let s = &mut ss[i];
                s.toks.extend(new);
                s.rows.extend(rows);
                s.pending = hid[b * DIM..(b + k) * DIM].to_vec();
                s.hidden_at = Some(b);
                s.keeps.push(k);
            }
        }
        (ss, cursors)
    }

    pub(crate) fn same_proposals(what: &str, a: &[Proposal], b: &[Proposal]) {
        assert_eq!(a.len(), b.len(), "{what}: rounds");
        for (k, (x, y)) in a.iter().zip(b).enumerate() {
            let bits = |p: &Proposal| p.margin.iter().map(|m| m.to_bits()).collect::<Vec<_>>();
            assert_eq!((&x.tokens, bits(x)), (&y.tokens, bits(y)), "{what}: round {k}");
        }
    }

    /// A drafter's proposal for `toks` from scratch: a fresh trunk prefills every committed row, a fresh drafter catches up on
    /// all of them in one round.
    fn fresh_proposal(cfg: &NemoChonkConfig, w: &NemoChonkWeights, mw: &MtpWeights, st: &Stream, toks: &[u32]) -> Proposal {
        let mut g = Forward::new(cfg, w, 1, WINDOW).unwrap();
        let mut hid = vec![];
        for c in toks[..toks.len() - 1].chunks(128) {
            g.advance(st, c, &[c.len()], &[0]).unwrap();
            hid.extend(hidden_rows(&g, st, c.len()));
        }
        let mut m = DeviceMtp::new(cfg, mw, &w.embed, &w.head, 1, WINDOW).unwrap();
        let mut cur = vec![MtpCursor::default()];
        draft_round(&mut m, &mut cur, &[DraftJob { slot: 0, tokens: toks, hidden: &hid, depth: DEPTH }]).pop().unwrap().unwrap()
    }

    /// The device glue's norms (all three forms, a gathered source) and argmax are the host glue's bits: `rms_plain` and
    /// `argmax_margin` (ties, NaN, -inf, a lone finite value, all NaN, +inf).
    #[test]
    fn the_device_norms_and_argmax_are_the_host_glue_bits() {
        if !gb_cuda::rt::device_available() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let st = Stream::new().unwrap();
        let mut r = Rng(0x6e6f_726d);
        let rows = 5;
        let host_bf16 = |n: usize, mag: f32, r: &mut Rng| -> Vec<f32> { (0..n).map(|_| bf16(r.uniform(-mag, mag))).collect() };
        let w: Vec<f32> = (0..DIM).map(|_| r.uniform(0.5, 1.5)).collect();
        let wd = DevBuf::from_slice(&w).unwrap();
        let eps = 1e-6;
        let table = host_bf16(9 * DIM, 3.0, &mut r);
        let a = host_bf16(rows * DIM, 2.0, &mut r);
        let b = host_bf16(rows * DIM, 2.0, &mut r);
        let c = host_bf16(rows * DIM, 2.0, &mut r);
        let up = |x: &[f32]| DevBuf::from_slice(&to_bf16_bits(x)).unwrap();
        let (td, ad, bd, cd) = (up(&table), up(&a), up(&b), up(&c));
        let src: Vec<i32> = vec![7, 0, 7, 3, 8];
        let sd = DevBuf::from_slice(&src).unwrap();
        let mut out = DevBuf::zeroed(rows * 2 * DIM * 2).unwrap();
        let mut aux = DevBuf::zeroed(rows * DIM * 2).unwrap();
        let rms_rows = |x: &[f32]| -> Vec<f32> {
            let mut o = vec![0f32; x.len()];
            for (xr, or) in x.chunks_exact(DIM).zip(o.chunks_exact_mut(DIM)) {
                rms_plain(xr, &w, eps, or);
            }
            o
        };
        let got = |out: &DevBuf, at: usize, stride: usize| -> Vec<f32> {
            st.sync().unwrap();
            let v = from_bf16_bits(&out.to_vec::<u16>().unwrap());
            (0..rows).flat_map(|i| v[at + i * stride..at + i * stride + DIM].to_vec()).collect()
        };
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        // gathered rows, into the second half of 2 x 3072 rows
        nck_mtp::norm(&st, NormIn::Rows { a: &td, stride: DIM, src: Some((&sd, 9)) }, &wd, eps, &mut out, DIM, 2 * DIM, rows)
            .unwrap();
        let x: Vec<f32> = src.iter().flat_map(|&i| table[i as usize * DIM..(i as usize + 1) * DIM].to_vec()).collect();
        assert_eq!(bits(&got(&out, DIM, 2 * DIM)), bits(&rms_rows(&x)), "gathered rows");
        // a + b, with bf16(a + b) kept
        nck_mtp::norm(&st, NormIn::Sum { a: &ad, b: &bd, rounded: &mut aux }, &wd, eps, &mut out, 0, DIM, rows).unwrap();
        let s: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        assert_eq!(bits(&got(&out, 0, DIM)), bits(&rms_rows(&s)), "a + b");
        assert_eq!(bits(&got(&aux, 0, DIM)), bits(&s.iter().map(|v| bf16(*v)).collect::<Vec<_>>()), "bf16(a + b)");
        // bf16(a + b) + c
        nck_mtp::norm(&st, NormIn::SumThenAdd { a: &ad, b: &bd, c: &cd }, &wd, eps, &mut out, 0, DIM, rows).unwrap();
        let f: Vec<f32> = a.iter().zip(&b).zip(&c).map(|((x, y), z)| bf16(x + y) + z).collect();
        assert_eq!(bits(&got(&out, 0, DIM)), bits(&rms_rows(&f)), "bf16(a + b) + c");
        // argmax and margin
        let vocab = 70_001;
        let mut l: Vec<f32> = (0..8 * vocab).map(|_| r.uniform(-30.0, 30.0)).collect();
        let at = |i: usize| i * vocab;
        l[at(1) + 9] = 50.0; // a tie for the lead: the lower index wins, margin 0
        l[at(1) + 60_000] = 50.0;
        l[at(2)..at(3)].fill(f32::NAN);
        l[at(2) + 33] = -2.0; // one finite value among NaNs
        l[at(3)..at(4)].fill(f32::NAN); // all NaN
        l[at(4)..at(5)].fill(f32::NEG_INFINITY);
        l[at(4) + 5] = f32::NAN;
        l[at(5)] = f32::INFINITY; // +inf leads
        l[at(6) + vocab - 1] = 40.0; // the lead at the last index
        l[at(6) + 2] = 40.0 - 1e-5;
        let ld = DevBuf::from_slice(&l).unwrap();
        let mut pk = DevBuf::zeroed(16 * 4).unwrap();
        let mut mg = DevBuf::zeroed(16 * 4).unwrap();
        let mut next = DevBuf::zeroed(8 * 4).unwrap();
        nck_mtp::argmax(&st, &ld, vocab, 8, &mut pk, &mut mg, 3, 1, Some(&mut next)).unwrap();
        st.sync().unwrap();
        let (p, m, nx) = (pk.to_vec::<i32>().unwrap(), mg.to_vec::<f32>().unwrap(), next.to_vec::<i32>().unwrap());
        for i in 0..8 {
            let (hp, hm) = argmax_margin(&l[at(i)..at(i + 1)]);
            assert_eq!((p[3 + i] as u32, nx[i] as u32), (hp, hp), "row {i}: pick");
            let same = m[3 + i].to_bits() == hm.to_bits() || (m[3 + i].is_nan() && hm.is_nan());
            assert!(same, "row {i}: margin {} vs {hm}", m[3 + i]);
        }
    }

    /// A device round is the host glue's round, every bit: drafted decode of two streams with the device round gives the
    /// host round's proposals (tokens and margin bits), tokens and keeps, and leaves the same cache bytes; its catch-up rows
    /// read the trunk's hidden rows in place after every verify.
    #[test]
    fn a_device_round_equals_the_host_glue_round() {
        if !gb_cuda::rt::device_available() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let (cfg, w, mw) = setup();
        let st = Stream::new().unwrap();
        let mut r = Rng(0x6465_7631);
        let (pa, pb) = (ids(&mut r, 45), ids(&mut r, 30));
        let gen = 24;
        let mut reference = Forward::new(&cfg, &w, 1, WINDOW).unwrap();
        let (oa, _) = serial(&mut reference, &st, &pa, 0, gen + 2 * DEPTH);
        let (ob, _) = serial(&mut reference, &st, &pb, 0, gen + 2 * DEPTH);
        for forced in [false, true] {
            // forced: drafts taken from the serial run at random, so keeps of every length occur
            let oracles = || -> Vec<Option<(Vec<u32>, Rng)>> {
                if forced {
                    vec![Some((oa.clone(), Rng(0x6f31))), Some((ob.clone(), Rng(0x6f32)))]
                } else {
                    vec![None, None]
                }
            };
            let run = |device: bool| {
                let mut f = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
                f.enable_verify(16).unwrap();
                let mut m = DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, 2, WINDOW).unwrap();
                let (ss, _) = drafted(&mut f, &mut m, &st, &[&pa, &pb], &[1, 0], gen, oracles(), device);
                st.sync().unwrap();
                (ss, m.kv_pages.to_vec::<u8>().unwrap(), m.ik_pages.to_vec::<u8>().unwrap())
            };
            let (host, hk, hi) = run(false);
            let (dev, dk, di) = run(true);
            for (k, (h, d)) in host.iter().zip(&dev).enumerate() {
                same_proposals(&format!("forced {forced}: stream {k}"), &h.proposals, &d.proposals);
                assert_eq!((&h.toks, &h.keeps), (&d.toks, &d.keeps), "forced {forced}: stream {k}");
            }
            assert!(hk == dk && hi == di, "forced {forced}: the drafter's cache differs");
            let rounds: usize = dev.iter().map(|s| s.keeps.len()).sum();
            eprintln!("device round, forced {forced}: {rounds} stream rounds equal");
        }
    }

    /// The memory plan prices what the drafter allocates, byte for byte: its call buffers and workspaces, its block table a
    /// slot, and its cache pages at 660 B a token.
    #[test]
    fn the_priced_drafter_bytes_equal_the_allocated_bytes() {
        if !gb_cuda::rt::device_available() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        use super::super::memory::{drafter_buffer_lines, drafter_table_bytes_per_slot};
        let (cfg, w, mw) = setup();
        for (slots, window) in [(1usize, WINDOW), (2, WINDOW), (3, 5_000)] {
            let m = DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, slots, window).unwrap();
            let (buffers, table, pages) = m.allocated_bytes();
            let lines = drafter_buffer_lines(&cfg, VOCAB as u64, window as u64);
            let priced: u64 = lines.iter().map(|l| l.1).sum();
            assert_eq!(buffers as u64, priced, "{slots} slots of {window}: {lines:?}");
            assert_eq!(table as u64, slots as u64 * drafter_table_bytes_per_slot(window as u64));
            assert_eq!(pages, slots * window.div_ceil(nck_dsa::PAGE) * nck_dsa::PAGE * 660);
        }
    }

    /// Drafted decode equals serial decode, token for token and logit bit for logit bit, with the block's own drafts and with
    /// drafts forced from the serial run so that every keep from 1 to depth + 1 happens; afterwards the drafter's next proposal
    /// equals that of a fresh drafter that only ever saw the committed rows (rejected drafts left no trace in its cache).
    #[test]
    fn drafted_decode_equals_serial_decode() {
        if !gb_cuda::rt::device_available() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let (cfg, w, mw) = setup();
        let st = Stream::new().unwrap();
        let mut r = Rng(0x6d74_7032);
        let prompt = ids(&mut r, 45);
        let gen = 40;
        let mut reference = Forward::new(&cfg, &w, 1, WINDOW).unwrap();
        let (want, want_rows) = serial(&mut reference, &st, &prompt, 0, gen + 2 * DEPTH);
        for forced in [false, true] {
            let mut f = Forward::new(&cfg, &w, 1, WINDOW).unwrap();
            f.enable_verify(16).unwrap();
            let mut mtp = DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, 1, WINDOW).unwrap();
            let oracle = forced.then(|| (want.clone(), Rng(0x6f72_6331)));
            let (mut got, mut cursors) = drafted(&mut f, &mut mtp, &st, &[&prompt], &[0], gen, vec![oracle], false);
            let s = got.pop().unwrap();
            let n = s.toks.len();
            assert_eq!(s.toks[..], want[..n], "forced {forced}: tokens");
            for (k, (a, b)) in s.rows.iter().zip(&want_rows).enumerate() {
                assert!(a == b, "forced {forced}: the logits of generated token {k} differ");
            }
            let mut seen = s.keeps.clone();
            seen.sort();
            seen.dedup();
            eprintln!("forced {forced}: {} rounds, {} tokens, keeps seen {seen:?}", s.keeps.len(), n - prompt.len());
            if forced {
                assert_eq!(seen, (1..=DEPTH + 1).collect::<Vec<_>>(), "forced arm: every keep");
            }
            let live =
                draft_round(&mut mtp, &mut cursors, &[DraftJob { slot: 0, tokens: &s.toks, hidden: &s.pending, depth: DEPTH }])
                    .pop()
                    .unwrap()
                    .unwrap();
            same_proposals(
                &format!("forced {forced}: live vs fresh drafter"),
                &[live],
                &[fresh_proposal(&cfg, &w, &mw, &st, &s.toks)],
            );
        }
    }

    /// Two streams drafted and verified together give each stream the tokens, logits and proposals it gets alone.
    #[test]
    fn two_streams_drafted_together_get_their_solo_bits() {
        if !gb_cuda::rt::device_available() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let (cfg, w, mw) = setup();
        let st = Stream::new().unwrap();
        let mut r = Rng(0x6d74_7033);
        let (pa, pb) = (ids(&mut r, 31), ids(&mut r, 9));
        let gen = 24;
        let mut reference = Forward::new(&cfg, &w, 1, WINDOW).unwrap();
        let (oa, _) = serial(&mut reference, &st, &pa, 0, gen + 2 * DEPTH);
        let (ob, _) = serial(&mut reference, &st, &pb, 0, gen + 2 * DEPTH);
        let oracles = || vec![Some((oa.clone(), Rng(0x6f72_6332))), Some((ob.clone(), Rng(0x6f72_6333)))];
        let mut f = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        f.enable_verify(16).unwrap();
        let mut mtp = DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, 2, WINDOW).unwrap();
        let (both, _) = drafted(&mut f, &mut mtp, &st, &[&pa, &pb], &[1, 0], gen, oracles(), false);
        for (k, (p, slot)) in [(&pa, 1usize), (&pb, 0)].into_iter().enumerate() {
            let mut g = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
            g.enable_verify(16).unwrap();
            let mut m = DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, 2, WINDOW).unwrap();
            let (mut alone, _) = drafted(&mut g, &mut m, &st, &[p], &[slot], gen, vec![oracles().swap_remove(k)], false);
            let alone = alone.pop().unwrap();
            let b = &both[k];
            let n = b.toks.len().min(alone.toks.len()).min(p.len() + gen);
            assert_eq!(b.toks[..n], alone.toks[..n], "stream {k}: tokens");
            assert!(b.rows[..gen] == alone.rows[..gen], "stream {k}: logits");
            same_proposals(&format!("stream {k}"), &b.proposals, &alone.proposals);
            assert_eq!(b.keeps, alone.keeps, "stream {k}: keeps");
        }
    }

    /// A catch-up of more than 128 rows (run in calls of 128) and past the 2,048-position selection size gives the bits of the
    /// same rows fed over rounds of uneven sizes, each leaving speculative rows that the next round overwrites.
    #[test]
    fn a_long_catch_up_equals_the_same_rows_fed_over_rounds() {
        if !gb_cuda::rt::device_available() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let (cfg, w, mw) = setup();
        let st = Stream::new().unwrap();
        let toks = ids(&mut Rng(0x6d74_7034), 2_100);
        let one = fresh_proposal(&cfg, &w, &mw, &st, &toks);
        let mut f = Forward::new(&cfg, &w, 1, WINDOW).unwrap();
        let mut hid = vec![];
        for c in toks[..toks.len() - 1].chunks(128) {
            f.advance(&st, c, &[c.len()], &[0]).unwrap();
            hid.extend(hidden_rows(&f, &st, c.len()));
        }
        let mut m = DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, 1, WINDOW).unwrap();
        assert_eq!((m.max_depth(10), m.max_depth(WINDOW), m.max_depth(WINDOW + 2)), (super::super::mtp::MAX_DEPTH, 2, 0));
        let mut cur = vec![MtpCursor::default()];
        let (mut len, mut last) = (0, None);
        for step in [2usize, 1, 77, 130, 5, 300, 2, 1_000, 129].iter().cycle() {
            len = (len + step).min(toks.len());
            let start = cur[0].done;
            let job = DraftJob { slot: 0, tokens: &toks[..len], hidden: &hid[start * DIM..(len - 1) * DIM], depth: DEPTH };
            last = draft_round(&mut m, &mut cur, &[job]).pop().unwrap();
            if len == toks.len() {
                break;
            }
        }
        same_proposals("rounds vs one long catch-up", &[last.unwrap()], &[one]);
    }

    fn fnv64(h: u64, bytes: &[u8]) -> u64 {
        bytes.iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
    }

    /// Golden hashes of the MTP drafter on the device over the synthetic trunk ([`setup`]), no pack needed: two streams drafted
    /// together at depth [`DEPTH`] for 24 tokens, free and with forced drafts (the serial run's tokens at random, so keeps of every
    /// length occur): each stream's proposals (tokens and the bits of their margins), its first 24 generated tokens (the same in
    /// both arms: drafts never change a committed token) and its keeps, and the drafter's cache pages (K/V and indexer keys). Every kernel of a device round feeds them: the glue's norms, gather and
    /// argmax (`gb_cuda::nck_mtp`), the block's FP8 rounding, attention, indexer and experts, its EXL3 linears and the shared head.
    /// `scripts/gpu_gate.sh` diffs the output against `testdata/gpu/golden_nemochonk_mtp.txt`.
    ///
    ///     REXL3_GOLDEN_OUT=testdata/gpu/golden_nemochonk_mtp.txt cargo test --release -p gb-model --lib golden_nemochonk_mtp_hashes -- --ignored
    #[test]
    #[ignore]
    fn golden_nemochonk_mtp_hashes() {
        if !gb_cuda::rt::device_available() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let path = std::env::var("REXL3_GOLDEN_OUT").expect("REXL3_GOLDEN_OUT");
        let (cfg, w, mw) = setup();
        let st = Stream::new().unwrap();
        let mut r = Rng(0x676f_6c64_6d74);
        let (pa, pb) = (ids(&mut r, 45), ids(&mut r, 30));
        let gen = 24;
        let mut reference = Forward::new(&cfg, &w, 1, WINDOW).unwrap();
        let (oa, _) = serial(&mut reference, &st, &pa, 0, gen + 2 * DEPTH);
        let (ob, _) = serial(&mut reference, &st, &pb, 0, gen + 2 * DEPTH);
        let mut out = String::new();
        let mut committed: Vec<Vec<u32>> = vec![];
        for forced in [false, true] {
            let oracles =
                if forced { vec![Some((oa.clone(), Rng(0x6f31))), Some((ob.clone(), Rng(0x6f32)))] } else { vec![None, None] };
            let mut f = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
            f.enable_verify(16).unwrap();
            let mut m = DeviceMtp::new(&cfg, &mw, &w.embed, &w.head, 2, WINDOW).unwrap();
            let (ss, _) = drafted(&mut f, &mut m, &st, &[&pa, &pb], &[1, 0], gen, oracles, true);
            st.sync().unwrap();
            for (k, (s, p)) in ss.iter().zip([&pa, &pb]).enumerate() {
                let toks = &s.toks[..p.len() + gen];
                if forced {
                    assert_eq!(toks, &committed[k][..], "stream {k}: forced drafts changed a committed token");
                } else {
                    committed.push(toks.to_vec());
                }
                let mut hp = 0xcbf29ce484222325;
                for p in &s.proposals {
                    hp = p.tokens.iter().fold(hp, |h, t| fnv64(h, &t.to_le_bytes()));
                    hp = p.margin.iter().fold(hp, |h, m| fnv64(h, &m.to_bits().to_le_bytes()));
                }
                let ht = toks.iter().fold(0xcbf29ce484222325, |h, t| fnv64(h, &t.to_le_bytes()));
                let hk = s.keeps.iter().fold(0xcbf29ce484222325, |h, k| fnv64(h, &(*k as u64).to_le_bytes()));
                out += &format!(
                    "forced {forced} stream {k} rounds {} proposals {hp:016x} tokens {ht:016x} keeps {hk:016x}\n",
                    s.proposals.len()
                );
            }
            let (kv, ik) = m.cache_bytes().unwrap();
            out += &format!(
                "forced {forced} cache kv {:016x} ik {:016x}\n",
                fnv64(0xcbf29ce484222325, &kv),
                fnv64(0xcbf29ce484222325, &ik)
            );
        }
        std::fs::write(path, out).unwrap();
    }
}
