//! The serial MiniCPM5-MoE forward: embedding, 28 full-attention layers, dense layer-0 MLP or routed MoE,
//! final T5 norm and the untied exact-vocabulary head.
//!
//! This is the M5a correctness core, not the parallel serving runtime. It deliberately runs one non-blocking stream and
//! reuses one set of row-invariant scratch for every layer. Prefill arithmetic is chosen once per *whole prompt*:
//! prompts of at most 128 tokens use the decode/GEMV EXL3 kernels for every chunk, longer prompts use the pinned
//! GEMM kernels for every chunk. Chunking therefore cannot change a row's bits. MoE rows above the fused decode
//! kernel's 64-row launch limit are cut into independent 64-row pieces on the same stream; every piece is row-invariant,
//! while attention prefill uses independent 1,024-row pieces (decode attention stays at 64 rows).

use super::config::MiniCpm5MoeConfig;
use super::device::{FfnWeights, MiniCpm5Weights};
use super::spec::{SpecAsk, SpecProposal, SpecRig};
use super::state::ModelState;
use crate::error::ModelError;
use crate::forward::{Candidates, HeadMode};
use crate::graph_cache::{GraphLru, GRAPH_CACHE_CAP};
use crate::kvtables::KvTables;
use crate::rows::RowBatch;
use gb_cuda::attention::{BlockTable, RowIndex};
use gb_cuda::exl3_linear::{linear_workspace_bytes, prefill_scratch_bytes, Dtype, Exl3Weights};
use gb_cuda::fmoe::cast_f32_to_bf16;
use gb_cuda::glue;
use gb_cuda::graph::{is_capture_code, is_sticky, CaptureError, Graph};
use gb_cuda::logprob;
use gb_cuda::minicpm5_attn::{self, AttnWorkspace, BLOCK_TOKENS, HEADS, HEAD_DIM, KV_HEADS, MAX_POSITIONS};
use gb_cuda::minicpm5_glue::{self, RopeTable};
use gb_cuda::minicpm5_moe::{self, DecodeScratch, MoePrefillScratch, OutDtype, DIMS, KC};
use gb_cuda::minicpm5_router;
use gb_cuda::rt::{HostStage, Stream};
use gb_cuda::DevBuf;
use std::collections::BTreeMap;

/// Decode windows are 64 rows (the serving window and the fused MoE decode's launch width).
pub const WINDOW_ROWS: usize = 64;
/// Rows of one tensor-core attention prefill launch.  This is deliberately wider than the decode window: a row's
/// attention arithmetic is positional and independent of the launch width, while 1,024 rows give the flash kernel ample
/// row blocks and align the shallow/deep split with one whole launch.  The full-context attention workspace grows by
/// only 8,448 bytes over the old 64-row scalar allocation (the sizing tests pin the exact figure).
pub const ATTN_PREFILL_ROWS: usize = 1024;
/// The prefill arithmetic boundary. It applies to the prompt's total length, never to one chunk's row count.
pub const PREFILL_GEMV_ROWS: usize = 128;
/// Serving prefill chunks are capped at 4,096 rows.
pub const MAX_PREFILL_ROWS: usize = 4096;
/// Candidates per row the LM head's top-k can return.
pub const MAX_CANDIDATES: usize = 64;

/// Which EXL3 arithmetic a whole prompt uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillPath {
    /// Decode-path row-invariant EXL3 arithmetic (the whole prompt is at most 128 rows).
    Gemv,
    /// Pinned cuBLASLt prefill arithmetic (the whole prompt is over 128 rows).
    Gemm,
}

impl PrefillPath {
    pub fn for_prompt(total_rows: usize) -> Self {
        if total_rows <= PREFILL_GEMV_ROWS {
            PrefillPath::Gemv
        } else {
            PrefillPath::Gemm
        }
    }
}

/// The attention grid a captured graph was sized for: a power-of-two bucket of 512-token chunks covering the live
/// context (the kernel skips chunks past each row's position, so one graph stays exact while the context grows inside
/// its bucket).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AttnGrid(usize);

impl AttnGrid {
    pub fn cover(live: usize, max_context: usize) -> Self {
        Self((live.div_ceil(512).next_power_of_two() * 512).min(max_context).max(live))
    }
    pub fn ctx(self) -> usize {
        self.0
    }
    pub fn covers(self, live: usize) -> bool {
        live <= self.0
    }
}

/// The shape a captured window graph was recorded for. Pure attention is row-invariant: slots, positions and sequence
/// boundaries are device inputs, so only the launch width, the candidate count and the attention grid are host decisions.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct WindowKey {
    rows: usize,
    count: usize,
    attn_grid: AttnGrid,
}

/// `REXL3_GRAPHS=0`, the switch of the other families that capture graphs, read when a capture decision is made rather than only at boot.
fn graphs_off() -> bool {
    std::env::var("REXL3_GRAPHS").is_ok_and(|v| v == "0")
}

/// Write `v` at the start of `dst` in the order of `st`; the stage keeps the host bytes until the next stream sync.
fn put<T: Copy>(stage: &mut HostStage, dst: &mut DevBuf, v: &[T], st: &Stream) -> Result<(), gb_cuda::CudaError> {
    stage.upload(dst, v, st)
}

/// Write a row index's two arrays in the order of `st` (`RowIndex::upload` is a pair of legacy-stream copies, which a
/// non-blocking stream does not order against).
fn put_row_index(
    stage: &mut HostStage,
    idx: &mut RowIndex,
    slots: &[i32],
    pos: &[i32],
    st: &Stream,
) -> Result<(), gb_cuda::CudaError> {
    assert!(slots.len() == pos.len() && slots.len() <= idx.slot.bytes() / 4);
    stage.upload(&mut idx.slot, slots, st)?;
    stage.upload(&mut idx.pos, pos, st)
}

/// Construction sizes of a serial model. `kv_pages` is the shared 256-token-page pool size; `max_context` is the largest
/// absolute position plus one that a sequence may reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelOptions {
    pub slots: usize,
    pub kv_pages: usize,
    pub max_context: usize,
    pub prefill_rows: usize,
}

impl ModelOptions {
    pub fn new(slots: usize, max_context: usize, prefill_rows: usize) -> Self {
        let kv_pages = max_context.div_ceil(BLOCK_TOKENS).max(1);
        Self { slots, kv_pages, max_context, prefill_rows }
    }
}

/// Device bytes of model-owned scratch, by category. Weights and KV pages are accounted separately.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelBytes {
    pub rope: u64,
    pub row_indices: u64,
    pub block_table: u64,
    pub activations: u64,
    pub attention_workspace: u64,
    pub linear_decode_workspace: u64,
    pub linear_prefill_workspace: u64,
    pub moe_decode_scratch: u64,
    pub moe_prefill_scratch: u64,
    pub logits_and_topk: u64,
}

impl ModelBytes {
    pub fn total(&self) -> u64 {
        self.rope
            + self.row_indices
            + self.block_table
            + self.activations
            + self.attention_workspace
            + self.linear_decode_workspace
            + self.linear_prefill_workspace
            + self.moe_decode_scratch
            + self.moe_prefill_scratch
            + self.logits_and_topk
    }
}

#[allow(clippy::too_many_arguments)]
fn linear(
    w: &Exl3Weights,
    x: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    path: PrefillPath,
    decode_ws: &mut DevBuf,
    prefill_ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), gb_cuda::CudaError> {
    match path {
        PrefillPath::Gemv => w.forward(x, y, rows, Dtype::BF16, Dtype::BF16, decode_ws, st),
        PrefillPath::Gemm => w.forward_prefill_pinned(x, y, rows, Dtype::BF16, prefill_ws, st),
    }
}

/// The serial text model. Pure attention needs no commit replay: speculative rows that are not accepted sit at future
/// positions, are causally invisible, and are overwritten when another row is tried at the same position.
pub struct MiniCpm5MoeModel {
    pub cfg: MiniCpm5MoeConfig,
    pub w: MiniCpm5Weights,
    pub kv: Vec<gb_cuda::minicpm5_attn::KvPool>,
    pub kv_tab: KvTables,
    pub table: BlockTable,
    pub stream: Stream,
    pub opts: ModelOptions,

    rope: RopeTable,
    rowidx_full: RowIndex,
    ids: DevBuf,
    stage: HostStage,

    x: DevBuf,
    h: DevBuf,
    qg: DevBuf,
    kproj: DevBuf,
    vproj: DevBuf,
    q: DevBuf,
    gate: DevBuf,
    krot: DevBuf,
    attn_out: DevBuf,
    attn_gated: DevBuf,
    proj_out: DevBuf,
    ffn_out: DevBuf,
    mlp_g: DevBuf,
    mlp_u: DevBuf,
    mlp_a: DevBuf,
    router_logits: DevBuf,
    pick: DevBuf,
    wts: DevBuf,
    moe_f32: DevBuf,

    attn_ws: AttnWorkspace,
    lin_decode_ws: DevBuf,
    lin_prefill_ws: DevBuf,
    moe_decode: DecodeScratch,
    moe_prefill: MoePrefillScratch,

    head_x: DevBuf,
    logits: DevBuf,
    top_ids: DevBuf,
    top_vals: DevBuf,
    top_ws: DevBuf,
    head_rows: usize,
    /// Finished prompts' last logits rows, kept on the host only for slots whose request reads full rows.
    pub prompt_rows: crate::full_row::HostRows,

    /// Replayable windows, and the context grid of the one being run.
    graphs: GraphLru<WindowKey, Graph>,
    attn_ctx: Option<usize>,
    use_graphs: bool,
    /// A page-table change the device table has not seen yet.
    table_dirty: bool,
    /// Device work queued outside the forward paths' own end-of-call drain (a table upload or a page copy). `flush` must
    /// not skip the drain while this is true: prefix copy-on-write is correct only after it.
    work_since_sync: bool,

    bytes: ModelBytes,
    capture: bool,
    captured: Vec<Vec<u16>>,

    /// The DSpark draft and the tap export it needs (M7, `spec.rs`); `None` is the text engine of M5/M6, whose bits it leaves alone.
    spec: Option<SpecRig>,
    /// Last forward's row count, last window record, and accepted rows owed to the draft's rings (`flush`).
    commits: CommitLedger,
}

/// Host-side tracking of the last forward's rows and pending window commits owed to the draft's rings.
#[derive(Default)]
struct CommitLedger {
    last_rows: usize,
    last_window: Option<RowBatch>,
    pending: BTreeMap<usize, usize>,
}

impl CommitLedger {
    fn commit(&mut self, slot: usize, tokens: usize) {
        if tokens > 0 {
            self.pending.insert(slot, tokens);
        }
    }

    fn release(&mut self, slot: usize) {
        self.pending.remove(&slot);
        self.last_rows = 0;
    }

    /// Consume pending commits against `last_window`, returning `(window, keep_per_seq)` if taps must be copied to rings.
    fn take_flush(&mut self) -> Option<(RowBatch, Vec<i32>)> {
        if self.pending.is_empty() {
            return None;
        }
        let Some(win) = self.last_window.take() else {
            self.pending.clear();
            return None;
        };
        let keep: Vec<i32> = win
            .seq_slot
            .iter()
            .enumerate()
            .map(|(i, &sl)| self.pending.get(&(sl as usize)).copied().unwrap_or(0).min(win.seq_rows(i).len()) as i32)
            .collect();
        self.pending.clear();
        Some((win, keep))
    }

    /// Clear previous window/row state at the start of any forward, after flushing pending commits.
    fn clear_before_forward(&mut self) {
        self.last_window = None;
        self.last_rows = 0;
    }

    fn record_window(&mut self, win: RowBatch) {
        self.last_rows = win.rows;
        self.last_window = Some(win);
    }

    fn set_last_rows(&mut self, rows: usize) {
        self.last_rows = rows;
    }

    fn last_rows(&self) -> usize {
        self.last_rows
    }
}

impl MiniCpm5MoeModel {
    /// Allocate the serial forward over already uploaded weights and allocated KV pools. The model takes ownership of
    /// the pools inside `state`; `state.slots`/`kv_pages` must match `opts`.
    pub fn new(cfg: MiniCpm5MoeConfig, w: MiniCpm5Weights, state: ModelState, opts: ModelOptions) -> Result<Self, ModelError> {
        cfg.check_geometry().map_err(ModelError::Config)?;
        let max_supported = cfg.max_supported_context().min(MAX_POSITIONS);
        if opts.max_context == 0 || opts.max_context > max_supported {
            return Err(ModelError::Config(format!(
                "max_context {} outside MiniCPM5-MoE's verified 1..={max_supported} context cap",
                opts.max_context
            )));
        }
        // the shared pool may be smaller than one context (`--kv-tokens`): admission is what keeps the sequences
        // inside it, and the per-slot table caps a sequence at `max_context` either way
        if cfg.layers != state.kv.len()
            || state.slots != opts.slots
            || state.kv_pages != opts.kv_pages
            || opts.slots == 0
            || opts.kv_pages == 0
            || opts.prefill_rows == 0
            || opts.prefill_rows > MAX_PREFILL_ROWS
        {
            return Err(ModelError::Config(format!(
                "model options slots {} pages {} context {} prefill rows {} for {} KV layers",
                opts.slots,
                opts.kv_pages,
                opts.max_context,
                opts.prefill_rows,
                state.kv.len()
            )));
        }
        if w.layers.len() != cfg.layers || w.vocab != cfg.vocab {
            return Err(ModelError::Config("weights do not match the MiniCPM5-MoE config".into()));
        }
        // Blackwell programmatic dependent launch: overlaps dependent EXL3 kernel launches without altering a bit.
        gb_cuda::exl3_linear::set_pdl_mask(1).map_err(|e| ModelError::Config(format!("pdl mask: {e}")))?;
        let rows = opts.prefill_rows.max(WINDOW_ROWS);
        let max_blocks = opts.max_context.div_ceil(BLOCK_TOKENS);
        let kv_tab = KvTables::new(opts.kv_pages, opts.slots, max_blocks);
        let empty: Vec<Vec<u32>> = vec![Vec::new(); opts.slots];
        let table = BlockTable::from_host(&empty, max_blocks)?;
        let stream = Stream::new_nonblocking()?;

        // The table is intentionally the checkpoint's full-position table even when a serving run chooses a shorter
        // context: position arithmetic is then independent of the operator's context setting.
        let rope = RopeTable::build(MAX_POSITIONS, HEAD_DIM, cfg.rope_theta)?;
        let rowidx_full = RowIndex { slot: DevBuf::zeroed_view(rows * 4)?, pos: DevBuf::zeroed_view(rows * 4)?, rows };
        let ids = DevBuf::zeroed_view(rows * 4)?;
        let hdim = cfg.hidden;
        let qdim = cfg.heads * cfg.head_dim;
        let qgdim = cfg.q_gate_rows();
        let kvdim = cfg.kv_heads * cfg.head_dim;
        let dense_i = cfg.dense_intermediate;
        let bf = |n: usize| n * 2;
        let x = DevBuf::zeroed_view(bf(rows * hdim))?;
        let h = DevBuf::zeroed_view(bf(rows * hdim))?;
        let qg = DevBuf::zeroed_view(bf(rows * qgdim))?;
        let kproj = DevBuf::zeroed_view(bf(rows * kvdim))?;
        let vproj = DevBuf::zeroed_view(bf(rows * kvdim))?;
        let q = DevBuf::zeroed_view(bf(rows * qdim))?;
        let gate = DevBuf::zeroed_view(bf(rows * qdim))?;
        let krot = DevBuf::zeroed_view(bf(rows * kvdim))?;
        let attn_out = DevBuf::zeroed_view(bf(rows * qdim))?;
        let attn_gated = DevBuf::zeroed_view(bf(rows * qdim))?;
        let proj_out = DevBuf::zeroed_view(bf(rows * hdim))?;
        let ffn_out = DevBuf::zeroed_view(bf(rows * hdim))?;
        let mlp_g = DevBuf::zeroed_view(bf(rows * dense_i))?;
        let mlp_u = DevBuf::zeroed_view(bf(rows * dense_i))?;
        let mlp_a = DevBuf::zeroed_view(bf(rows * dense_i))?;
        let router_logits = DevBuf::zeroed_view(rows * cfg.experts * 4)?;
        let pick = DevBuf::zeroed_view(rows * cfg.experts_per_tok * 4)?;
        let wts = DevBuf::zeroed_view(rows * cfg.experts_per_tok * 4)?;
        let moe_f32 = DevBuf::zeroed_view(rows * hdim * 4)?;

        let attn_ws = AttnWorkspace::new_with_prefill_rows(WINDOW_ROWS, ATTN_PREFILL_ROWS, opts.max_context)?;
        let mut dec_need = 0usize;
        let mut pf_need = 0usize;
        // The shape/width set comes from the actual closed-world weight list. A shape with no kernel plan sizes to zero
        // and refuses the model here rather than falling back to different arithmetic at runtime.
        for (name, k, n, bits) in w.linears() {
            dec_need = dec_need.max(linear_workspace_bytes(PREFILL_GEMV_ROWS, k, n, bits));
            // lm_head is never prefill-GEMMed: a prompt needs only its last row, and the row-invariant decode kernel
            // gives exactly that row. Skipping it here avoids a multi-GiB scratch allocation no forward ever uses.
            if name != "lm_head" {
                pf_need = pf_need.max(prefill_scratch_bytes(opts.prefill_rows, k, n));
            }
        }
        if dec_need == 0 || pf_need == 0 {
            return Err(ModelError::Config("an EXL3 shape has no decode or pinned-prefill workspace".into()));
        }
        let lin_decode_ws = DevBuf::zeroed(dec_need)?;
        let lin_prefill_ws = DevBuf::zeroed(pf_need)?;

        let first_moe = w
            .layers
            .iter()
            .find_map(|l| match &l.ffn {
                FfnWeights::Moe(m) => Some(m),
                _ => None,
            })
            .ok_or_else(|| ModelError::Config("the trunk has no MoE layer".into()))?;
        let moe_decode = DecodeScratch::new(&DIMS, WINDOW_ROWS, &first_moe.shared_expert, KC)?;
        let moe_prefill = MoePrefillScratch::new(&DIMS, opts.prefill_rows, &first_moe.shared_expert)?;

        let head_x = DevBuf::zeroed_view(hdim * 2)?;
        let logits = DevBuf::zeroed_view(WINDOW_ROWS * cfg.vocab * 2)?;
        let top_ids = DevBuf::zeroed_view(WINDOW_ROWS * 64 * 4)?;
        let top_vals = DevBuf::zeroed_view(WINDOW_ROWS * 64 * 4)?;
        let top_ws = DevBuf::zeroed(glue::topk_workspace_bytes(WINDOW_ROWS, cfg.vocab, 64))?;

        let activation_bufs = [
            &ids,
            &x,
            &h,
            &qg,
            &kproj,
            &vproj,
            &q,
            &gate,
            &krot,
            &attn_out,
            &attn_gated,
            &proj_out,
            &ffn_out,
            &mlp_g,
            &mlp_u,
            &mlp_a,
            &router_logits,
            &pick,
            &wts,
            &moe_f32,
        ];
        let bytes = ModelBytes {
            rope: rope.bytes() as u64,
            row_indices: (rowidx_full.slot.bytes() + rowidx_full.pos.bytes()) as u64,
            block_table: table.buf.bytes() as u64,
            activations: activation_bufs.iter().map(|b| b.bytes() as u64).sum(),
            attention_workspace: attn_ws.bytes() as u64,
            linear_decode_workspace: lin_decode_ws.bytes() as u64,
            linear_prefill_workspace: lin_prefill_ws.bytes() as u64,
            moe_decode_scratch: moe_decode.bytes() as u64,
            moe_prefill_scratch: moe_prefill.bytes() as u64,
            logits_and_topk: (head_x.bytes() + logits.bytes() + top_ids.bytes() + top_vals.bytes() + top_ws.bytes()) as u64,
        };

        let vocab = cfg.vocab;
        Ok(Self {
            cfg,
            w,
            kv: state.kv,
            kv_tab,
            table,
            stream,
            opts,
            rope,
            rowidx_full,
            ids,
            stage: HostStage::new(),
            x,
            h,
            qg,
            kproj,
            vproj,
            q,
            gate,
            krot,
            attn_out,
            attn_gated,
            proj_out,
            ffn_out,
            mlp_g,
            mlp_u,
            mlp_a,
            router_logits,
            pick,
            wts,
            moe_f32,
            attn_ws,
            lin_decode_ws,
            lin_prefill_ws,
            moe_decode,
            moe_prefill,
            head_x,
            logits,
            top_ids,
            top_vals,
            top_ws,
            head_rows: 0,
            prompt_rows: crate::full_row::HostRows::new(
                opts.slots,
                crate::full_row::RowLayout { dtype: crate::full_row::RowDtype::Bf16, stride: vocab, valid: vocab },
            ),
            graphs: GraphLru::new(GRAPH_CACHE_CAP),
            attn_ctx: None,
            use_graphs: true,
            table_dirty: true,
            work_since_sync: false,
            bytes,
            capture: false,
            captured: Vec::new(),
            spec: None,
            commits: CommitLedger::default(),
        })
    }

    pub fn bytes(&self) -> ModelBytes {
        self.bytes
    }

    // ------------------------------------------------------------------------------------------------------ the DSpark draft (M7)

    /// Attach a DSpark draft: from the next forward on, the residual stream after each of the draft's tap layers is exported for
    /// every row the model processes, the rows of the prompt reach the draft's context and so do the accepted rows of the windows.
    /// Slots that hold a sequence now have no draft context for it and do not draft until their next sequence.
    pub fn attach_spec(&mut self, rig: SpecRig) -> Result<(), ModelError> {
        let rows = self.opts.prefill_rows.max(WINDOW_ROWS);
        if rig.tap_rows() < rows {
            return Err(ModelError::Config(format!(
                "the draft's tap buffer holds {} rows, the model runs up to {rows}",
                rig.tap_rows()
            )));
        }
        self.flush()?;
        self.sync()?;
        self.graphs.clear();
        self.spec = Some(rig);
        Ok(())
    }

    /// Detach the draft (the model is the text engine again).
    pub fn detach_spec(&mut self) -> Result<Option<SpecRig>, ModelError> {
        self.flush()?;
        self.sync()?;
        self.graphs.clear();
        Ok(self.spec.take())
    }

    /// The sizes a draft rig is built for on this model (slots, pages, context, tap rows, the head's width and bits).
    pub fn spec_sizes(&self) -> super::spec::SpecSizes {
        super::spec::SpecSizes {
            slots: self.opts.slots,
            kv_pages: self.opts.kv_pages,
            max_context: self.opts.max_context,
            max_blocks: self.opts.max_context.div_ceil(BLOCK_TOKENS),
            tap_rows: self.opts.prefill_rows.max(WINDOW_ROWS),
            vocab: self.w.vocab,
            head_stride: self.w.vocab,
            head_bits: self.w.lm_head.bits,
            target_layers: self.cfg.layers,
        }
    }

    /// The prefix cache's seam: after a restore has begun `slot` and installed its pages, declare that the draft's pages `0..len` are
    /// valid because they ARE the snapshot's (shared by reference like the target's, page ids being the same), so the next prefill slice
    /// resumes the draft's context at `len` and the slot drafts. Without this call a restored slot never drafts (`spec.rs`). A model
    /// with no draft ignores it.
    pub fn adopt_draft_context(&mut self, slot: usize, len: usize) -> Result<(), ModelError> {
        match self.spec.as_mut() {
            Some(sp) => sp.adopt_context(slot, len, &self.kv_tab),
            None => Ok(()),
        }
    }

    /// The identity of the attached draft (pack fingerprint, tap layers, page layout: `SpecRig::identity`), `None` without one. The prefix
    /// cache keys its namespace and its draft contexts by it.
    pub fn draft_identity(&self) -> Option<&str> {
        self.spec.as_ref().map(|s| s.identity())
    }

    /// Whether the draft's context of `slot` is exactly the target's committed `len` rows (a snapshot taken now holds a valid one).
    pub fn draft_context_is(&self, slot: usize, len: usize) -> bool {
        self.spec.as_ref().is_some_and(|s| slot < s.book.len() && s.book.committed(slot) == Some(len))
    }

    /// The prefix cache's copy-on-write of a partial page: the draft's page of the same id goes with the target's.
    /// A model with no draft ignores it.
    pub fn copy_draft_page(&mut self, src: usize, dst: usize) -> Result<(), ModelError> {
        // The caller's target-page copies use this same stream directly (`prefix.rs`); mark it before either copy so a
        // flush after them cannot skip the drain their cross-stream readers need.
        self.work_since_sync = true;
        match self.spec.as_mut() {
            Some(sp) => sp.draft.copy_page(src, dst, &self.stream),
            None => Ok(()),
        }
    }

    pub fn spec(&self) -> Option<&SpecRig> {
        self.spec.as_ref()
    }

    pub fn spec_mut(&mut self) -> Option<&mut SpecRig> {
        self.spec.as_mut()
    }

    /// Whether a draft is attached.
    pub fn has_draft(&self) -> bool {
        self.spec.is_some()
    }

    /// Drafts for the streams of a round: every pending commit is applied first, so that the draft's rings hold every committed
    /// row; a stream that cannot draft now gets `None`. Only a fatal device error is an `Err`.
    /// Debug/test hook: [`SpecRig::propose_debug`] with the target's own embedding table and vocabulary head — one draft round
    /// whose every stage a test compares with its host reference. `None` when no draft is attached.
    pub fn draft_propose_debug(
        &mut self,
        reqs: &[super::dspark::ProposeReq<'_>],
        k_top: usize,
        dump: &mut super::dspark::StageDump,
    ) -> Result<Option<Vec<super::dspark::Proposal>>, ModelError> {
        if self.spec.is_none() {
            return Ok(None);
        }
        self.flush()?;
        let Some(sp) = self.spec.as_mut() else { return Ok(None) };
        let head = super::dspark::Head::Exl3 { w: &self.w.lm_head, valid: self.w.vocab };
        sp.propose_debug(&self.w.embed, &head, reqs, k_top, dump).map(Some)
    }

    pub fn propose_round(&mut self, asks: &[SpecAsk<'_>]) -> Result<Vec<Option<SpecProposal>>, ModelError> {
        if self.spec.is_none() {
            return Ok(vec![None; asks.len()]);
        }
        self.flush()?;
        let head = super::dspark::Head::Exl3 { w: &self.w.lm_head, valid: self.w.vocab };
        match self.spec.as_mut() {
            Some(sp) => sp.propose(&self.w.embed, &head, &self.kv_tab, asks),
            None => Ok(vec![None; asks.len()]),
        }
    }

    /// Debug: capture the bf16 residual stream after every layer (one row-major `[rows, hidden]` vec per layer).
    pub fn set_capture(&mut self, on: bool) {
        if on {
            self.captured.clear();
        }
        self.capture = on;
    }

    pub fn take_captured(&mut self) -> Vec<Vec<u16>> {
        std::mem::take(&mut self.captured)
    }

    /// Drain the model stream and release every staged host copy whose upload it has consumed.
    fn sync(&mut self) -> Result<(), ModelError> {
        self.stage.sync(&self.stream)?;
        self.work_since_sync = false;
        Ok(())
    }

    /// Drain both streams the model can have work on. Prefix copy-on-write and owner-thread teardown need this explicit
    /// synchronisation: `flush` deliberately skips itself when no ring copy was queued, and the draft's stream is independent.
    pub fn quiesce(&mut self) -> Result<(), ModelError> {
        self.sync()?;
        if let Some(sp) = self.spec.as_mut() {
            sp.quiesce()?;
        }
        Ok(())
    }

    /// Whether windows replay captured graphs.
    pub fn graphs_on(&self) -> bool {
        self.use_graphs
    }

    /// Switch graph replay for the windows that follow (a bit-exactness test runs both ways).
    pub fn set_graphs(&mut self, on: bool) {
        self.use_graphs = on;
    }

    /// Captured window graphs held.
    pub fn graph_count(&self) -> usize {
        self.graphs.len()
    }

    /// What the window graph cache has done (the engine's `GraphCounters`; the draft's are joined in the backend).
    pub fn graph_counters(&self) -> gb_engine::GraphCounters {
        self.graphs.graph_counters()
    }

    /// Forget every captured window graph (the stream is drained first).
    pub fn clear_graphs(&mut self) -> Result<(), ModelError> {
        self.sync()?;
        self.graphs.clear();
        Ok(())
    }

    /// Upload the host page table after allocation/adoption outside a forward, in the model stream's order.
    pub fn upload_table(&mut self) -> Result<(), ModelError> {
        let tables: Vec<Vec<u32>> = (0..self.opts.slots).map(|s| self.kv_tab.blocks_of(s).to_vec()).collect();
        self.table.upload_on(&tables, &mut self.stage, &self.stream)?;
        self.table_dirty = false;
        self.work_since_sync = true;
        Ok(())
    }

    /// Upload the table when a host-side page mutation since the last upload needs it.
    fn upload_table_if_dirty(&mut self) -> Result<(), ModelError> {
        if self.table_dirty {
            self.upload_table()?;
        }
        Ok(())
    }

    /// Mark `tokens` rows beginning at `pos` as accepted. Pure attention has no recurrent replay, so this only validates
    /// the boundary; rejected speculative KV rows are causally invisible and need no rollback. With a draft attached the
    /// accepted rows are owed to its rings: the copy runs at the next [`MiniCpm5MoeModel::flush`], before any forward
    /// overwrites the tap buffer.
    pub fn commit(&mut self, slot: usize, pos: usize, tokens: usize) -> Result<(), ModelError> {
        if slot >= self.opts.slots || pos + tokens > self.opts.max_context {
            return Err(ModelError::Request(format!("commit of slot {slot} at {pos}+{tokens} outside the context")));
        }
        self.commits.commit(slot, tokens);
        Ok(())
    }

    /// Reserve `tokens` positions of `slot` starting at `pos`, allocating any KV pages they cross.
    pub fn reserve(&mut self, slot: usize, pos: usize, tokens: usize) -> Result<(), ModelError> {
        if slot >= self.opts.slots || tokens == 0 || pos.checked_add(tokens).is_none_or(|end| end > self.opts.max_context) {
            return Err(ModelError::Request(format!("reserve of slot {slot} at {pos}+{tokens} outside the context")));
        }
        self.ensure_pages(slot, pos + tokens - 1)
    }

    pub fn release(&mut self, slot: usize) {
        if slot < self.opts.slots {
            self.commits.release(slot);
            self.prompt_rows.forget(slot);
            if let Some(sp) = self.spec.as_mut() {
                sp.begin_slot(slot);
            }
            self.kv_tab.release(slot);
            self.table_dirty = true;
        }
    }

    /// Apply pending commits (the accepted rows' taps go to the draft's rings, on the target's stream so they are
    /// ordered before anything that overwrites the tap buffer), then drain the stream. Without a draft this is only
    /// the synchronisation the callers already relied on.
    pub fn flush(&mut self) -> Result<(), ModelError> {
        let mut queued = false;
        if let Some((win, keep)) = self.commits.take_flush() {
            if let Some(sp) = self.spec.as_mut() {
                sp.commit_window(&win, &keep, &self.kv_tab, &self.stream)?;
                queued = true;
            }
        }
        // Every forward already drains the stream before returning its rows. Without ring copies owed to the draft a
        // second synchronisation here is pure host serialization, so only drain when this flush queued device work.
        if queued || self.work_since_sync {
            self.sync()?;
        }
        Ok(())
    }

    /// One prefill chunk of one sequence. `first_position + tokens.len()` is the end of this chunk and
    /// `total_prompt_len` decides the arithmetic path of the entire prompt. `head` runs only on the chunk's last row,
    /// so callers normally pass `HeadMode::None` for every non-final chunk.
    pub fn prefill_chunk(
        &mut self,
        slot: usize,
        first_position: usize,
        tokens: &[u32],
        total_prompt_len: usize,
        head: HeadMode,
    ) -> Result<Option<Candidates>, ModelError> {
        let rows = tokens.len();
        if rows == 0 || rows > self.opts.prefill_rows || total_prompt_len == 0 || first_position + rows > total_prompt_len {
            return Err(ModelError::Request(format!(
                "prefill chunk of {rows} rows at {first_position} in a prompt of {total_prompt_len}"
            )));
        }
        if total_prompt_len > self.opts.max_context {
            return Err(ModelError::Request(format!(
                "prompt of {total_prompt_len} rows exceeds the {}-token context",
                self.opts.max_context
            )));
        }
        if tokens.iter().any(|&t| t as usize >= self.cfg.vocab) {
            return Err(ModelError::Request("token id outside the vocabulary".into()));
        }
        // Flush any pending window commits before this prefill overwrites the shared tap buffer, and clear the previous
        // window record so a failed chunk or later commit cannot read stale taps.
        self.flush()?;
        self.commits.clear_before_forward();
        self.reserve(slot, first_position, rows)?;
        self.upload_table_if_dirty()?;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let slots = vec![slot as i32; rows];
        let pos: Vec<i32> = (0..rows).map(|i| (first_position + i) as i32).collect();
        let path = PrefillPath::for_prompt(total_prompt_len);
        let head_rows = match head {
            HeadMode::None => 0,
            HeadMode::Candidates(_) | HeadMode::FullLastRow => 1,
        };
        self.prepare_rows(rows, &ids, &slots, &pos)?;
        self.run_rows(rows, &slots, &pos, path, head_rows, false)?;
        let out = match head {
            HeadMode::None => {
                self.sync()?;
                Ok(None)
            }
            HeadMode::FullLastRow => {
                self.sync()?;
                Ok(None)
            }
            HeadMode::Candidates(count) => self.topk_after_head(1, count).map(Some),
        }?;
        if matches!(head, HeadMode::Candidates(_) | HeadMode::FullLastRow) {
            // row 0 of `logits` is this prompt's last row; keep it before a later prompt of the burst overwrites it
            self.prompt_rows.keep(slot, 0, &self.logits, 0, &self.stream)?;
        }
        // the prompt rows reach the draft's context at the end of every chunk (the export copies of this chunk are
        // complete: every path above has drained the target stream, and the draft's own stream reads after it)
        if let Some(sp) = self.spec.as_mut() {
            sp.after_prefill(slot, first_position, rows, &self.kv_tab)?;
        }
        Ok(out)
    }

    /// One decode/verification window. Every sequence is a plain chain in M5a; tree path masking is part of the later
    /// DSpark milestone and is refused here rather than silently treated as chain order.
    pub fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        if b.rows == 0 || b.rows > WINDOW_ROWS || b.parents.is_some() {
            return Err(ModelError::Request(format!(
                "window of {} rows{}",
                b.rows,
                if b.parents.is_some() { " with tree parents" } else { "" }
            )));
        }
        if b.ids.len() != b.rows || b.positions.len() != b.rows || b.row_slot.len() != b.rows {
            return Err(ModelError::Request("window row arrays do not have the row count".into()));
        }
        if count == 0 || count > MAX_CANDIDATES || count > self.cfg.vocab {
            return Err(ModelError::Request(format!("top-{count} outside the head's 1..={MAX_CANDIDATES} candidates")));
        }
        for i in 0..b.rows {
            let slot = b.row_slot[i];
            let pos = b.positions[i];
            if slot < 0 || slot as usize >= self.opts.slots || pos < 0 || pos as usize >= self.opts.max_context {
                return Err(ModelError::Request(format!("window row {i}: slot {slot}, position {pos}")));
            }
            if b.ids[i] < 0 || b.ids[i] as usize >= self.cfg.vocab {
                return Err(ModelError::Request(format!("window row {i}: token id {}", b.ids[i])));
            }
        }
        self.flush()?;
        self.commits.clear_before_forward();
        for (slot, max_pos) in b.slot_max_positions() {
            self.ensure_pages(slot, max_pos)?;
        }
        self.upload_table_if_dirty()?;
        self.prepare_rows(b.rows, &b.ids, &b.row_slot, &b.positions)?;
        let live = b.positions.iter().map(|&p| p as usize + 1).max().unwrap_or(1);
        let key = WindowKey { rows: b.rows, count, attn_grid: AttnGrid::cover(live, self.opts.max_context) };
        self.run_graph(key, live, |m| {
            m.run_rows(b.rows, &b.row_slot, &b.positions, PrefillPath::Gemv, b.rows, true)?;
            m.topk_launch(b.rows, count)
        })?;
        self.commits.record_window(b.clone());
        self.candidates_after_topk(b.rows, count)
    }

    /// Download one row of the most recent bf16 head output (`rows` is 1 for a prefill head). `out` is exactly the
    /// vocabulary, every column valid.
    pub fn logits_row(&self, row: usize, out: &mut [u16]) -> Result<(), ModelError> {
        if row >= self.head_rows || out.len() != self.cfg.vocab {
            return Err(ModelError::Request(format!("logits row {row} of {} rows into {} columns", self.head_rows, out.len())));
        }
        self.logits.download_range(row * self.cfg.vocab * 2, out)?;
        Ok(())
    }

    /// The positions a window row may use are chain-contiguous by engine construction, but page allocation only needs the
    /// highest position of each slot.
    fn ensure_pages(&mut self, slot: usize, max_pos: usize) -> Result<(), ModelError> {
        let need = (max_pos + 1).div_ceil(BLOCK_TOKENS);
        if self.kv_tab.blocks_of(slot).len() < need {
            self.kv_tab.ensure(slot, max_pos + 1).map_err(|e| ModelError::Request(format!("{e:?}")))?;
            self.table_dirty = true;
        }
        Ok(())
    }

    /// Stage a forward's host inputs on the model stream. This is outside every graph capture: the graph's launches read
    /// these fixed device buffers, while each replay's ordered uploads refill them first.
    fn prepare_rows(&mut self, rows: usize, ids: &[i32], slots: &[i32], pos: &[i32]) -> Result<(), ModelError> {
        if ids.len() != rows || slots.len() != rows || pos.len() != rows || rows > self.rowidx_full.slot.bytes() / 4 {
            return Err(ModelError::Request(format!("forward input arrays do not have the row count {rows}")));
        }
        let (stage, st) = (&mut self.stage, &self.stream);
        put(stage, &mut self.ids, ids, st)?;
        put_row_index(stage, &mut self.rowidx_full, slots, pos, st)?;
        self.rowidx_full.rows = rows;
        Ok(())
    }

    /// The device work of a forward whose inputs [`MiniCpm5MoeModel::prepare_rows`] has already staged: no host copy and
    /// no synchronisation, so a decode/verify window can be captured as one CUDA graph.
    fn run_rows(
        &mut self,
        rows: usize,
        slots: &[i32],
        pos: &[i32],
        path: PrefillPath,
        head_rows: usize,
        window: bool,
    ) -> Result<(), ModelError> {
        let st = &self.stream;
        unsafe {
            glue::embed(
                self.w.embed.ptr() as *const _,
                self.ids.ptr() as *const _,
                self.x.ptr(),
                rows,
                self.cfg.hidden,
                self.cfg.vocab,
                st,
            )?;
        }
        self.run_layers(rows, slots, pos, path, window)?;
        self.run_head(rows, head_rows)?;
        self.commits.set_last_rows(rows);
        Ok(())
    }

    fn run_layers(
        &mut self,
        rows: usize,
        slots: &[i32],
        positions: &[i32],
        path: PrefillPath,
        window: bool,
    ) -> Result<(), ModelError> {
        let hidden = self.cfg.hidden;
        let qdim = self.cfg.heads * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps as f32;
        for li in 0..self.cfg.layers {
            let layer = &self.w.layers[li];
            let st = &self.stream;
            unsafe {
                minicpm5_glue::rmsnorm_t5(
                    self.x.ptr() as *const _,
                    layer.input_norm.ptr() as *const _,
                    rows,
                    hidden,
                    eps,
                    self.h.ptr(),
                    st,
                )?;
            }

            // q|gate, K and V projections in the arithmetic path chosen once for the whole prompt/window.
            linear(&layer.attn.q_proj, &self.h, &mut self.qg, rows, path, &mut self.lin_decode_ws, &mut self.lin_prefill_ws, st)?;
            linear(
                &layer.attn.k_proj,
                &self.h,
                &mut self.kproj,
                rows,
                path,
                &mut self.lin_decode_ws,
                &mut self.lin_prefill_ws,
                st,
            )?;
            linear(
                &layer.attn.v_proj,
                &self.h,
                &mut self.vproj,
                rows,
                path,
                &mut self.lin_decode_ws,
                &mut self.lin_prefill_ws,
                st,
            )?;

            unsafe {
                minicpm5_glue::qgate_split_rope(
                    self.qg.ptr() as *const _,
                    self.kproj.ptr() as *const _,
                    &self.rope,
                    self.rowidx_full.pos.ptr() as *const _,
                    rows,
                    HEADS,
                    KV_HEADS,
                    self.q.ptr(),
                    self.gate.ptr(),
                    self.krot.ptr(),
                    st,
                )?;
                minicpm5_attn::kv_write(&self.krot, &self.vproj, &self.kv[li], &self.table, &self.rowidx_full, st)?;
            }

            // Attention rows are independent and their tile/split boundaries are absolute, so these fixed-width pieces
            // are the same bits as any other width.  Prefill pieces are wider than the 64-row decode window to give the
            // tensor-core kernel enough parallelism; decode windows remain WINDOW_ROWS.
            let mut r0 = 0usize;
            while r0 < rows {
                let part = (rows - r0).min(if window { WINDOW_ROWS } else { ATTN_PREFILL_ROWS });
                // The full forward's row index is already on the device; an attention piece is a byte view of its rows,
                // not another host upload inside the layer loop.
                let idx_piece = RowIndex {
                    slot: self.rowidx_full.slot.subview(r0 * 4, part * 4),
                    pos: self.rowidx_full.pos.subview(r0 * 4, part * 4),
                    rows: part,
                };
                let q_piece = self.q.subview(r0 * qdim * 2, part * qdim * 2);
                let mut out_piece = self.attn_out.subview(r0 * qdim * 2, part * qdim * 2);
                unsafe {
                    if window {
                        let exact = positions[r0..r0 + part].iter().copied().max().unwrap_or(0) as usize + 1;
                        let hint = self.attn_ctx.unwrap_or(exact);
                        minicpm5_attn::decode(
                            &q_piece,
                            &self.kv[li],
                            &self.table,
                            &idx_piece,
                            &mut out_piece,
                            &mut self.attn_ws,
                            hint,
                            st,
                        )?;
                    } else {
                        let ps = &positions[r0..r0 + part];
                        let hint = ps.iter().copied().max().unwrap_or(0) as usize + 1;
                        if ps.iter().copied().min().unwrap_or(0) >= gb_cuda::minicpm5_attn_prefill::FAST_FROM_POS as i32 {
                            let row_blocks = gb_cuda::minicpm5_attn_prefill::deep_row_blocks(&slots[r0..r0 + part]);
                            minicpm5_attn::prefill_deep_with_context_and_row_blocks(
                                &q_piece,
                                &self.kv[li],
                                &self.table,
                                &idx_piece,
                                &mut out_piece,
                                &mut self.attn_ws,
                                hint,
                                row_blocks,
                                st,
                            )?;
                        } else {
                            minicpm5_attn::prefill_with_context(
                                &q_piece,
                                &self.kv[li],
                                &self.table,
                                &idx_piece,
                                &mut out_piece,
                                &mut self.attn_ws,
                                hint,
                                st,
                            )?;
                        }
                    }
                }
                r0 += part;
            }

            unsafe {
                glue::gate_mul(
                    self.attn_out.ptr() as *const _,
                    self.gate.ptr() as *const _,
                    self.attn_gated.ptr(),
                    rows * qdim,
                    st,
                )?;
            }
            linear(
                &layer.attn.o_proj,
                &self.attn_gated,
                &mut self.proj_out,
                rows,
                path,
                &mut self.lin_decode_ws,
                &mut self.lin_prefill_ws,
                st,
            )?;
            unsafe {
                glue::add(self.x.ptr() as *const _, self.proj_out.ptr() as *const _, self.x.ptr(), rows * hidden, st)?;
                minicpm5_glue::rmsnorm_t5(
                    self.x.ptr() as *const _,
                    layer.post_norm.ptr() as *const _,
                    rows,
                    hidden,
                    eps,
                    self.h.ptr(),
                    st,
                )?;
            }

            match &layer.ffn {
                FfnWeights::Dense(d) => {
                    linear(&d.gate, &self.h, &mut self.mlp_g, rows, path, &mut self.lin_decode_ws, &mut self.lin_prefill_ws, st)?;
                    linear(&d.up, &self.h, &mut self.mlp_u, rows, path, &mut self.lin_decode_ws, &mut self.lin_prefill_ws, st)?;
                    unsafe {
                        glue::swiglu(
                            self.mlp_g.ptr() as *const _,
                            self.mlp_u.ptr() as *const _,
                            self.mlp_a.ptr(),
                            rows * self.cfg.dense_intermediate,
                            st,
                        )?;
                    }
                    linear(
                        &d.down,
                        &self.mlp_a,
                        &mut self.ffn_out,
                        rows,
                        path,
                        &mut self.lin_decode_ws,
                        &mut self.lin_prefill_ws,
                        st,
                    )?;
                }
                FfnWeights::Moe(m) => match path {
                    PrefillPath::Gemv => {
                        // The fused expert decode launches at most 64 rows. Its output is row-invariant, so a 65..128-row
                        // GEMV prompt is two independent pieces rather than a different arithmetic path.
                        let mut r0 = 0usize;
                        while r0 < rows {
                            let part = (rows - r0).min(WINDOW_ROWS);
                            let x_piece = self.h.subview(r0 * hidden * 2, part * hidden * 2);
                            let logits_piece = self.router_logits.subview(r0 * self.cfg.experts * 4, part * self.cfg.experts * 4);
                            let pick_piece =
                                self.pick.subview(r0 * self.cfg.experts_per_tok * 4, part * self.cfg.experts_per_tok * 4);
                            let wts_piece =
                                self.wts.subview(r0 * self.cfg.experts_per_tok * 4, part * self.cfg.experts_per_tok * 4);
                            let mut out_piece = self.ffn_out.subview(r0 * hidden * 2, part * hidden * 2);
                            unsafe {
                                minicpm5_router::route(
                                    x_piece.ptr() as *const _,
                                    m.router.ptr() as *const _,
                                    m.router_bias.ptr() as *const _,
                                    part,
                                    self.cfg.route_scale as f32,
                                    logits_piece.ptr(),
                                    pick_piece.ptr(),
                                    wts_piece.ptr(),
                                    st,
                                )?;
                            }
                            minicpm5_moe::decode(
                                &m.experts,
                                Some(&m.shared_expert),
                                &x_piece,
                                part,
                                &pick_piece,
                                &wts_piece,
                                &mut out_piece,
                                OutDtype::BF16,
                                &mut self.moe_decode,
                                st,
                            )?;
                            r0 += part;
                        }
                    }
                    PrefillPath::Gemm => {
                        unsafe {
                            minicpm5_router::route(
                                self.h.ptr() as *const _,
                                m.router.ptr() as *const _,
                                m.router_bias.ptr() as *const _,
                                rows,
                                self.cfg.route_scale as f32,
                                self.router_logits.ptr(),
                                self.pick.ptr(),
                                self.wts.ptr(),
                                st,
                            )?;
                        }
                        minicpm5_moe::prefill(
                            &m.experts,
                            Some(&m.shared_expert),
                            &self.h,
                            Dtype::BF16,
                            rows,
                            &self.pick,
                            &self.wts,
                            &mut self.moe_f32,
                            &mut self.moe_prefill,
                            st,
                        )?;
                        cast_f32_to_bf16(&self.moe_f32, &mut self.ffn_out, rows * hidden, st)?;
                    }
                },
            }
            unsafe {
                glue::add(self.x.ptr() as *const _, self.ffn_out.ptr() as *const _, self.x.ptr(), rows * hidden, st)?;
            }
            // the draft's tap (M7): after a tap layer the residual stream is copied into the layer's tap column for
            // every row. The copy reads `x` and writes a buffer of its own; no bit of the target's output depends on it.
            if let Some(sp) = self.spec.as_ref() {
                sp.export(li, &self.x, rows, st)?;
            }
            if self.capture {
                self.stream.sync()?;
                let mut v = vec![0u16; rows * hidden];
                self.x.download_range(0, &mut v)?;
                self.captured.push(v);
            }
        }
        Ok(())
    }

    fn run_head(&mut self, rows: usize, head_rows: usize) -> Result<(), ModelError> {
        self.head_rows = 0;
        if head_rows == 0 {
            return Ok(());
        }
        let hidden = self.cfg.hidden;
        let eps = self.cfg.rms_norm_eps as f32;
        let st = &self.stream;
        unsafe {
            minicpm5_glue::rmsnorm_t5(
                self.x.ptr() as *const _,
                self.w.final_norm.ptr() as *const _,
                rows,
                hidden,
                eps,
                self.h.ptr(),
                st,
            )?;
        }
        let (head_input_rows, use_full_h) = if rows == head_rows {
            (rows, true)
        } else {
            let src = (rows - 1) * hidden * 2;
            self.head_x.copy_from_at(0, &self.h, src, hidden * 2, st)?;
            (1, false)
        };
        if head_input_rows != head_rows {
            return Err(ModelError::Request(format!("head asks for {head_rows} rows of a {rows}-row forward")));
        }
        // The head is always decode arithmetic: it runs on one prefill row or on a <=64-row window, and row-invariance
        // makes this exactly the row of any wider hypothetical call.
        self.w.lm_head.forward(
            if use_full_h { &self.h } else { &self.head_x },
            &mut self.logits,
            head_rows,
            Dtype::BF16,
            Dtype::BF16,
            &mut self.lin_decode_ws,
            st,
        )?;
        self.head_rows = head_rows;
        Ok(())
    }

    /// How the head's rows sit in `logits` (the head is exact-vocabulary: stride and valid width are the same).
    fn head_layout(&self) -> crate::full_row::RowLayout {
        crate::full_row::RowLayout { dtype: crate::full_row::RowDtype::Bf16, stride: self.cfg.vocab, valid: self.cfg.vocab }
    }

    /// Row `row` of the last window's head output, widened exactly to f32. Valid until the next call that runs the head.
    pub fn window_row(&mut self, row: usize) -> Result<Vec<f32>, ModelError> {
        if row >= WINDOW_ROWS {
            return Err(ModelError::Request(format!("logits row {row} of a window of at most {WINDOW_ROWS} rows")));
        }
        self.sync()?;
        Ok(crate::full_row::read_row(&self.logits, row, self.head_layout())?)
    }

    /// The final T5 norm of every row of the last forward, from `x` into `h`. Prefill heads normally normalize only the
    /// rows they use; the readout needs every row and recomputes the same deterministic kernel over the whole chunk.
    fn final_norm_last_rows(&mut self) -> Result<(), ModelError> {
        let rows = self.commits.last_rows();
        if rows == 0 {
            return Err(ModelError::Request("no prefill chunk or window has left rows to read out".into()));
        }
        let hidden = self.cfg.hidden;
        let eps = self.cfg.rms_norm_eps as f32;
        unsafe {
            minicpm5_glue::rmsnorm_t5(
                self.x.ptr() as *const _,
                self.w.final_norm.ptr() as *const _,
                rows,
                hidden,
                eps,
                self.h.ptr(),
                &self.stream,
            )?;
        }
        Ok(())
    }

    /// The raw LM-head logits `[n, vocab]` of rows `first..first + n` of the last prefill chunk or window, recomputed in
    /// pieces of at most [`WINDOW_ROWS`] rows from its residual rows. The head is row-invariant decode arithmetic, so these
    /// are the same bits as the rows the forward itself wrote.
    pub fn last_rows_logits(&mut self, first: usize, n: usize, out: &mut [u16]) -> Result<(), ModelError> {
        let (h, vocab) = (self.cfg.hidden, self.cfg.vocab);
        let last_rows = self.commits.last_rows();
        if n == 0 || n > WINDOW_ROWS || first + n > last_rows {
            return Err(ModelError::Request(format!(
                "rows {first}..{} of the last chunk: it left {last_rows} rows, and a call reads 1..={WINDOW_ROWS}",
                first + n,
            )));
        }
        if out.len() < n * vocab {
            return Err(ModelError::Request(format!("{} logits for {n} rows of {vocab}", out.len())));
        }
        self.final_norm_last_rows()?;
        let x = self.h.subview(first * h * 2, n * h * 2);
        self.w.lm_head.forward(&x, &mut self.logits, n, Dtype::BF16, Dtype::BF16, &mut self.lin_decode_ws, &self.stream)?;
        self.sync()?;
        for r in 0..n {
            self.logits.download_range(r * vocab * 2, &mut out[r * vocab..(r + 1) * vocab])?;
        }
        Ok(())
    }

    /// The log-probability records of the first `chosen.len()` rows of the last prefill chunk, appended to `out`: each row
    /// is reduced on the device to its log-sum-exp, the logit of its next token and its top `out.k` logits. The head runs
    /// in pieces of at most [`WINDOW_ROWS`] rows over the final-normed trunk rows, exactly as [`Self::last_rows_logits`].
    pub fn chunk_row_records(&mut self, chosen: &[i32], out: &mut gb_engine::score::RowRecords) -> Result<(), ModelError> {
        let (h, vocab, k, cap) = (self.cfg.hidden, self.cfg.vocab, out.k, WINDOW_ROWS);
        let ws_need = logprob::workspace_bytes(cap, vocab, k);
        let last_rows = self.commits.last_rows();
        if chosen.len() > last_rows || k == 0 || k > logprob::MAX_TOP || k > vocab || ws_need > self.top_ws.bytes() {
            return Err(ModelError::Request(format!(
                "a readout of {} rows with the top {k} of {vocab}: the last chunk left {last_rows} rows",
                chosen.len(),
            )));
        }
        // the candidate buffers hold MAX_CANDIDATES entries a window row: chosen ids in front of the top ids, normalisers
        // behind the top values
        const { assert!(logprob::MAX_TOP + 2 <= MAX_CANDIDATES) };
        let (ids_at, norm_at) = (cap * 4, cap * logprob::MAX_TOP * 4);
        self.final_norm_last_rows()?;
        let mut at = 0;
        while at < chosen.len() {
            let n = (chosen.len() - at).min(cap);
            put(&mut self.stage, &mut self.top_ids, &chosen[at..at + n], &self.stream)?;
            let x = self.h.subview(at * h * 2, n * h * 2);
            self.w.lm_head.forward(&x, &mut self.logits, n, Dtype::BF16, Dtype::BF16, &mut self.lin_decode_ws, &self.stream)?;
            // SAFETY: bf16 logits `[n, vocab]`; i32 chosen `[n]` at the front of the ids buffer and the top ids behind it;
            // the top values at the front of the values buffer and the `[n, 2]` normalisers behind them; the top-k workspace.
            unsafe {
                logprob::rows(
                    self.logits.ptr().cast_const(),
                    n,
                    vocab,
                    vocab,
                    k,
                    self.top_ids.ptr().cast_const(),
                    self.top_vals.ptr_at(norm_at),
                    self.top_ids.ptr_at(ids_at),
                    self.top_vals.ptr(),
                    self.top_ws.ptr(),
                    self.top_ws.bytes(),
                    &self.stream,
                )
            }?;
            self.sync()?;
            let (mut norm, mut ids, mut vals) = (vec![0f32; n * 2], vec![0i32; n * k], vec![0f32; n * k]);
            self.top_vals.download_range(norm_at, &mut norm)?;
            self.top_ids.download_range(ids_at, &mut ids)?;
            self.top_vals.download_range(0, &mut vals)?;
            out.lse.extend(norm.chunks_exact(2).map(|p| p[0]));
            out.chosen.extend(norm.chunks_exact(2).map(|p| p[1]));
            out.top_ids.extend(ids.iter().map(|&t| t as u32));
            out.top_logits.extend(vals);
            at += n;
        }
        Ok(())
    }

    /// The full-vocabulary logits of the last row of the last prefill chunk, widened from bf16.
    pub fn chunk_last_row_logits(&mut self) -> Result<Vec<f32>, ModelError> {
        let mut row = vec![0u16; self.cfg.vocab];
        self.last_rows_logits(self.commits.last_rows().saturating_sub(1), 1, &mut row)?;
        Ok(row.into_iter().map(gb_cuda::num::bf16_to_f32).collect())
    }

    /// Launch the window's top-`count` readout of the head rows. No synchronisation: this is part of the captured graph body.
    fn topk_launch(&mut self, rows: usize, count: usize) -> Result<(), ModelError> {
        unsafe {
            glue::topk(
                self.logits.ptr() as *const _,
                rows,
                self.cfg.vocab,
                count,
                self.top_ids.ptr(),
                self.top_vals.ptr(),
                self.top_ws.ptr(),
                self.top_ws.bytes(),
                &self.stream,
            )?;
        }
        Ok(())
    }

    /// Drain the stream after [`Self::topk_launch`] and read its candidates back.
    fn candidates_after_topk(&mut self, rows: usize, count: usize) -> Result<Candidates, ModelError> {
        self.sync()?;
        let mut ids = vec![0i32; rows * count];
        let mut vals = vec![0f32; rows * count];
        self.top_ids.download_range(0, &mut ids)?;
        self.top_vals.download_range(0, &mut vals)?;
        Ok(Candidates { rows, count, ids, vals })
    }

    fn topk_after_head(&mut self, rows: usize, count: usize) -> Result<Candidates, ModelError> {
        self.topk_launch(rows, count)?;
        self.candidates_after_topk(rows, count)
    }

    /// Run `body` for a window of live context `live` under the graph recorded for `key`: captured on first use, then
    /// replayed. The key's attention grid must cover the window, and the grid is what attention launches with while `body`
    /// runs, graphs on or off.
    fn run_graph(
        &mut self,
        key: WindowKey,
        live: usize,
        body: impl Fn(&mut Self) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        if !key.attn_grid.covers(live) {
            return Err(ModelError::Request(format!(
                "graph {key:?} covers {} tokens of context, the window needs {live}",
                key.attn_grid.ctx()
            )));
        }
        self.attn_ctx = Some(key.attn_grid.ctx());
        let r = if self.use_graphs && !self.capture && !graphs_off() {
            let mut map = self.graphs.take();
            let r = self.capture_and_launch(&mut map, key, body);
            self.graphs = map;
            r
        } else {
            body(self)
        };
        self.attn_ctx = None;
        r
    }

    // not `entry()`: a capture the runtime refuses must leave the cache untouched and run the work eagerly instead
    #[allow(clippy::map_entry)]
    fn capture_and_launch(
        &mut self,
        map: &mut GraphLru<WindowKey, Graph>,
        key: WindowKey,
        body: impl Fn(&mut Self) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        if map.get(&key).is_none() {
            let cap = match Graph::begin(&self.stream) {
                Ok(c) => c,
                Err(e) if begin_refusal_is_fatal(&e) => return Err(ModelError::Cuda(e)),
                Err(e) => {
                    eprintln!("rexl3 level=warn graph capture refused ({e}): running MiniCPM5-MoE windows eagerly");
                    self.use_graphs = false;
                    return body(self);
                }
            };
            let ran = body(self);
            match cap.finish(ran) {
                Ok(g) => {
                    // the victims' launches are done before they are destroyed: `make_room` waits for the stream first
                    map.make_room(|| self.stream.sync()).map_err(ModelError::Cuda)?;
                    map.insert(key, g);
                }
                Err(CaptureError::Closure(e)) => {
                    if !matches!(&e, ModelError::Cuda(c) if is_capture_code(c.0)) {
                        return Err(e);
                    }
                    eprintln!("rexl3 level=warn graph capture invalidated ({e}): running this MiniCPM5-MoE window eagerly");
                    return body(self);
                }
                Err(e) => {
                    if let Some(f) = e.fatal() {
                        return Err(ModelError::Cuda(gb_cuda::CudaError(f.0)));
                    }
                    eprintln!("rexl3 level=warn {e}: running MiniCPM5-MoE windows eagerly");
                    self.use_graphs = false;
                    return body(self);
                }
            }
        }
        map.peek(&key).expect("a graph resident after its capture").launch(&self.stream)?;
        Ok(())
    }
}

/// Whether a refused `Graph::begin` must stop the process: only a sticky device fault does. The capture's own refusals
/// (the 900-series) and the other non-sticky codes run the window eagerly, as the finish path does.
pub fn begin_refusal_is_fatal(e: &gb_cuda::CudaError) -> bool {
    is_sticky(e.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gb_engine::RowRequest;

    /// Host mirror of the shared tap buffer, per-slot draft rings, and per-slot draft KV, driven through the model's
    /// real [`CommitLedger`] in the exact sequence `prefill_chunk` / `window_candidates` / `commit` / `flush` execute.
    struct DraftTapHarness {
        commits: CommitLedger,
        shared_taps: Vec<u32>,
        rings: [Vec<u32>; 2],
        draft_kv: [Vec<u32>; 2],
    }

    impl DraftTapHarness {
        fn new() -> Self {
            Self {
                commits: CommitLedger::default(),
                shared_taps: Vec::new(),
                rings: [Vec::new(), Vec::new()],
                draft_kv: [Vec::new(), Vec::new()],
            }
        }

        fn flush(&mut self) {
            if let Some((win, keep)) = self.commits.take_flush() {
                for (i, &k) in keep.iter().enumerate() {
                    let slot = win.seq_slot[i] as usize;
                    let rows = win.seq_rows(i);
                    let take = (k.max(0) as usize).min(rows.len());
                    self.rings[slot].extend_from_slice(&self.shared_taps[rows.start..rows.start + take]);
                }
            }
        }

        fn prefill_chunk(&mut self, slot: usize, tokens: &[u32]) {
            self.flush();
            self.commits.clear_before_forward();
            self.shared_taps = tokens.to_vec();
            self.commits.set_last_rows(tokens.len());
            self.draft_kv[slot].extend_from_slice(&self.shared_taps);
        }

        fn window(&mut self, slot: usize, pos: usize, tokens: &[u32]) {
            self.flush();
            self.commits.clear_before_forward();
            let b = RowBatch::from_requests(&[RowRequest { slot, first_position: pos as u64, tokens: tokens.to_vec() }]);
            self.shared_taps = tokens.to_vec();
            self.commits.record_window(b);
        }

        fn commit(&mut self, slot: usize, keep: usize) {
            self.commits.commit(slot, keep);
        }

        fn propose_absorb(&mut self, slot: usize) {
            self.flush();
            let drained: Vec<u32> = self.rings[slot].drain(..).collect();
            self.draft_kv[slot].extend(drained);
        }
    }

    #[test]
    fn prefill_on_slot_b_flushes_slot_a_before_overwriting_shared_taps() {
        let prompt_a = [10u32, 11, 12, 13];
        let win_a = [101u32, 102, 103];
        let prompt_b = [900u32, 901, 902, 903, 904];

        // Baseline: slot A alone, no interleaved prefill on slot B.
        let mut alone = DraftTapHarness::new();
        alone.prefill_chunk(0, &prompt_a);
        alone.window(0, prompt_a.len(), &win_a);
        alone.commit(0, 2);
        alone.propose_absorb(0);

        // Interleaved: slot A commits its window, then slot B prefills BEFORE slot A proposes.
        let mut with_b = DraftTapHarness::new();
        with_b.prefill_chunk(0, &prompt_a);
        with_b.window(0, prompt_a.len(), &win_a);
        with_b.commit(0, 2);
        with_b.prefill_chunk(1, &prompt_b);
        assert!(with_b.commits.last_window.is_none(), "prefill_chunk must clear last_window");
        assert_eq!(with_b.commits.last_rows(), prompt_b.len());
        with_b.propose_absorb(0);

        assert_eq!(with_b.draft_kv[0], alone.draft_kv[0], "slot B's prefill corrupted slot A's draft KV");
        assert_eq!(with_b.draft_kv[0], vec![10, 11, 12, 13, 101, 102]);
        assert_eq!(with_b.draft_kv[1], prompt_b);

        // A second flush or a stray commit after prefill must not replay stale window rows.
        with_b.commit(0, 1);
        with_b.propose_absorb(0);
        assert_eq!(with_b.draft_kv[0], alone.draft_kv[0]);
    }
}
