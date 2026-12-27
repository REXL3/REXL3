//! The NemoChonk memory model: what a token, a sequence slot, a window row and a step's rows cost at the serving settings.
//! Integers throughout, so the planner's page arithmetic and admission agree.
//!
//! * **Paged cache per token**, over the 8 sparse-attention layers: one K row and one V row of 256 values (16 query heads share
//!   one KV head) and one indexer key of 128 values. All three are cached in FP8 as the attention kernels store them
//!   (`gb_cuda::nck_dsa`): a byte a value and one f32 power-of-two scale for every 128 values. A KV row is K, V and their four
//!   scales, 528 B (`KV_ROW` there); an indexer key is its 128 codes and one scale, 132 B (`IK_PAGE_BYTES` / 256). So 660 B a
//!   layer and 5,280 B a token (5.16 GiB at 1,048,576 tokens). The constants below repeat that module's, which is not on this
//!   branch's base; the test derives each figure from the shape.
//! * **The drafter** (`mtp`, charged when `opts.mtp`): its one block caches its rows in the trunk's FP8 format, 528 + 132 =
//!   660 B a token. `params.json` says `mtp/fp8_kv_cache: false`, but the served reference writes this block's rows in the
//!   model's one cache format; measured on the teacher, step 1 on held-out rows with FP8 rows against BF16 rows differs by a
//!   KL of 2.7e-3, so FP8 is the default form; with BF16 rows (`config::DrafterKv`) the block keeps 1,024 + 132 B a token.
//! * **Attention workspaces** (in the scratch term): the indexer's selection keeps, for each row of a call, a score for every
//!   position the window can hold, three histograms, a count a tile and a fallback flag, and a slab of 1,024 candidates (8 B
//!   each) a tile: `(stride + 5,120 + tiles + 1) * 4 + tiles * 8,192` bytes with `stride` the window rounded up to 4,096 and
//!   `tiles` = stride / 4,096 (1,593,604 B a row at 262,144 tokens, 6,312,964 B at 1,048,576), and 8 B a call to align the slabs
//!   (`gb_nck_select_ws_bytes`). The attention keeps 16 chunks x 16 heads of 256 partial sums, a max and a sum: 264,192 B a row.
//!   Both serve one call of at most 128 rows and are shared by the 8 layers, so a longer prefill chunk does not grow them:
//!   237.8 MB at 262,144 tokens, 841.9 MB at 1,048,576.
//! * **Recurrent state per slot**, over the 32 Gated DeltaProduct layers: the fp32 state `[24, 64, 128]` (786,432 B) and the BF16
//!   convolution history `[3, 16,896]` (101,376 B): 887,808 B a layer, 28,409,856 B a slot. One buffer: a window does not write
//!   the state, the accepted rows are replayed from the records.
//! * **Window records**: per row and Gated DeltaProduct layer, the fp32 normalised `q` and `k`, the BF16 `v`, and the fp32 decay
//!   and beta of every head and update: 58,752 B (`gb_cuda::gdp::RECORD_ROW_BYTES` once that module is on this branch's base; the
//!   test below derives the figure from the shape).
//! * **Window inputs**: per row and Gated DeltaProduct layer, the window's pre-convolution row (BF16 `[16,896]`, 33,792 B), kept
//!   from the verify to its commit, which replays the kept rows into the convolution history (`verify.rs`). With the records,
//!   92,544 B a row a layer, 2,961,408 B a window row over 32 layers. The commit's kept counts (i32 a row of a call, 512 B) are
//!   in the scratch term.
//! * **The drafter's buffers** (`mtp_device.rs`, charged when `opts.mtp`): its call buffers for 128 rows (the BF16
//!   activations, the fp32 head logits of 128 rows, 134,217,728 B at the real vocabulary, the router's picks and weights, the
//!   experts' outputs, the linears' workspace and fp32 sums), its expert scratch, its own sparse-attention workspaces (the
//!   indexer's selection is priced at the window like the trunk's) and selection, the indexer's query weight as served
//!   (BF16 `[512, 3072]`), and the device round's rows (six BF16 `[128, 3072]`) and arrays. Each is a named line of
//!   [`drafter_buffer_lines`]; they are in the scratch term. Its block table, a page id a page of the window, is per slot
//!   ([`MemoryModel::drafter_state_bytes_per_slot`]); its cache pages are the 660 B a token above.
//! * **Other scratch** (ALLOWANCE, not measured): 256 KiB a row for the activations between kernels (the three streams, two reads, the
//!   stacked projections of 18,528 values, ten experts' hidden rows of 4,096), and fp32 logits for the window's rows. The
//!   engine's allocation test replaces it with the real list when the forward exists.
//! * **The CUDA graphs** (`graph.rs`, `step.rs`): the decode graphs' cache and, with the drafter, the fused steps' hold at most
//!   [`DECODE_GRAPH_CAP`] and [`STEP_GRAPH_CAP`] graphs, whatever the window. Both are priced full in the scratch term ([`graph_cache_lines`]). They
//!   are captured after the boot has sized its slots and the prefix cache, so they come out of [`ACTIVATION_RESERVE`]; the
//!   test below holds the scratch, the window records and the full caches of a 262,144-token boot inside it.
//! * **The prefix cache's store** (`prefix.rs`, sized at the boot from what is free once the slots and the backend are allocated):
//!   a snapshot slot is one sequence's recurrent state, the 28,409,856 B a slot holds; a page is 256 positions of every
//!   sparse-attention layer's KV rows and indexer keys, 1,351,680 B at eight layers. Each is a named line of
//!   [`prefix_snapshot_lines`] and [`prefix_page_lines`]; the store's test compares them with its buffers. With the drafter a page
//!   also holds the MTP block's 256 positions in the trunk's FP8 format (168,960 B), and a snapshot keeps the drafter's host state
//!   at the cut, one waiting row and its token (12,292 B, [`prefix_snapshot_host_bytes`]; host memory is the GPU's on a GB10).
//! * **Vision** ([`image_memory`], when the server serves images): the tower's weights and the working memory of one encode at the largest
//!   image (`vision`'s own figures: what the load allocates) with the encoder's 1 MiB of pinned memory, and the rows the tower makes of
//!   an image, BF16 at the model's width, a row a cell: 3,025 rows for the largest image. The boot counts the first two with the weights,
//!   and the rows of a slot's images with the slot.

use super::config::{DsaShape, NemoChonkConfig, VOCAB};
use super::mtp::MAX_DEPTH;
use super::split::{Columns, Share};
use crate::error::ModelError;
use crate::family::MemorySource;
use crate::kvtables::BLOCK_TOKENS;
use crate::memory::{MemoryOptions, VisionOptions};
use gb_cuda::nck_geom::Geom;
use gb_sched::{KvLayerClass, KvLayout, KvPlane, MemoryError, MemoryModel, MemoryProfile, StepShape, VisionMemory};

/// Tokens of a KV page (the paged cache every family shares).
pub const PAGE_TOKENS: u64 = BLOCK_TOKENS as u64;
/// What the engine holds back for workspaces allocated after the plan: the blanket every family holds.
pub const ACTIVATION_RESERVE: u64 = 5 << 30;
/// Values that share one scale in a cached FP8 row, and the bytes of that scale (an f32 power of two).
pub const FP8_GROUP: u64 = 128;
pub const FP8_SCALE_BYTES: u64 = 4;
/// Rows one call of the indexer or the attention takes (`gb_cuda::nck_dsa::MAX_ROWS`): their workspaces are sized for it.
pub const DSA_CALL_ROWS: u64 = 128;
/// Score keys a tile of the indexer's selection; a row's score stride is the window rounded up to it (`SELECT_TILE`).
pub const SELECT_TILE: u64 = 4096;
/// Bins of the selection's three histograms a row (2,048 + 2,048 + 1,024).
pub const SELECT_HISTOGRAM_BINS: u64 = 5120;
/// Candidates a tile's slab of the selection holds (8 B each: a key and its position).
pub const SELECT_TILE_CANDIDATES: u64 = 1024;
/// Keys a chunk of the attention's sum; a row's `top_k` keys are `top_k / 128` chunks.
pub const ATTN_CHUNK_KEYS: u64 = 128;
/// The scratch allowance a row of a call: the call buffers, the routed experts' scratch and the recurrence's and the linears'
/// workspaces grow by 418,151 bytes a row from 128-row to 4,096-row prompt calls (measured as device free bytes on a GB10,
/// `forward::tests::the_call_buffers_of_long_prompt_calls_are_within_the_priced_allowance`), rounded up to 448 KiB.
pub const SCRATCH_ROW_ALLOWANCE: u64 = 448 << 10;
/// Rows one forward or drafter call takes (`forward::MAX_ROWS`): the call buffers are sized for it.
pub const CALL_ROWS: u64 = 128;
/// The commit's kept counts: an i32 a row of a call.
pub const VERIFY_KEEP_BYTES: u64 = CALL_ROWS * 4;

/// What a captured graph is charged: one of a decode call (a one-row step, a verify window or a commit), and one of a fused step
/// (the last window's commit, the drafter's round and the next window). A graph's memory grows with its kernels. Measured as free
/// device bytes on a GB10 over a synthetic three-block trunk: summing what each part adds over the real trunk's 40 blocks gives
/// 28.4 to 31.1 MB for a window and its commit, and a fused step's drafter round adds up to 2.1 MB
/// (`graph::tests::window_graph_bytes_on_the_small_trunk`, `step::tests::step_graph_bytes_on_the_small_trunk`).
pub const WINDOW_GRAPH_BYTES: u64 = 30 << 20;
pub const STEP_GRAPH_BYTES: u64 = 32 << 20;
/// Graphs held at once: the decode calls' and the fused steps'. Under the other families' 64 each, because the two full caches
/// must fit [`ACTIVATION_RESERVE`] beside the scratch and the window records. A fused step's key has the round's catch-up rows in
/// it: 4 values for one stream at depth 3, 25 for eight streams, in each 4,096-position bucket of the window.
pub const DECODE_GRAPH_CAP: usize = 24;
pub const STEP_GRAPH_CAP: usize = 48;

/// The CUDA graph caches at their cap: the decode calls' graphs and, with the drafter, the fused steps'.
pub fn graph_cache_lines(with_mtp: bool) -> Vec<(&'static str, u64)> {
    graph_lines(with_mtp, GRAPH_BLOCKS)
}

/// [`graph_cache_lines`] of a model: a graph grows with its kernels, so with the blocks past the [`GRAPH_BLOCKS`] the figures were
/// measured for (a cut model is charged the whole figure).
pub fn graph_cache_lines_of(cfg: &NemoChonkConfig, with_mtp: bool) -> Vec<(&'static str, u64)> {
    graph_lines(with_mtp, (cfg.blocks.len() as u64).max(GRAPH_BLOCKS))
}

/// Blocks of the trunk [`WINDOW_GRAPH_BYTES`] and [`STEP_GRAPH_BYTES`] are the graphs of (Nano's).
pub const GRAPH_BLOCKS: u64 = 40;

fn graph_lines(with_mtp: bool, blocks: u64) -> Vec<(&'static str, u64)> {
    let of = |cap: usize, bytes: u64| cap as u64 * (bytes * blocks).div_ceil(GRAPH_BLOCKS);
    let mut lines = vec![("decode graphs", of(DECODE_GRAPH_CAP, WINDOW_GRAPH_BYTES))];
    if with_mtp {
        lines.push(("fused step graphs", of(STEP_GRAPH_CAP, STEP_GRAPH_BYTES)));
    }
    lines
}

/// Bytes of a cached row of `values` values: FP8 codes with an f32 scale a group of 128, or BF16.
pub fn row_bytes(values: u64, fp8: bool) -> u64 {
    if fp8 {
        values + values.div_ceil(FP8_GROUP) * FP8_SCALE_BYTES
    } else {
        values * 2
    }
}

/// The planes one sparse-attention layer caches a token: the KV row (K, V and their scales, one page kind) and the indexer
/// key (the other).
fn dsa_planes(d: &DsaShape) -> Vec<KvPlane> {
    let kv = (d.kv_heads * d.head_dim) as u64;
    vec![
        KvPlane::per_token("kv", 2 * row_bytes(kv, d.fp8_kv), 1),
        KvPlane::per_token("index_key", row_bytes(d.index_dim as u64, d.fp8_index), 1),
    ]
}

/// Bytes of the indexer's selection workspace for a call of `rows` rows over a window of `max_context` positions.
pub fn index_workspace_bytes(rows: u64, max_context: u64) -> u64 {
    let stride = max_context.div_ceil(SELECT_TILE).max(1) * SELECT_TILE;
    let tiles = stride / SELECT_TILE;
    rows.min(DSA_CALL_ROWS) * ((stride + SELECT_HISTOGRAM_BINS + tiles + 1) * 4 + tiles * SELECT_TILE_CANDIDATES * 8) + 8
}

/// Bytes of the attention's workspace for a call of `rows` rows: per chunk and query head, a partial sum a value, a max and
/// a sum, in fp32.
pub fn attn_workspace_bytes(d: &DsaShape, rows: u64) -> u64 {
    attn_workspace_bytes_of(d, d.heads, rows)
}

/// [`attn_workspace_bytes`] of a rank running `heads` of the query heads.
pub fn attn_workspace_bytes_of(d: &DsaShape, heads: usize, rows: u64) -> u64 {
    let chunks = (d.top_k as u64).div_ceil(ATTN_CHUNK_KEYS);
    rows.min(DSA_CALL_ROWS) * chunks * heads as u64 * (d.head_dim as u64 + 2) * 4
}

/// Bytes of one Gated DeltaProduct layer's state for one sequence: the fp32 state matrix and the BF16 convolution history.
pub fn gdp_state_bytes(cfg: &NemoChonkConfig) -> u64 {
    gdp_state_bytes_of(&Share::whole(cfg))
}

/// [`gdp_state_bytes`] of a rank's heads.
pub fn gdp_state_bytes_of(s: &Share) -> u64 {
    (s.state_elems() * 4 + s.history_elems() * 2) as u64
}

/// Bytes one window row records in one Gated DeltaProduct layer.
pub fn gdp_record_bytes(cfg: &NemoChonkConfig) -> u64 {
    gdp_record_bytes_of(&Share::whole(cfg))
}

/// [`gdp_record_bytes`] of a rank's heads.
pub fn gdp_record_bytes_of(s: &Share) -> u64 {
    let heads = s.gdp_heads().len();
    ((s.q_dim() + s.k_dim()) * 4 + s.v_dim() * 2 + (heads + heads * s.gdp.updates) * 4) as u64
}

/// Bytes one window row keeps of its pre-convolution input in one Gated DeltaProduct layer, for the commit's replay.
pub fn gdp_window_input_bytes(cfg: &NemoChonkConfig) -> u64 {
    gdp_window_input_bytes_of(&Share::whole(cfg))
}

/// [`gdp_window_input_bytes`] of a rank's heads.
pub fn gdp_window_input_bytes_of(s: &Share) -> u64 {
    (s.conv_dim() * 2) as u64
}

/// What [`super::forward::Forward::enable_verify`] allocates for windows of `rows` rows, line by line.
pub fn verify_window_lines(cfg: &NemoChonkConfig, rows: u64) -> Vec<(&'static str, u64)> {
    verify_window_lines_of(cfg, &Share::whole(cfg), rows)
}

/// [`verify_window_lines`] of one rank.
pub fn verify_window_lines_of(cfg: &NemoChonkConfig, s: &Share, rows: u64) -> Vec<(&'static str, u64)> {
    let layers = cfg.gdp_layers() as u64;
    vec![
        ("gdp window records", layers * rows * gdp_record_bytes_of(s)),
        ("gdp window inputs", layers * rows * gdp_window_input_bytes_of(s)),
        ("commit keep counts", VERIFY_KEEP_BYTES),
    ]
}

/// Bytes a row of a call takes in the call buffers whose widths follow the model and the share: the streams, the reads and
/// updates, the recurrence's projections, the attention's, the feed-forward's hidden rows, and the routed experts' pairs and
/// staging. The kernels' workspaces are not in it: [`scratch_row_allowance`] scales the measured whole by it.
fn call_row_bytes(cfg: &NemoChonkConfig, s: &Share) -> u64 {
    let (dim, m) = (cfg.geom.dim, cfg.moe);
    let iq = cfg.dsa.index_heads * cfg.dsa.index_dim;
    // x, the streams, three reads, two updates, the attention's and the indexer's rounded inputs
    let streams = s.row_elems() + 8 * dim;
    let gdp = 2 * s.conv_dim() + 2 * s.gdp_out() + s.whole_width(Columns::GdpOut);
    let attention = s.attn_q() + s.whole_width(Columns::AttnOut) + 2 * iq;
    let hidden = 2 * cfg.dense_hidden.max(m.hidden) + 2 * m.latent;
    // the pairs' outputs (fp32), and each pair's staged latent and hidden row (fp16)
    let pairs = m.top * (2 * m.latent + m.latent + m.hidden);
    2 * (streams + gdp + attention + hidden + pairs) as u64
}

/// The scratch allowance a row of a call for a model and a share: [`SCRATCH_ROW_ALLOWANCE`], measured on Nano's forward, times the
/// ratio of the two call rows ([`call_row_bytes`]), rounded up to 1 KiB. Nano on one node is the measured figure itself;
/// `forward::tests::flash` holds Flash's forward to its own.
pub fn scratch_row_allowance(cfg: &NemoChonkConfig, s: &Share) -> u64 {
    if cfg.geom == Geom::NANO && s.is_whole() {
        return SCRATCH_ROW_ALLOWANCE;
    }
    (SCRATCH_ROW_ALLOWANCE * call_row_bytes(cfg, s)).div_ceil(NANO_CALL_ROW_BYTES).next_multiple_of(1 << 10)
}

/// [`call_row_bytes`] of Nano on one node, whose buffers [`SCRATCH_ROW_ALLOWANCE`] was measured on.
const NANO_CALL_ROW_BYTES: u64 = 343_040;

/// The (k, n) of every EXL3 linear the drafter runs on a rank: `mtp_linear`, the head, the attention's four, the latent down and
/// up projections and the shared expert's two.
fn drafter_linear_shapes(cfg: &NemoChonkConfig, s: &Share, vocab: usize) -> [(usize, usize); 10] {
    let (q, kv) = (cfg.dsa.heads * cfg.dsa.head_dim, cfg.dsa.head_dim);
    let (m, dim) = (cfg.moe, cfg.geom.dim);
    [
        (2 * dim, dim),
        (dim, s.head(vocab).len()),
        (dim, s.attn_q()),
        (dim, kv),
        (dim, kv),
        (q, dim),
        (dim, m.latent),
        (m.latent, dim),
        (dim, m.hidden),
        (m.hidden, s.ffn_out().len()),
    ]
}

/// What `mtp_device::DeviceMtp::new` allocates besides its cache pages and its block table, line by line, for a
/// head of `vocab` outputs and a window of `max_context` positions.
pub fn drafter_buffer_lines(cfg: &NemoChonkConfig, vocab: u64, max_context: u64) -> Vec<(&'static str, u64)> {
    drafter_buffer_lines_of(cfg, &Share::whole(cfg), vocab, max_context)
}

/// [`drafter_buffer_lines`] of one rank.
pub fn drafter_buffer_lines_of(cfg: &NemoChonkConfig, s: &Share, vocab: u64, max_context: u64) -> Vec<(&'static str, u64)> {
    use gb_cuda::{nck_dsa as nd, nmc_ffn as nf};
    let r = CALL_ROWS;
    let d = cfg.mtp.as_ref().map_or(cfg.dsa, |m| m.dsa);
    let m = cfg.moe;
    let (dim, q, kv, iq) =
        (cfg.geom.dim as u64, (d.heads * d.head_dim) as u64, d.head_dim as u64, (d.index_heads * d.index_dim) as u64);
    // input, cat (two rows), out, xq, iq_in; aq, ao; ak, av; iq; ik; iw; hidden, hidden_act; z, zn
    let bf16_values = 6 * dim
        + s.attn_q() as u64
        + q
        + 2 * kv
        + iq
        + (d.index_dim + d.index_heads) as u64
        + 2 * m.hidden as u64
        + 2 * m.latent as u64;
    let linear_ws = drafter_linear_shapes(cfg, s, vocab as usize)
        .iter()
        .map(|&(k, n)| gb_cuda::exl3_linear::linear_workspace_bytes(r as usize, k, n, 2))
        .max()
        .unwrap_or(0)
        .max(4) as u64;
    let window = max_context.div_ceil(nd::PAGE as u64) * nd::PAGE as u64;
    vec![
        ("drafter activations", r * bf16_values * 2),
        ("drafter logits", (r * nf::EXPERTS as u64 * 4).max(r * vocab * 4)),
        ("drafter router picks and weights", 2 * r * nf::TOP_K as u64 * 4),
        ("drafter expert outputs", r * (m.top * m.latent) as u64 * 4),
        ("drafter linear workspace", linear_ws),
        ("drafter linear sums", r * iq * 4),
        (
            "drafter expert scratch",
            gb_cuda::nmc_moe::Scratch::bytes_for(s.experts().len(), m.top, m.latent, m.hidden, r as usize) as u64,
        ),
        ("drafter indexer queries", r * iq + r * d.index_heads as u64 * 4),
        ("drafter indexer workspace", index_workspace_bytes(r, window).max(4)),
        ("drafter attention workspace", attn_workspace_bytes_of(&d, s.attn_heads().len(), r).max(4)),
        ("drafter selection", r * nd::TOPK as u64 * 4 + r * 4),
        // a checkpoint without block scales is served as stored: no second copy
        ("drafter indexer wq_b as served", if cfg.fp8_linears { iq * dim * 2 } else { 0 }),
        // the device round (`DeviceMtp::round`): x0, n2, r1, the shared expert's output, o and the head's input
        ("drafter round rows", 6 * r * dim * 2),
        // its tokens, hidden-row and last-row indices, picks and margins (a window's rows a stream), each depth's slots and positions
        ("drafter round arrays", (3 * r + 2 * (MAX_DEPTH as u64 + 1) * r + 2 * MAX_DEPTH as u64 * r) * 4),
    ]
}

/// What a rank allocates once, whatever its calls' rows, that [`RankMemory`] leaves out. Its scratch term prices a row of a call
/// by how much the buffers grow between two call sizes ([`SCRATCH_ROW_ALLOWANCE`]), and a buffer that is there at both is not in
/// that figure. A group adds these lines to what it holds back (`tp_boot::rank_extra`); Nano on one node holds its own inside the
/// blanket its profile was qualified with ([`ACTIVATION_RESERVE`]).
pub fn fixed_buffer_lines_of(cfg: &NemoChonkConfig, s: &Share, opts: &MemoryOptions) -> Vec<(&'static str, u64)> {
    use gb_cuda::nmc_moe::{Experts, Scratch};
    let (m, held) = (cfg.moe, s.experts().len());
    let banks = cfg.moe_layers() + (opts.mtp && cfg.mtp.is_some()) as usize;
    vec![
        // the grouped kernels read a layer's sign vectors from one buffer; the loader's own stay in its arena
        ("expert banks", (banks * Experts::bytes_for(held, m.latent, m.hidden)) as u64),
        // held beside the prompt calls' larger one
        ("decode expert scratch", Scratch::bytes_for_owned(held, m.top, m.latent, m.hidden, CALL_ROWS as usize) as u64),
        // the forward keeps a call's every row; the scratch term prices the window's
        ("logits past the window's rows", CALL_ROWS.saturating_sub(opts.window_rows as u64) * VOCAB as u64 * 4),
    ]
}

/// The drafter's block table a slot: one page id a page of the window.
pub fn drafter_table_bytes_per_slot(max_context: u64) -> u64 {
    max_context.div_ceil(gb_cuda::nck_dsa::PAGE as u64) * 4
}

/// What one snapshot slot of the prefix cache's store holds on the device, line by line: every Gated DeltaProduct layer's fp32
/// state and BF16 convolution history of one sequence.
pub fn prefix_snapshot_lines(cfg: &NemoChonkConfig) -> Vec<(&'static str, u64)> {
    prefix_snapshot_lines_of(cfg, &Share::whole(cfg))
}

/// [`prefix_snapshot_lines`] of one rank.
pub fn prefix_snapshot_lines_of(cfg: &NemoChonkConfig, s: &Share) -> Vec<(&'static str, u64)> {
    let layers = cfg.gdp_layers() as u64;
    vec![
        ("snapshot gdp states", layers * (s.state_elems() * 4) as u64),
        ("snapshot gdp conv histories", layers * (s.history_elems() * 2) as u64),
    ]
}

/// What a snapshot keeps on the host with the drafter: the drafter's state at a prompt's cut, the one row it has not fed (its
/// fp32 hidden row; the backend feeds every row of a prompt call but the last) and that row's token.
pub fn prefix_snapshot_host_bytes(cfg: &NemoChonkConfig, with_mtp: bool) -> u64 {
    if with_mtp && cfg.mtp.is_some() {
        (cfg.geom.dim * 4 + 4) as u64
    } else {
        0
    }
}

/// What one page of the prefix cache's store holds, line by line: 256 positions of every sparse-attention layer's KV rows and
/// indexer keys, in the format the paged cache keeps them, and the MTP block's with `with_mtp` (in the form it is kept, as
/// [`MemoryModel::kv_layout`]).
pub fn prefix_page_lines(cfg: &NemoChonkConfig, with_mtp: bool) -> Vec<(&'static str, u64)> {
    let (planes, layers) = (dsa_planes(&cfg.dsa), cfg.dsa_layers() as u64);
    let mut lines: Vec<(&'static str, u64)> = planes
        .iter()
        .map(|p| {
            (if p.name == "kv" { "page kv rows" } else { "page indexer keys" }, layers * PAGE_TOKENS * p.elems * p.bytes_per_elem)
        })
        .collect();
    if let (true, Some(m)) = (with_mtp, &cfg.mtp) {
        let d = m.dsa_as_kept();
        for p in dsa_planes(&d) {
            let name = if p.name == "kv" { "page drafter kv rows" } else { "page drafter indexer keys" };
            lines.push((name, PAGE_TOKENS * p.elems * p.bytes_per_elem));
        }
    }
    lines
}

/// Bytes of one snapshot slot (its device lines and its host state) and of one page of the prefix cache's store: what the boot
/// sizes the cache with.
pub fn prefix_unit_bytes(cfg: &NemoChonkConfig, with_mtp: bool) -> (u64, u64) {
    prefix_unit_bytes_of(cfg, &Share::whole(cfg), with_mtp)
}

/// [`prefix_unit_bytes`] of one rank. The pages are whole on every rank (each runs its query heads over the whole caches).
pub fn prefix_unit_bytes_of(cfg: &NemoChonkConfig, s: &Share, with_mtp: bool) -> (u64, u64) {
    (sum(&prefix_snapshot_lines_of(cfg, s)) + prefix_snapshot_host_bytes(cfg, with_mtp), sum(&prefix_page_lines(cfg, with_mtp)))
}

fn sum(lines: &[(&str, u64)]) -> u64 {
    lines.iter().map(|l| l.1).sum()
}

/// The whole model on one node: [`RankMemory`] with everything in the share.
pub struct NemoChonkMemory<'a> {
    pub cfg: &'a NemoChonkConfig,
    pub opts: MemoryOptions,
}

impl<'a> NemoChonkMemory<'a> {
    fn rank(&self) -> RankMemory<'a> {
        RankMemory { cfg: self.cfg, share: Share::whole(self.cfg), opts: self.opts, exchange_bytes: 0 }
    }
}

/// The memory of one rank: what its share of the model costs a token, a slot, a window row and a step's rows, and what its
/// exchanges with its peers stage. The caches, the streams and the logits are whole on every rank.
pub struct RankMemory<'a> {
    pub cfg: &'a NemoChonkConfig,
    pub share: Share,
    pub opts: MemoryOptions,
    /// Bytes of the rank's exchange buffers (0 on one node).
    pub exchange_bytes: u64,
}

impl RankMemory<'_> {
    fn drafting(&self) -> bool {
        self.opts.mtp && self.cfg.mtp.is_some()
    }
}

impl MemoryModel for NemoChonkMemory<'_> {
    fn family(&self) -> &str {
        "nemochonk"
    }
    fn kv_layout(&self) -> KvLayout {
        self.rank().kv_layout()
    }
    fn recurrent_layers(&self) -> u64 {
        self.rank().recurrent_layers()
    }
    fn state_bytes_per_seq(&self) -> u64 {
        self.rank().state_bytes_per_seq()
    }
    fn window_record_bytes_per_row(&self) -> u64 {
        self.rank().window_record_bytes_per_row()
    }
    fn scratch_bytes(&self, rows: u64) -> u64 {
        self.rank().scratch_bytes(rows)
    }
    fn activation_reserve(&self) -> u64 {
        self.rank().activation_reserve()
    }
    fn drafter_state_bytes_per_slot(&self) -> u64 {
        self.rank().drafter_state_bytes_per_slot()
    }
    fn vision(&self) -> Option<VisionMemory> {
        self.rank().vision()
    }
}

impl MemoryModel for RankMemory<'_> {
    fn family(&self) -> &str {
        "nemochonk"
    }

    fn kv_layout(&self) -> KvLayout {
        let mut layout = KvLayout::new().with(KvLayerClass {
            name: "dsa",
            layers: self.cfg.dsa_layers() as u64,
            planes: dsa_planes(&self.cfg.dsa),
        });
        if self.opts.mtp {
            if let Some(m) = &self.cfg.mtp {
                // the format this engine keeps, whatever params.json says (`config::DrafterKv`)
                let d = m.dsa_as_kept();
                layout = layout.with(KvLayerClass { name: "mtp", layers: 1, planes: dsa_planes(&d) });
            }
        }
        layout
    }

    fn recurrent_layers(&self) -> u64 {
        self.cfg.gdp_layers() as u64
    }

    fn state_bytes_per_seq(&self) -> u64 {
        self.recurrent_layers() * gdp_state_bytes_of(&self.share)
    }

    /// The records and the pre-convolution inputs a window row keeps (`verify_window_lines` per row).
    fn window_record_bytes_per_row(&self) -> u64 {
        self.recurrent_layers() * (gdp_record_bytes_of(&self.share) + gdp_window_input_bytes_of(&self.share))
    }

    fn scratch_bytes(&self, rows: u64) -> u64 {
        let attention = if self.cfg.dsa_layers() > 0 {
            index_workspace_bytes(rows, self.opts.max_context as u64)
                + attn_workspace_bytes_of(&self.cfg.dsa, self.share.attn_heads().len(), rows)
        } else {
            0
        };
        let drafter = if self.drafting() {
            sum(&drafter_buffer_lines_of(self.cfg, &self.share, VOCAB as u64, self.opts.max_context as u64))
        } else {
            0
        };
        let graphs = sum(&graph_cache_lines_of(self.cfg, self.drafting()));
        attention
            + rows * scratch_row_allowance(self.cfg, &self.share)
            + self.opts.window_rows as u64 * VOCAB as u64 * 4
            + VERIFY_KEEP_BYTES
            + drafter
            + graphs
            + self.exchange_bytes
    }

    fn activation_reserve(&self) -> u64 {
        ACTIVATION_RESERVE
    }

    /// The drafter is one attention and MoE block: its cache is in the pages and it carries no state of its own; a slot
    /// takes a row of its block table.
    fn drafter_state_bytes_per_slot(&self) -> u64 {
        if self.drafting() {
            drafter_table_bytes_per_slot(self.opts.max_context as u64)
        } else {
            0
        }
    }

    /// `None` also when the tower can not be priced; a boot that serves images asks [`image_memory`] itself, and is refused then.
    fn vision(&self) -> Option<VisionMemory> {
        self.opts.vision.and_then(|v| image_memory(self.cfg, &v).ok().flatten())
    }
}

/// What images take: the tower's weights, one encode's working memory at the largest image the server accepts, and the rows of one such
/// image. `None` for a pack without a tower.
pub fn image_memory(cfg: &NemoChonkConfig, o: &VisionOptions) -> Result<Option<VisionMemory>, ModelError> {
    let Some(v) = &cfg.vision else { return Ok(None) };
    let side = super::image_preprocessing(v, o.max_image_tokens)?.side_cells();
    Ok(Some(VisionMemory {
        weight_bytes: Some(super::vision::weight_region_bytes(&cfg.geom)?),
        encoder_scratch_bytes: super::vision::scratch_bytes(&cfg.geom, side * side * v.merge * v.merge)?
            + super::vision_serve::READ_BACK as u64,
        feature_bytes_per_image: (side * side * cfg.geom.dim * 2) as u64,
    }))
}

/// The validated profile of `cfg` at `opts`. Refuses `opts.mtp` for a checkpoint with no drafter block.
pub fn memory_profile(cfg: &NemoChonkConfig, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
    memory_profile_for(cfg, &Share::whole(cfg), 0, opts)
}

/// [`memory_profile`] of one rank: its `share` of the model and the `exchange_bytes` its exchanges stage.
pub fn memory_profile_for(
    cfg: &NemoChonkConfig,
    share: &Share,
    exchange_bytes: u64,
    opts: &MemoryOptions,
) -> Result<MemoryProfile, MemoryError> {
    if opts.mtp && cfg.mtp.is_none() {
        return Err(MemoryError::Inconsistent(
            "nemochonk: the MTP drafter was asked for and params.json has no `mtp` block".into(),
        ));
    }
    let shape = StepShape {
        page_tokens: PAGE_TOKENS,
        window_rows: opts.window_rows as u64,
        scratch_rows: (opts.prefill_rows as u64).max(opts.window_rows as u64),
    };
    MemoryProfile::new(&RankMemory { cfg, share: *share, opts: *opts, exchange_bytes }, shape)
}

/// What a boot holds back for the call buffers, the workspaces, the window records and the graphs. Nano on one node keeps the
/// blanket its profile was qualified with ([`ACTIVATION_RESERVE`]). Any other model or share holds back what is modelled when that is
/// more: Flash's wider rows and its larger window pass the blanket.
pub fn boot_reserve(cfg: &NemoChonkConfig, share: &Share, profile: &MemoryProfile) -> u64 {
    if cfg.geom == Geom::NANO && share.is_whole() {
        ACTIVATION_RESERVE
    } else {
        profile.engine_reserve_bytes()
    }
}

pub struct NemoChonkMemorySource {
    cfg: NemoChonkConfig,
}

impl NemoChonkMemorySource {
    pub fn new(cfg: NemoChonkConfig) -> Self {
        Self { cfg }
    }
}

impl MemorySource for NemoChonkMemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        memory_profile(&self.cfg, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{real, root};
    use super::*;

    fn opts() -> MemoryOptions {
        MemoryOptions { mtp: false, vision: None, ..MemoryOptions::serving_defaults() }
    }

    #[test]
    fn the_cache_the_state_and_the_records_by_hand() {
        let c = real();
        let p = memory_profile(&c, &opts()).unwrap();
        assert_eq!(p.family(), "nemochonk");
        // an FP8 row of 256 values is 256 codes and two f32 scales, a key of 128 is 128 codes and one
        assert_eq!((row_bytes(256, true), row_bytes(128, true), row_bytes(256, false)), (264, 132, 512));
        // the attention kernels' KV row (K, V, four scales) and indexer page (256 keys, then 256 scales)
        assert_eq!(2 * row_bytes(256, true), 528);
        assert_eq!(PAGE_TOKENS * row_bytes(128, true), 33_792);
        assert_eq!(p.kv_bytes_per_token(), 8 * (528 + 132));
        assert_eq!(p.kv_bytes_per_token(), 5_280);
        // with the drafter
        let mtp = memory_profile(&c, &MemoryOptions { mtp: true, ..opts() }).unwrap();
        // the drafter's rows in the trunk's FP8 format
        assert_eq!(mtp.kv_bytes_per_token(), 5_280 + 660);
        // 32 layers x (24 x 64 x 128 fp32 + 3 x 16,896 BF16)
        assert_eq!(gdp_state_bytes(&c), 786_432 + 101_376);
        assert_eq!(p.state_bytes_per_seq(), 32 * 887_808);
        assert_eq!(p.recurrent_layers(), 32);
        // per layer and row: q 3,072 and k 9,216 fp32, v 4,608 BF16, 24 decays and 72 betas fp32
        assert_eq!(gdp_record_bytes(&c), 12_288 * 4 + 4_608 * 2 + 96 * 4);
        assert_eq!(gdp_record_bytes(&c), 58_752);
        // and the window's pre-convolution row: 16,896 BF16 values
        assert_eq!(gdp_window_input_bytes(&c), 33_792);
        assert_eq!(p.window_record_bytes_per_row(), 32 * (58_752 + 33_792));
        assert_eq!(p.window_record_bytes_per_row(), 2_961_408);
        let lines = verify_window_lines(&c, 5);
        assert_eq!(sum(&lines), 5 * p.window_record_bytes_per_row() + 512);
    }

    #[test]
    fn the_prefix_store_by_hand() {
        let c = real();
        // a snapshot is a slot's recurrent state: 32 layers x (24 x 64 x 128 fp32 + 3 x 16,896 BF16)
        assert_eq!(sum(&prefix_snapshot_lines(&c)), 32 * (786_432 + 101_376));
        let p = memory_profile(&c, &opts()).unwrap();
        assert_eq!(sum(&prefix_snapshot_lines(&c)), p.state_bytes_per_seq());
        // a page: 256 positions x 8 layers x (528 B of KV row + 132 B of indexer key), the paged cache's bytes a token
        assert_eq!(sum(&prefix_page_lines(&c, false)), 256 * 8 * (528 + 132));
        assert_eq!(sum(&prefix_page_lines(&c, false)), PAGE_TOKENS * p.kv_bytes_per_token());
        assert_eq!(prefix_unit_bytes(&c, false), (28_409_856, 1_351_680));
        // with the drafter: the block's 256 positions on a page (the paged cache's bytes a token with the drafter), and one
        // waiting fp32 row of 3,072 and its token on the host a snapshot
        let mtp = memory_profile(&c, &MemoryOptions { mtp: true, ..opts() }).unwrap();
        assert_eq!(sum(&prefix_page_lines(&c, true)), PAGE_TOKENS * mtp.kv_bytes_per_token());
        // BF16 rows in the drafter alone: 496 B a token more, in the slots and in the store alike
        let mut wide = c.clone();
        wide.mtp = wide.mtp.map(|m| super::super::config::MtpShape { kv: super::super::config::DrafterKv::Bf16, ..m });
        let w = memory_profile(&wide, &MemoryOptions { mtp: true, ..opts() }).unwrap();
        assert_eq!(w.kv_bytes_per_token(), mtp.kv_bytes_per_token() + 496);
        assert_eq!(sum(&prefix_page_lines(&wide, true)), PAGE_TOKENS * w.kv_bytes_per_token());
        assert_eq!(prefix_page_lines(&wide, false), prefix_page_lines(&c, false));
        assert_eq!(prefix_snapshot_host_bytes(&c, true), 3_072 * 4 + 4);
        assert_eq!(prefix_unit_bytes(&c, true), (28_409_856 + 12_292, 1_351_680 + 168_960));
        // a checkpoint without the block prices none of it
        let mut bare = c.clone();
        bare.mtp = None;
        assert_eq!(prefix_unit_bytes(&bare, true), prefix_unit_bytes(&bare, false));
    }

    #[test]
    fn the_drafter_buffers_by_hand() {
        let c = real();
        assert_eq!(CALL_ROWS as usize, super::super::forward::MAX_ROWS);
        let lines = drafter_buffer_lines(&c, VOCAB as u64, 262_144);
        let line = |name: &str| lines.iter().find(|l| l.0 == name).unwrap().1;
        // 6 x 3,072 + 2 x 4,096 + 2 x 256 + 512 + 128 + 4 + 2 x 4,096 + 2 x 768 BF16 values a row
        assert_eq!(line("drafter activations"), 128 * 37_508 * 2);
        assert_eq!(line("drafter logits"), 128 * 262_144 * 4);
        assert_eq!(line("drafter logits"), 134_217_728);
        assert_eq!(line("drafter router picks and weights"), 128 * 10 * 8);
        assert_eq!(line("drafter expert outputs"), 128 * 7_680 * 4);
        assert_eq!(line("drafter linear sums"), 128 * 512 * 4);
        assert_eq!(line("drafter indexer queries"), 128 * (512 + 16));
        assert_eq!(line("drafter indexer workspace"), 203_981_320);
        assert_eq!(line("drafter attention workspace"), 128 * 264_192);
        assert_eq!(line("drafter selection"), 128 * (2_048 + 1) * 4);
        assert_eq!(line("drafter indexer wq_b as served"), 3_145_728);
        assert_eq!(line("drafter round rows"), 6 * 128 * 3_072 * 2);
        assert_eq!(line("drafter round arrays"), (3 + 18 + 16) * 128 * 4);
        assert_eq!(drafter_table_bytes_per_slot(262_144), 4_096);
        assert_eq!(drafter_table_bytes_per_slot(262_145), 4_100);
        // in the profile only with the drafter
        let o = MemoryOptions { max_context: 262_144, ..opts() };
        let without = NemoChonkMemory { cfg: &c, opts: o };
        let with = NemoChonkMemory { cfg: &c, opts: MemoryOptions { mtp: true, ..o } };
        let step_graphs = STEP_GRAPH_CAP as u64 * STEP_GRAPH_BYTES;
        assert_eq!(with.scratch_bytes(128) - without.scratch_bytes(128), sum(&lines) + step_graphs);
        assert_eq!((without.drafter_state_bytes_per_slot(), with.drafter_state_bytes_per_slot()), (0, 4_096));
    }

    #[test]
    fn a_million_token_window_is_a_cache_of_about_five_gib() {
        let c = real();
        let p = memory_profile(&c, &MemoryOptions { max_context: 1_048_576, ..opts() }).unwrap();
        assert_eq!(p.kv_bytes_per_token() * 1_048_576, 5_536_481_280);
        let mtp = memory_profile(&c, &MemoryOptions { mtp: true, max_context: 1_048_576, ..opts() }).unwrap();
        assert_eq!(mtp.kv_bytes_per_token() * 1_048_576, 6_228_541_440);
    }

    #[test]
    fn the_attention_workspaces_are_priced_from_the_window_and_the_call() {
        let c = real();
        // a row at 262,144 positions: 262,144 scores, 5,120 histogram bins, 64 tile counts and a flag, fp32, and 64 slabs of
        // 1,024 candidates of 8 B; 8 B a call to align the slabs
        assert_eq!(index_workspace_bytes(1, 262_144), (262_144 + 5_120 + 64 + 1) * 4 + 64 * 1_024 * 8 + 8);
        assert_eq!(index_workspace_bytes(128, 262_144), 203_981_320);
        assert_eq!(index_workspace_bytes(128, 1_048_576), 808_059_400);
        // a window that is not a multiple of the tile rounds up; a call never takes more than 128 rows
        assert_eq!(index_workspace_bytes(1, 4_097), (8_192 + 5_120 + 2 + 1) * 4 + 2 * 1_024 * 8 + 8);
        assert_eq!(index_workspace_bytes(4_096, 262_144), index_workspace_bytes(128, 262_144));
        // 16 chunks x 16 heads x (256 sums, a max, a sum), fp32
        assert_eq!(attn_workspace_bytes(&c.dsa, 1), 264_192);
        assert_eq!(attn_workspace_bytes(&c.dsa, 4_096), 128 * 264_192);
        // the scratch term carries both, and grows with the window by exactly the indexer's part
        let at = |max_context: usize, prefill_rows: usize| {
            let o = MemoryOptions { max_context, prefill_rows, ..opts() };
            NemoChonkMemory { cfg: &c, opts: o }.scratch_bytes(prefill_rows as u64)
        };
        let flat = |rows: u64| {
            rows * SCRATCH_ROW_ALLOWANCE
                + opts().window_rows as u64 * VOCAB as u64 * 4
                + VERIFY_KEEP_BYTES
                + DECODE_GRAPH_CAP as u64 * WINDOW_GRAPH_BYTES
        };
        assert_eq!(at(262_144, 128), 203_981_320 + 33_816_576 + flat(128));
        assert_eq!(at(1_048_576, 128) - at(262_144, 128), 808_059_400 - 203_981_320);
        assert_eq!(at(262_144, 2_048) - at(262_144, 128), (2_048 - 128) * SCRATCH_ROW_ALLOWANCE);
        // a trunk with no attention layer holds neither
        let short = c.truncated(4).unwrap();
        assert_eq!(short.dsa_layers(), 0);
        let o = MemoryOptions { max_context: 262_144, ..opts() };
        assert_eq!(NemoChonkMemory { cfg: &short, opts: o }.scratch_bytes(128), flat(128));
    }

    /// The graph caches are priced at their cap, the same at every window, and a 262,144-token boot with the drafter (the
    /// serving defaults: 64-row windows, 4,096-row prompt calls) keeps its scratch, window records and full graph caches inside
    /// the reserve the boot holds back.
    #[test]
    fn the_full_graph_caches_are_priced_inside_the_reserve() {
        let c = real();
        assert_eq!(graph_cache_lines(false), [("decode graphs", 720 << 20)]);
        assert_eq!(sum(&graph_cache_lines(true)), (24 * 30 + 48 * 32) << 20);
        let o = MemoryOptions { mtp: true, max_context: 262_144, ..opts() };
        let m = NemoChonkMemory { cfg: &c, opts: o };
        let p = memory_profile(&c, &o).unwrap();
        let modelled = m.scratch_bytes(o.prefill_rows as u64) + p.window_record_bytes();
        assert!(modelled > sum(&graph_cache_lines(true)));
        assert!(modelled <= ACTIVATION_RESERVE, "{modelled} B of scratch, records and graphs");
        assert_eq!(p.engine_reserve_bytes(), ACTIVATION_RESERVE);
    }

    #[test]
    fn the_drafter_is_refused_for_a_checkpoint_without_one() {
        let mut r = root();
        r.as_object_mut().unwrap().remove("mtp");
        let c = NemoChonkConfig::from_json(&r).unwrap();
        assert!(memory_profile(&c, &opts()).is_ok());
        let e = memory_profile(&c, &MemoryOptions { mtp: true, ..opts() }).unwrap_err();
        assert!(e.to_string().contains("no `mtp` block"), "{e}");
    }

    /// Flash on one node, by hand from its shape.
    #[test]
    fn flash_by_hand() {
        use super::super::config::tests::flash;
        let c = flash();
        let o = MemoryOptions { max_context: 1_048_576, ..opts() };
        let p = memory_profile(&c, &o).unwrap();
        // 12 sparse-attention layers of 528 + 132 B, and the drafter's one
        assert_eq!(p.kv_bytes_per_token(), 12 * 660);
        let mtp = MemoryOptions { mtp: true, ..o };
        assert_eq!(memory_profile(&c, &mtp).unwrap().kv_bytes_per_token(), 13 * 660);
        // 40 layers x (40 heads x 64 x 128 fp32 + 3 rows of 40 x (128 + 384 + 192) BF16)
        assert_eq!(gdp_state_bytes(&c), 1_310_720 + 168_960);
        assert_eq!(p.state_bytes_per_seq(), 40 * 1_479_680);
        assert_eq!(p.state_bytes_per_seq(), 59_187_200);
        // q 5,120 and k 15,360 fp32, v 7,680 BF16, 40 decays and 120 betas fp32; the input row 28,160 BF16
        assert_eq!(gdp_record_bytes(&c), 20_480 * 4 + 7_680 * 2 + 160 * 4);
        assert_eq!(gdp_window_input_bytes(&c), 56_320);
        assert_eq!(p.window_record_bytes_per_row(), 40 * 154_240);
        assert_eq!(prefix_unit_bytes(&c, true), (59_187_200 + 5_632 * 4 + 4, 256 * 13 * 660));
        // 32 query heads: twice Nano's workspace a row
        assert_eq!(attn_workspace_bytes(&c.dsa, 1), 2 * 264_192);
        // 52 blocks against the 40 the graphs were measured on
        assert_eq!(sum(&graph_cache_lines_of(&c, true)), (24 * 39) * (1 << 20) + 48 * ((32u64 << 20) * 52).div_ceil(40));
        assert_eq!(sum(&graph_cache_lines_of(&real(), true)), sum(&graph_cache_lines(true)));
        assert_eq!(drafter_buffer_lines(&c, VOCAB as u64, 262_144).iter().find(|l| l.0.contains("wq_b")).unwrap().1, 0);
    }

    /// A rank of two: its heads' state, records and workspaces are half, its caches whole, and what it holds back covers its own
    /// model and its exchanges.
    #[test]
    fn a_rank_of_two_is_priced_by_its_share() {
        use super::super::config::tests::flash;
        let c = flash();
        let o = MemoryOptions { mtp: true, max_context: 1_048_576, prefill_rows: 2_048, ..opts() };
        let whole = memory_profile(&c, &o).unwrap();
        for rank in 0..2 {
            let s = Share::of(&c, rank, 2).unwrap();
            let p = memory_profile_for(&c, &s, 0, &o).unwrap();
            assert_eq!(p.kv_bytes_per_token(), whole.kv_bytes_per_token());
            assert_eq!(2 * p.state_bytes_per_seq(), whole.state_bytes_per_seq());
            assert_eq!(2 * p.window_record_bytes_per_row(), whole.window_record_bytes_per_row());
            assert_eq!(sum(&prefix_snapshot_lines_of(&c, &s)), p.state_bytes_per_seq());
            assert_eq!(2 * attn_workspace_bytes_of(&c.dsa, s.attn_heads().len(), 128), attn_workspace_bytes(&c.dsa, 128));
            assert!(p.scratch_bytes() < whole.scratch_bytes());
            assert!(scratch_row_allowance(&c, &s) < scratch_row_allowance(&c, &Share::whole(&c)));
            let staged = memory_profile_for(&c, &s, 128 << 20, &o).unwrap();
            assert_eq!(staged.scratch_bytes() - p.scratch_bytes(), 128 << 20);
            assert_eq!(boot_reserve(&c, &s, &p), p.engine_reserve_bytes());
        }
    }

    /// What a rank holds whatever its calls' rows, by hand: 37 banks of 256 experts, each expert's two linears with their 1,536 +
    /// 7,168 signs and an address; 1,280 pairs padded to 16 rows an expert; the logits of 64 of a call's 128 rows.
    #[test]
    fn a_ranks_fixed_buffers_by_hand() {
        use super::super::config::tests::flash;
        let c = flash();
        let o = MemoryOptions { mtp: true, ..opts() };
        assert_eq!(o.window_rows, 64);
        for rank in 0..2 {
            let s = Share::of(&c, rank, 2).unwrap();
            let lines = fixed_buffer_lines_of(&c, &s, &o);
            let line = |name: &str| lines.iter().find(|l| l.0 == name).unwrap().1;
            assert_eq!(line("expert banks"), 37 * 2 * 256 * (8 + 8_704 * 2));
            let rows = 1_280 + 15 * 256;
            assert!(
                line("decode expert scratch") > rows * 8_704 * 2 && line("decode expert scratch") < rows * 8_704 * 2 + (1 << 20)
            );
            assert_eq!(line("logits past the window's rows"), 64 * 262_144 * 4);
            assert_eq!(sum(&lines) >> 20, 463);
            // without the drafter, one bank fewer
            let bare = fixed_buffer_lines_of(&c, &s, &MemoryOptions { mtp: false, ..o });
            assert_eq!(sum(&lines) - sum(&bare), 2 * 256 * (8 + 8_704 * 2));
        }
    }

    /// The reserve: Nano's is the blanket at every window, as its profile was qualified; Flash's follows its model and covers the
    /// scratch, the records and the full graph caches at every window.
    #[test]
    fn the_reserve_covers_what_flash_allocates_and_leaves_nano_s() {
        use super::super::config::tests::flash;
        assert_eq!(call_row_bytes(&real(), &Share::whole(&real())), NANO_CALL_ROW_BYTES);
        assert_eq!(scratch_row_allowance(&real(), &Share::whole(&real())), SCRATCH_ROW_ALLOWANCE);
        let mut last = 0;
        for max_context in [262_144, 524_288, 1_048_576] {
            let o = MemoryOptions { mtp: true, max_context, prefill_rows: 2_048, ..opts() };
            let of = |c: &NemoChonkConfig| {
                let (p, s) = (memory_profile(c, &o).unwrap(), Share::whole(c));
                (boot_reserve(c, &s, &p), p.scratch_bytes() + p.window_record_bytes())
            };
            assert_eq!(of(&real()).0, ACTIVATION_RESERVE);
            let (held, modelled) = of(&flash());
            eprintln!("flash reserve at {max_context}: {held} B ({modelled} B modelled)");
            assert!(held >= modelled && held >= ACTIVATION_RESERVE && held >= last);
            last = held;
        }
    }
}
