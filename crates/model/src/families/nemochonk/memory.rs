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
//!   KL of 2.7e-3, so FP8 is the format to match.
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
//! * **Vision**: nothing is counted. The tower is declared and not built, so the server refuses images for this family.

use super::config::{DsaShape, NemoChonkConfig, DIM, VOCAB};
use super::mtp::MAX_DEPTH;
use crate::family::MemorySource;
use crate::kvtables::BLOCK_TOKENS;
use crate::memory::MemoryOptions;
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
    let mut lines = vec![("decode graphs", DECODE_GRAPH_CAP as u64 * WINDOW_GRAPH_BYTES)];
    if with_mtp {
        lines.push(("fused step graphs", STEP_GRAPH_CAP as u64 * STEP_GRAPH_BYTES));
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
    let chunks = (d.top_k as u64).div_ceil(ATTN_CHUNK_KEYS);
    rows.min(DSA_CALL_ROWS) * chunks * d.heads as u64 * (d.head_dim as u64 + 2) * 4
}

/// Bytes of one Gated DeltaProduct layer's state for one sequence: the fp32 state matrix and the BF16 convolution history.
pub fn gdp_state_bytes(cfg: &NemoChonkConfig) -> u64 {
    let g = &cfg.gdp;
    (g.state_elems() * 4 + (g.conv_taps - 1) * g.conv_channels() * 2) as u64
}

/// Bytes one window row records in one Gated DeltaProduct layer.
pub fn gdp_record_bytes(cfg: &NemoChonkConfig) -> u64 {
    let g = &cfg.gdp;
    let (q, k, v) = (g.heads * g.key_dim, g.heads * g.updates * g.key_dim, g.heads * g.updates * g.value_dim);
    ((q + k) * 4 + v * 2 + (g.heads + g.heads * g.updates) * 4) as u64
}

/// Bytes one window row keeps of its pre-convolution input in one Gated DeltaProduct layer, for the commit's replay.
pub fn gdp_window_input_bytes(cfg: &NemoChonkConfig) -> u64 {
    (cfg.gdp.conv_channels() * 2) as u64
}

/// What [`super::forward::Forward::enable_verify`] allocates for windows of `rows` rows, line by line.
pub fn verify_window_lines(cfg: &NemoChonkConfig, rows: u64) -> Vec<(&'static str, u64)> {
    let layers = cfg.gdp_layers() as u64;
    vec![
        ("gdp window records", layers * rows * gdp_record_bytes(cfg)),
        ("gdp window inputs", layers * rows * gdp_window_input_bytes(cfg)),
        ("commit keep counts", VERIFY_KEEP_BYTES),
    ]
}

/// The (k, n) of every EXL3 linear the drafter runs: `mtp_linear`, the head, the attention's four, the latent down and up
/// projections and the shared expert's two.
fn drafter_linear_shapes(cfg: &NemoChonkConfig, vocab: usize) -> [(usize, usize); 10] {
    let (q, kv) = (gb_cuda::nck_dsa::NQ * gb_cuda::nck_dsa::HD, gb_cuda::nck_dsa::HD);
    let m = cfg.moe;
    [
        (2 * DIM, DIM),
        (DIM, vocab),
        (DIM, q),
        (DIM, kv),
        (DIM, kv),
        (q, DIM),
        (DIM, m.latent),
        (m.latent, DIM),
        (DIM, m.hidden),
        (m.hidden, DIM),
    ]
}

/// What `mtp_device::DeviceMtp::new` allocates besides its cache pages and its block table, line by line, for a
/// head of `vocab` outputs and a window of `max_context` positions.
pub fn drafter_buffer_lines(cfg: &NemoChonkConfig, vocab: u64, max_context: u64) -> Vec<(&'static str, u64)> {
    use gb_cuda::{nck_dsa as nd, nmc_ffn as nf};
    let r = CALL_ROWS;
    let d = cfg.mtp.as_ref().map_or(cfg.dsa, |m| m.dsa);
    let m = cfg.moe;
    let (dim, q, kv, iq) = (DIM as u64, (nd::NQ * nd::HD) as u64, nd::HD as u64, (nd::IH * nd::ID) as u64);
    // input, cat (two rows), out, xq, iq_in; aq, ao; ak, av; iq; ik; iw; hidden, hidden_act; z, zn
    let bf16_values = 6 * dim + 2 * q + 2 * kv + iq + nd::ID as u64 + nd::IH as u64 + 2 * m.hidden as u64 + 2 * m.latent as u64;
    let linear_ws = drafter_linear_shapes(cfg, vocab as usize)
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
        ("drafter expert outputs", r * (nf::TOP_K * nf::LATENT) as u64 * 4),
        ("drafter linear workspace", linear_ws),
        ("drafter linear sums", r * iq * 4),
        ("drafter expert scratch", gb_cuda::nmc_moe::Scratch::bytes_for(m.experts, m.top, m.latent, m.hidden, r as usize) as u64),
        ("drafter indexer queries", r * (nd::IH * nd::ID) as u64 + r * nd::IH as u64 * 4),
        ("drafter indexer workspace", index_workspace_bytes(r, window).max(4)),
        ("drafter attention workspace", attn_workspace_bytes(&d, r).max(4)),
        ("drafter selection", r * nd::TOPK as u64 * 4 + r * 4),
        ("drafter indexer wq_b as served", iq * dim * 2),
        // the device round (`DeviceMtp::round`): x0, n2, r1, the shared expert's output, o and the head's input
        ("drafter round rows", 6 * r * dim * 2),
        // its tokens, hidden-row and last-row indices, picks and margins (a window's rows a stream), each depth's slots and positions
        ("drafter round arrays", (3 * r + 2 * (MAX_DEPTH as u64 + 1) * r + 2 * MAX_DEPTH as u64 * r) * 4),
    ]
}

/// The drafter's block table a slot: one page id a page of the window.
pub fn drafter_table_bytes_per_slot(max_context: u64) -> u64 {
    max_context.div_ceil(gb_cuda::nck_dsa::PAGE as u64) * 4
}

/// What one snapshot slot of the prefix cache's store holds on the device, line by line: every Gated DeltaProduct layer's fp32
/// state and BF16 convolution history of one sequence.
pub fn prefix_snapshot_lines(cfg: &NemoChonkConfig) -> Vec<(&'static str, u64)> {
    let (g, layers) = (&cfg.gdp, cfg.gdp_layers() as u64);
    vec![
        ("snapshot gdp states", layers * (g.state_elems() * 4) as u64),
        ("snapshot gdp conv histories", layers * ((g.conv_taps - 1) * g.conv_channels() * 2) as u64),
    ]
}

/// What a snapshot keeps on the host with the drafter: the drafter's state at a prompt's cut, the one row it has not fed (its
/// fp32 hidden row; the backend feeds every row of a prompt call but the last) and that row's token.
pub fn prefix_snapshot_host_bytes(cfg: &NemoChonkConfig, with_mtp: bool) -> u64 {
    if with_mtp && cfg.mtp.is_some() {
        (DIM * 4 + 4) as u64
    } else {
        0
    }
}

/// What one page of the prefix cache's store holds, line by line: 256 positions of every sparse-attention layer's KV rows and
/// indexer keys, in the format the paged cache keeps them, and the MTP block's with `with_mtp` (FP8, as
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
        let d = DsaShape { fp8_kv: true, fp8_index: true, ..m.dsa };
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
    (sum(&prefix_snapshot_lines(cfg)) + prefix_snapshot_host_bytes(cfg, with_mtp), sum(&prefix_page_lines(cfg, with_mtp)))
}

fn sum(lines: &[(&str, u64)]) -> u64 {
    lines.iter().map(|l| l.1).sum()
}

pub struct NemoChonkMemory<'a> {
    pub cfg: &'a NemoChonkConfig,
    pub opts: MemoryOptions,
}

impl NemoChonkMemory<'_> {
    fn drafting(&self) -> bool {
        self.opts.mtp && self.cfg.mtp.is_some()
    }
}

impl MemoryModel for NemoChonkMemory<'_> {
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
                // FP8 rows whatever params.json says (module doc)
                let d = DsaShape { fp8_kv: true, fp8_index: true, ..m.dsa };
                layout = layout.with(KvLayerClass { name: "mtp", layers: 1, planes: dsa_planes(&d) });
            }
        }
        layout
    }

    fn recurrent_layers(&self) -> u64 {
        self.cfg.gdp_layers() as u64
    }

    fn state_bytes_per_seq(&self) -> u64 {
        self.recurrent_layers() * gdp_state_bytes(self.cfg)
    }

    /// The records and the pre-convolution inputs a window row keeps (`verify_window_lines` per row).
    fn window_record_bytes_per_row(&self) -> u64 {
        self.recurrent_layers() * (gdp_record_bytes(self.cfg) + gdp_window_input_bytes(self.cfg))
    }

    fn scratch_bytes(&self, rows: u64) -> u64 {
        let attention = if self.cfg.dsa_layers() > 0 {
            index_workspace_bytes(rows, self.opts.max_context as u64) + attn_workspace_bytes(&self.cfg.dsa, rows)
        } else {
            0
        };
        let drafter =
            if self.drafting() { sum(&drafter_buffer_lines(self.cfg, VOCAB as u64, self.opts.max_context as u64)) } else { 0 };
        let graphs = sum(&graph_cache_lines(self.drafting()));
        attention
            + rows * SCRATCH_ROW_ALLOWANCE
            + self.opts.window_rows as u64 * VOCAB as u64 * 4
            + VERIFY_KEEP_BYTES
            + drafter
            + graphs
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

    fn vision(&self) -> Option<VisionMemory> {
        None
    }
}

/// The validated profile of `cfg` at `opts`. Refuses `opts.mtp` for a checkpoint with no drafter block.
pub fn memory_profile(cfg: &NemoChonkConfig, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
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
    MemoryProfile::new(&NemoChonkMemory { cfg, opts: *opts }, shape)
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
}
