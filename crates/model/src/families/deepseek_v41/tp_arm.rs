//! The TP-exact combine arms of the DeepSeek-V4.1-Flash model step (`families::deepseek_v41::tp`'s seam, filled): the two
//! places a rank of a tensor-parallel group combines its half of a block's output with its peer's, mirroring the VERIFIED
//! nemotron arms (`families::nemotron_h_omni::tp_arm`, `docs/NEMOTRON_TP.md` section 3).
//!
//! **The one rule, unchanged.** Every output element is computed by exactly ONE rank with the same instruction sequence the
//! single-node engine runs — this rank's experts' `y` segments, this rank's heads' attention-output columns — and the peer's
//! elements arrive whole, never re-computed and never re-rounded, so the combined buffer is the single-node one BYTE for
//! byte and every kernel downstream of a combine (`gb_dsv4_moe_scatter`, `MlaDsv4::o_proj`, the head, the mHC sites) runs
//! replicated and identically on every rank. The design is the nemotron `moe_pair_gather`'s (its lane-S MoE-y form), not its
//! `-0.0`-fill-and-sum form, for a reason the buffers force: both of this family's combine buffers are **f16** (`y` is the
//! EXL3 gemv's operand type, the attention output `o` is the sink kernel's), and the group's collective is f32
//! (`TpComm::allgather_sum_f32`). A sum over f16 halves would need a widen-and-narrow round trip no kernel of this tree
//! makes; a byte exchange of the two disjoint halves needs no arithmetic at all, which is the stronger form of the same
//! invariant — there is no `+0.0` anywhere to flip a `-0.0`. The `-0.0` fill discipline is the f32 arms' (`tp`'s loopback
//! test pins it); these arms pin the byte form.
//!
//! * **The MoE y combine** ([`TpArms::y_gather`]): the router is replicated (identical picks, identical grouping), so the
//!   packed slot axis is the single-node one and a rank's owned experts own a CONTIGUOUS range of it. One `swap_bytes` of
//!   the rank's slot range against the peer's mirror range, in place: `y` is the whole buffer, and the unchanged scatter
//!   adds the shared expert (replicated, the nemotron rule: computed on every rank, added once by the scatter each rank
//!   runs) exactly as on one node.
//! * **The MLA o combine** ([`TpArms::o_gather`]): each rank's `forward_slot_to_o` leaves its `q_heads` heads' attention
//!   output compact at the start of the scratch `o`; the arm swaps the two compacts and places both halves at their global
//!   column ranges of a full-width staging buffer (one row copy a row, `plane_write_dev`), and `MlaDsv4::o_proj` — the
//!   unchanged `wo_a`+`wo_b` over every head's columns, replicated weights — runs on the result. The latent KV plane is
//!   written identically by both ranks before any of this and carries no collective.
//!
//! Both arms are TWO-RANK for now (`TpComm::swap_bytes` is a pairwise exchange): a wider group is refused by name at
//! [`Dsv41Model::enable_tp`], the seam a later lane widens (a strided place kernel makes the o combine rank-count-free;
//! the y combine chains one swap a neighbour).
//!
//! Nothing here runs on a single rank: the model holds `tp: None` and every op is the single-node engine's, unchanged.

use super::tp::{ShardTable, TpComm};
use crate::error::ModelError;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::{CudaError, DevBuf, Stream};
use std::ops::Range;
use std::sync::Arc;

/// Max rows handled by the decode-path K-split / strip-split TP buffers (`1..=16`, covering all decode + MTP verify windows).
pub const SPLIT_DECODE_MAX_ROWS: usize = 16;

/// Whether prefill (`rows > 16`) rounds `olora_gather` (`32 -> 16 MiB`) and `moe_part` (`40 -> 20 MiB`) to
/// per-row-scaled FP8 E4M3 for the RoCE link (default OFF; opt-in via `REXL3_DSV41_TP_PREFILL_FP8=1`). The exact f16
/// exchange sends twice the bytes, but beside the GPU's work: `wo_a`/`wo_b` of the other half of the rows
/// ([`TpArms::olora_pipe_swap`]) and the shared expert ([`TpArms::moe_fast_reduced_overlap`]).
pub fn prefill_fp8_on() -> bool {
    std::env::var("REXL3_DSV41_TP_PREFILL_FP8").ok().as_deref() == Some("1")
}

/// The longest single swap: the transport's largest step site (`tp_boot::ROCE_SITES`).
const MAX_SWAP: usize = 24 << 20;

/// Swaps `bytes` of `own` and `peer`, each from its byte `at`, in steps of at most [`MAX_SWAP`], and counts them.
fn swap_in_steps(
    comm: &dyn TpComm,
    own: &DevBuf,
    peer: &mut DevBuf,
    (own_at, peer_at): (usize, usize),
    bytes: usize,
    (exchanged_bytes, exchanges): (&mut u64, &mut u64),
    st: &Stream,
) -> Result<(), CudaError> {
    let mut off = 0usize;
    while off < bytes {
        let step = (bytes - off).min(MAX_SWAP);
        comm.swap_bytes(own, own_at + off, step, peer, peer_at + off, step, st)?;
        *exchanged_bytes += step as u64;
        *exchanges += 1;
        off += step;
    }
    Ok(())
}

/// Which of the prefill's two sites an exchange uses ("Prefill exchanges in place").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefillSite {
    First,
    Second,
}

/// Prefill exchanges in place. Over RoCE the producing kernel writes this rank's bytes into the transport's registered memory and the
/// consuming kernel reads the peer's there, so the exchange itself is one block that publishes and waits. The staged form copies on both
/// sides while the link runs, and beside compute that slows both (`docs/ROCE_GATHER.md`, section 5).
///
/// Two sites, because a site's halves are reused (`docs/ROCE_GATHER.md`, "Slot reuse"): exchange `n` of a site may be written only after
/// this rank's wait of exchange `n - 1` there, and published only after its reads of `n - 1`. The first half's `olora` has a site of its
/// own; the second half's, written while the first is on the link, shares the other with the routed experts' partial sums, which
/// follow it on the main stream.
struct InPlace {
    sent: Reserved,
    /// `[rank 0's, rank 1's]`
    halves: [DevBuf; 2],
}

/// The exchange an [`InPlace`] reserved: `bytes` a rank at `site`.
#[derive(Clone, Copy, Debug)]
struct Reserved {
    site: usize,
    bytes: usize,
}

impl InPlace {
    /// Reserves the next exchange of `bytes` a rank at `site`; `None`: use the staged swap (no RoCE, in-place exchanges switched off
    /// (`REXL3_ROCE_ZERO_COPY=0`), a size the policy sends elsewhere, too small for the bulk path or larger than the site). Both ranks
    /// decide alike: every input is in the boot gate ([`super::tp_boot::transport_fact`]).
    fn reserve(comm: &dyn TpComm, site: PrefillSite, bytes: usize) -> Option<InPlace> {
        use crate::families::nemotron_h_omni::tp_roce::SiteUser;
        let rt = comm.roce_tp()?;
        let roce = rt.roce();
        if !rt.zero_copy() || bytes < roce.config().bulk_min || !rt.policy().uses(bytes) {
            return None;
        }
        let user = match site {
            PrefillSite::First => SiteUser::PrefillGather,
            PrefillSite::Second => SiteUser::PartSwap,
        };
        let id = *super::tp_boot::roce_site_plan().ids()[user as usize].first()?;
        if bytes > *roce.site_caps().get(id)? {
            return None;
        }
        Some(InPlace { sent: Reserved { site: id, bytes }, halves: roce.next_halves(id)? })
    }
}

impl Reserved {
    /// Sends this rank's half and waits for the peer's, on `st`.
    fn publish(self, comm: &dyn TpComm, st: &Stream) -> Result<(), CudaError> {
        let rt = comm.roce_tp().ok_or(CudaError(1))?;
        rt.roce().exchange(self.site, None, None, self.bytes, self.bytes, 0, gb_cuda::roce::Mode::None, st)
    }
}

/// Whether decode compresses `wo_b` and `moe_part` swaps to per-row-scaled FP8 E4M3 across the RoCE link
/// (default OFF: exact f16 keeps byte-identical greedy determinism and full spec acceptance; opt-in via
/// `REXL3_DSV41_TP_DECODE_FP8=1`).
pub fn decode_fp8_on() -> bool {
    std::env::var("REXL3_DSV41_TP_DECODE_FP8").ok().as_deref() == Some("1")
}

/// Whether TP2 decode exchange uses compact f16 partial swap + symmetric add: uniform across `rows = 1..=SPLIT_DECODE_MAX_ROWS`
/// so serial decode (`rows == 1`) and speculative verify (`rows >= 2`) round identically at every layer.
pub fn decode_f16_exchange_on(rows: usize) -> bool {
    (1..=SPLIT_DECODE_MAX_ROWS).contains(&rows)
}

/// Whether TP2 decode exchange uses opt-in per-row FP8 E4M3 swap: uniform across `rows = 1..=SPLIT_DECODE_MAX_ROWS`
/// so serial and drafted steps share the exact same exchange precision when enabled.
pub fn decode_e4m3_exchange_on(rows: usize, decode_fp8: bool) -> bool {
    decode_fp8 && (1..=SPLIT_DECODE_MAX_ROWS).contains(&rows)
}

/// Bitflags controlling DeepSeek-V4.1 TP2 weight/communication splits (`REXL3_DSV41_TP_SPLIT`).
pub const SPLIT_WOB: u8 = 1;
pub const SPLIT_SHARED: u8 = 2;
pub const SPLIT_MOE_PART: u8 = 4;
pub const SPLIT_LM: u8 = 8;
pub const DEFAULT_TP_SPLIT: u8 = SPLIT_WOB | SPLIT_SHARED | SPLIT_MOE_PART | SPLIT_LM;

pub fn tp_split_from_env() -> u8 {
    let Ok(val) = std::env::var("REXL3_DSV41_TP_SPLIT") else {
        return DEFAULT_TP_SPLIT;
    };
    let t = val.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("none") || t == "0" || t.eq_ignore_ascii_case("off") {
        return 0;
    }
    let mut bits = 0u8;
    for part in t.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        bits |= match part {
            "all" | "on" | "1" => DEFAULT_TP_SPLIT,
            "wo_b" | "wob" => SPLIT_WOB,
            "shared" | "sh" => SPLIT_SHARED | SPLIT_MOE_PART,
            "moe_part" | "part" => SPLIT_MOE_PART,
            "lm" | "lm_head" => SPLIT_LM,
            _ => 0,
        };
    }
    bits
}

/// The combine arms of one rank of a group, and their staging: the full-width attention-output buffer
/// `[rows_cap, heads * head_dim]` f16 and the peer's compact half `[rows_cap, o_row_range().len()]` f16 the swap receives
/// into. Allocated once at [`super::model::Dsv41Model::enable_tp`] for the model's widest step, so no forward allocates.
pub struct TpArms {
    comm: Arc<dyn TpComm>,
    table: ShardTable,
    split_bits: u8,
    /// `[rows_cap][heads * head_dim]` f16: the combined attention output every rank's `o_proj` reads.
    o_full: DevBuf,
    /// `[rows_cap][local heads * head_dim]` f16: the peer's compact half, the swap's receive buffer.
    o_peer: DevBuf,
    /// `[rows_cap * topk][hidden]` f16: the peer's packed routed-expert output buffer for legacy `moe_experts_resident_tp`.
    y_peer: DevBuf,
    /// Persistent decode-only buffers for K-split `wo_b` (up to `sk_local = 4` splits x 16 rows x 5120 f32).
    wo_z: DevBuf,
    wo_sum: DevBuf,
    wo_own_f16: DevBuf,
    wo_peer_f16: DevBuf,
    wo_ws: DevBuf,
    /// Persistent decode-only buffers for sharded `shared_experts` (`w1/w3` N-strips + `w2` K-split partials).
    sh_z: DevBuf,
    sh_sum: DevBuf,
    sh_out_f32: DevBuf,
    sh_ws: DevBuf,
    /// Persistent small buffers for vocab-sharded `lm_head` top-K candidate swap (`[32 * 256 * 8]` = 64 KiB).
    topk_own: DevBuf,
    topk_peer: DevBuf,
    /// Dedicated staging buffer for packed prefill FP8 E4M3 collectives (`rows_cap * (HIDDEN + 4)` = ~20 MiB).
    fp8_own: DevBuf,
    /// Decode-only staging buffers for N-sharded `engram.wkv` (`16 * 12800 * 2` = 400 KiB each).
    engram_own: DevBuf,
    engram_peer: DevBuf,
    /// The `olora` halves in flight in the transport's memory, by slot (empty: staged in `o_peer`).
    olora_pipe: [Option<InPlace>; 2],
    /// Whether `event=dsv41_prefill_exchange` has named the form of this rank's prefill exchanges.
    pipe_logged: bool,
    /// Exchanges made in place ([`InPlace`]).
    pub in_place: u64,
    /// Bytes this rank put through the collective, and how many exchanges it issued (the boot log's `event=dsv41_tp`).
    pub exchanged_bytes: u64,
    pub exchanges: u64,
}

/// Whether the ranks share a prefill chunk's index selection (`REXL3_DSV41_SPLIT_SELECT=0`: each computes all of it). Compared at the
/// Hello like [`split_swap_on`].
pub(super) fn split_select_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("REXL3_DSV41_SPLIT_SELECT").map_or(true, |v| v.trim() != "0"))
}

/// Whether a prefill chunk's routed-expert outputs cross the wire as split swaps (`REXL3_DSV41_SPLIT_SWAP=0`: the whole array). The
/// two forms are different exchanges, so the ranks compare the setting at the Hello ([`super::tp_runtime::Dsv41Facts`]).
pub(super) fn split_swap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("REXL3_DSV41_SPLIT_SWAP").map_or(true, |v| v.trim() != "0"))
}

impl TpArms {
    /// The arms of `comm`'s rank over `table`, with staging for steps of up to `rows_cap` rows. Fails closed when the
    /// collective cannot exchange bytes (the arms' whole contract) — never at the first forward.
    pub fn new(comm: Arc<dyn TpComm>, table: ShardTable, rows_cap: usize, o_rows_total: usize) -> Result<Self, ModelError> {
        if !comm.supports_swap() {
            return Err(ModelError::Config(
                "deepseek_v41: the group's collective cannot exchange bytes, which the tensor-parallel combine arms need \
                 (an NCCL group or the in-process loopback; REXL3_TP_COMM=none boots no shards)"
                    .into(),
            ));
        }
        let split_bits = tp_split_from_env();
        let h = super::tp::splits::HIDDEN;
        // `zeroed_view`, not `zeroed`: the full-width staging buffer is cut into per-step subviews at every `o_gather`
        // (`subview` works only on a view into a block — the device-gated arm test caught this: the first gather panicked
        // with "subview of a buffer that is not a view into a block"). The same one `cudaMalloc` and the same memset.
        let mk = |bytes: usize| DevBuf::zeroed_view(bytes.max(1)).map_err(|e| ModelError::Config(format!("the TP staging: {e}")));
        // the widest user of either staging buffer: a step's `o_rows_total` values, the routed experts' f16 partial sums, or half the head's
        // logits ([`Self::lm_head_gather_full`])
        let head = rows_cap.min(super::model::HEAD_ROWS) * super::tp::splits::VOCAB;
        let staging = |row: usize| (rows_cap * row.max(h) * 2).max(head);
        let y_peer_bytes = if split_bits & SPLIT_MOE_PART != 0 { 1 } else { rows_cap * 12 * h * 2 };
        let dec_row_f32 = SPLIT_DECODE_MAX_ROWS * h * 4;
        let dec_row_f16 = SPLIT_DECODE_MAX_ROWS * h * 2;
        Ok(Self {
            comm,
            table,
            split_bits,
            o_full: mk(staging(o_rows_total))?,
            o_peer: mk(staging(o_rows_total / 2))?,
            y_peer: mk(y_peer_bytes)?,
            wo_z: mk(4 * dec_row_f32)?,
            wo_sum: mk(dec_row_f32)?,
            wo_own_f16: mk(dec_row_f16)?,
            wo_peer_f16: mk(dec_row_f16)?,
            wo_ws: mk(4 << 20)?,
            sh_z: mk(4 * dec_row_f32)?,
            sh_sum: mk(dec_row_f32)?,
            sh_out_f32: mk(dec_row_f32)?,
            sh_ws: mk(4 << 20)?,
            topk_own: mk(32 * 256 * 8)?,
            topk_peer: mk(32 * 256 * 8)?,
            fp8_own: mk(rows_cap * (h + 4))?,
            engram_own: mk(SPLIT_DECODE_MAX_ROWS * (5 * h / 2) * 2)?,
            engram_peer: mk(SPLIT_DECODE_MAX_ROWS * (5 * h / 2) * 2)?,
            olora_pipe: [None, None],
            pipe_logged: false,
            in_place: 0,
            exchanged_bytes: 0,
            exchanges: 0,
        })
    }

    pub fn split_bits(&self) -> u8 {
        self.split_bits
    }

    pub fn comm(&self) -> &Arc<dyn TpComm> {
        &self.comm
    }

    pub fn use_wob_split(&self, rows: usize, prefill: bool, wo_b: Option<&Exl3Weights>, o_groups: usize, o_lora: usize) -> bool {
        if prefill || rows == 0 || rows > SPLIT_DECODE_MAX_ROWS || (self.split_bits & SPLIT_WOB) == 0 {
            return false;
        }
        let Some(w) = wo_b else { return false };
        if w.k2 % 2 != 0 || w.n > super::tp::splits::HIDDEN {
            return false;
        }
        let Ok((sk, _)) = w.plan() else { return false };
        if sk == 0 || sk % 2 != 0 || sk / 2 > 4 {
            return false;
        }
        let r = self.table.topo.rank;
        let per = sk / 2;
        let (g0, g_local) = self.table.o_group_range(o_groups);
        w.split_k_range(r * per, (r + 1) * per).ok() == Some((g0 * o_lora, (g0 + g_local) * o_lora))
    }

    pub fn use_shared_split(
        &self,
        rows: usize,
        prefill: bool,
        w1: Option<&Exl3Weights>,
        w3: Option<&Exl3Weights>,
        w2: Option<&Exl3Weights>,
    ) -> bool {
        if prefill
            || rows == 0
            || rows > SPLIT_DECODE_MAX_ROWS
            || (self.split_bits & SPLIT_SHARED) == 0
            || (self.split_bits & SPLIT_MOE_PART) == 0
        {
            return false;
        }
        let (Some(w1), Some(w3), Some(w2)) = (w1, w3, w2) else { return false };
        if w1.k2 % 2 != 0 || w3.k2 % 2 != 0 || w2.k2 % 2 != 0 || w2.has_bias() {
            return false;
        }
        if w1.n != w3.n || w1.n != w2.k || w1.n % 256 != 0 || w2.n > super::tp::splits::HIDDEN {
            return false;
        }
        let Ok((sk, _)) = w2.plan() else { return false };
        if sk == 0 || sk % 2 != 0 || sk / 2 > 4 {
            return false;
        }
        let r = self.table.topo.rank;
        let per = sk / 2;
        let half = w1.n / 2;
        w2.split_k_range(r * per, (r + 1) * per).ok() == Some((r * half, (r + 1) * half))
    }

    pub fn use_moe_part(&self) -> bool {
        (self.split_bits & SPLIT_MOE_PART) != 0
    }

    pub fn use_lm_split(&self, w: &Exl3Weights, rows_out: usize) -> bool {
        (self.split_bits & SPLIT_LM) != 0 && rows_out > 0 && rows_out <= SPLIT_DECODE_MAX_ROWS && w.k2 % 2 == 0 && w.n % 256 == 0
    }

    /// This rank's place in the group and its split table.
    pub fn table(&self) -> &ShardTable {
        &self.table
    }

    /// The rank's compact o half of `rows` rows at `o_compact` (the scratch `o` after [`gb_cuda::dsv4_attn::MlaDsv4::forward_slot_to_o`]),
    /// placed with the peer's into rows `[row0, row0 + rows)` of the full-width staging buffer this returns a view of: the
    /// single-rank attention output, byte for byte, at the o-projection boundary. `row0` is the rows' offset in the step's
    /// buffer (0 for a single-sequence step; a multi-sequence window's rank gathers each sequence's rows as its own call,
    /// the same sizes on every rank because the batch is).
    pub fn o_gather(&mut self, o_compact: &DevBuf, row0: usize, rows: usize, st: &Stream) -> Result<DevBuf, ModelError> {
        let total = self.table.q_heads * self.table.head_dim;
        let local = self.table.o_row_range().len();
        let mine = self.table.o_row_range();
        let peers = self.peer_o_range();
        let row_bytes = local * 2;
        if o_compact.bytes() < rows * row_bytes || self.o_full.bytes() < (row0 + rows) * total * 2 {
            return Err(ModelError::Request(format!(
                "tensor parallelism: the attention output of {rows} rows needs {} B of compact and the staging holds {} B at row {row0}",
                rows * row_bytes,
                self.o_full.bytes()
            )));
        }
        // the peer's compact half, one byte exchange (no arithmetic: the bits are the peer's, exactly)
        self.comm
            .swap_bytes(o_compact, 0, rows * row_bytes, &mut self.o_peer, 0, rows * row_bytes, st)
            .map_err(|e| ModelError::Config(format!("the attention-output exchange: {e}")))?;
        let mut dst = self.o_full.subview(row0 * total * 2, rows * total * 2);
        if (local & 7) == 0 && mine.start == 0 && peers.start == local {
            gb_cuda::dsv4_moe::interleave_o_halves(o_compact, &self.o_peer, &mut dst, rows, local, st)?;
        } else if (local & 7) == 0 && peers.start == 0 && mine.start == local {
            gb_cuda::dsv4_moe::interleave_o_halves(&self.o_peer, o_compact, &mut dst, rows, local, st)?;
        } else {
            for r in 0..rows {
                let dst_row = row0 + r;
                gb_cuda::dsv4_attn::plane_write_dev(o_compact, r, &self.o_full, 1, local, dst_row * total + mine.start, st)?;
                gb_cuda::dsv4_attn::plane_write_dev(&self.o_peer, r, &self.o_full, 1, local, dst_row * total + peers.start, st)?;
            }
        }
        self.exchanged_bytes += (rows * row_bytes) as u64;
        self.exchanges += 1;
        Ok(dst)
    }

    /// Swap the index selection of a prefill chunk whose rows the ranks shared ([`gb_cuda::dsv4_attn::SelectSplit`]).
    pub fn select_swap(&mut self, sel: &DevBuf, rows: usize, row_bytes: usize, st: &Stream) -> Result<(), CudaError> {
        let rank = self.table.topo.rank;
        let (mine, theirs) = (gb_cuda::dsv4_attn::select_share(rank, rows), gb_cuda::dsv4_attn::select_share(1 - rank, rows));
        let (send, recv) = ((mine.1 - mine.0) * row_bytes, (theirs.1 - theirs.0) * row_bytes);
        // the two ranges never overlap: one buffer is both sides of the swap
        let mut dst = sel.slice(theirs.0 * row_bytes, recv);
        self.comm.swap_bytes(sel, mine.0 * row_bytes, send, &mut dst, 0, recv, st)?;
        self.exchanged_bytes += send as u64;
        self.exchanges += 1;
        Ok(())
    }

    /// Gather the rank's compact `olora` half (`[rows, groups_local * o_lora]` f16, produced by
    /// [`gb_cuda::dsv4_attn::MlaDsv4::woa_local`]) with the peer's into rows `[row0, row0 + rows)` of the full-width
    /// staging buffer (`[rows, o_groups * o_lora]` f16). Because `wo_a` reduces each 4,096-dim head group to `o_lora`
    /// (256) before the exchange, this transfers 16x fewer bytes than [`Self::o_gather`] and keeps even 2,048-row
    /// prefill chunks under `RoceTp`'s 8 MiB RDMA threshold while remaining bit-for-bit identical.
    pub fn olora_gather(
        &mut self,
        olora_compact: &DevBuf,
        row0: usize,
        rows: usize,
        o_groups: usize,
        o_lora: usize,
        st: &Stream,
    ) -> Result<DevBuf, ModelError> {
        let total = o_groups * o_lora;
        let (g0, g_local) = self.table.o_group_range(o_groups);
        let local = g_local * o_lora;
        let mine_start = g0 * o_lora;
        let peer_start = if mine_start == 0 { local } else { 0 };
        let row_bytes = local * 2;
        if olora_compact.bytes() < rows * row_bytes || self.o_full.bytes() < (row0 + rows) * total * 2 {
            return Err(ModelError::Request(format!(
                "tensor parallelism: the olora output of {rows} rows needs {} B of compact and the staging holds {} B at row {row0}",
                rows * row_bytes,
                self.o_full.bytes()
            )));
        }
        let packed_bytes = rows * local + rows * 4;
        if rows > SPLIT_DECODE_MAX_ROWS
            && prefill_fp8_on()
            && mine_start != peer_start
            && packed_bytes <= self.fp8_own.bytes()
            && packed_bytes <= self.o_peer.bytes()
        {
            gb_cuda::dsv4_moe::quant_f16_to_e4m3_row(olora_compact, &mut self.fp8_own, rows, local, st)?;
            let mut off = 0usize;
            while off < packed_bytes {
                let step = (packed_bytes - off).min(MAX_SWAP);
                self.comm
                    .swap_bytes(&self.fp8_own, off, step, &mut self.o_peer, off, step, st)
                    .map_err(|e| ModelError::Config(format!("the olora fp8 attention exchange: {e}")))?;
                self.exchanged_bytes += step as u64;
                self.exchanges += 1;
                off += step;
            }
            let mut dst = self.o_full.subview(row0 * total * 2, rows * total * 2);
            if mine_start == 0 {
                gb_cuda::dsv4_moe::dequant_interleave_e4m3_to_f16(&self.fp8_own, &self.o_peer, &mut dst, rows, local, st)?;
            } else {
                gb_cuda::dsv4_moe::dequant_interleave_e4m3_to_f16(&self.o_peer, &self.fp8_own, &mut dst, rows, local, st)?;
            }
            return Ok(dst);
        }
        let total_bytes = rows * row_bytes;
        let mut off = 0usize;
        while off < total_bytes {
            let step = (total_bytes - off).min(MAX_SWAP);
            self.comm
                .swap_bytes(olora_compact, off, step, &mut self.o_peer, off, step, st)
                .map_err(|e| ModelError::Config(format!("the olora attention exchange: {e}")))?;
            self.exchanged_bytes += step as u64;
            self.exchanges += 1;
            off += step;
        }
        let mut dst = self.o_full.subview(row0 * total * 2, rows * total * 2);
        if (local & 7) == 0 && mine_start == 0 && peer_start == local {
            gb_cuda::dsv4_moe::interleave_o_halves(olora_compact, &self.o_peer, &mut dst, rows, local, st)?;
        } else if (local & 7) == 0 && peer_start == 0 && mine_start == local {
            gb_cuda::dsv4_moe::interleave_o_halves(&self.o_peer, olora_compact, &mut dst, rows, local, st)?;
        } else {
            for r in 0..rows {
                let dst_row = row0 + r;
                gb_cuda::dsv4_attn::plane_write_dev(olora_compact, r, &self.o_full, 1, local, dst_row * total + mine_start, st)?;
                gb_cuda::dsv4_attn::plane_write_dev(&self.o_peer, r, &self.o_full, 1, local, dst_row * total + peer_start, st)?;
            }
        }
        Ok(dst)
    }

    /// Bytes of one slot of the pipelined `olora` gather as it goes over the link, and the slots' distance.
    fn olora_pipe_slot(half_rows: usize, local: usize) -> (usize, usize) {
        let bytes = if prefill_fp8_on() { half_rows * (local + 4) } else { half_rows * local * 2 };
        (bytes, (bytes + 255) & !255)
    }

    /// Whether the 2-stage pipelined prefill `olora` gather (`half_rows` rows a slot) fits: both slots in `o_peer` (and rounded, in `fp8_own`).
    pub fn can_olora_pipe(&self, half_rows: usize, o_groups: usize, o_lora: usize) -> bool {
        if half_rows == 0 {
            return false;
        }
        let total = o_groups * o_lora;
        let (g0, g_local) = self.table.o_group_range(o_groups);
        let local = g_local * o_lora;
        let mine_start = g0 * o_lora;
        let (_, stride) = Self::olora_pipe_slot(half_rows, local);
        (mine_start == 0 || mine_start == local)
            && 2 * local == total
            && (local & 7) == 0
            && (!prefill_fp8_on() || 2 * stride <= self.fp8_own.bytes())
            && 2 * stride <= self.o_peer.bytes()
            && (2 * half_rows) * total * 2 <= self.o_full.bytes()
    }

    /// Stage 1 of the pipelined `olora` gather: rounds `olora_half` (`[half_rows, local]` f16) into `fp8_own` slot `slot` (0 or 1). Nothing to
    /// do for the exact exchange, which sends `olora_half` itself.
    pub fn olora_pipe_quant(
        &mut self,
        olora_half: &DevBuf,
        half_rows: usize,
        o_groups: usize,
        o_lora: usize,
        slot: usize,
        st: &Stream,
    ) -> Result<(), ModelError> {
        if !prefill_fp8_on() {
            return Ok(());
        }
        let local = self.table.o_group_range(o_groups).1 * o_lora;
        let (bytes, stride) = Self::olora_pipe_slot(half_rows, local);
        let mut dst = self.fp8_own.subview(slot * stride, bytes);
        gb_cuda::dsv4_moe::quant_f16_to_e4m3_row(olora_half, &mut dst, half_rows, local, st)?;
        Ok(())
    }

    /// Where `wo_a` of half `slot` writes when the exchange runs in place: this rank's half of the transport's memory, until
    /// [`Self::olora_pipe_place`]. `None`: the caller's own buffer. Slot 0's exchange is issued before slot 1's is reserved.
    pub fn olora_pipe_out(&mut self, half_rows: usize, o_groups: usize, o_lora: usize, slot: usize) -> Option<DevBuf> {
        self.olora_pipe[slot] = None;
        let bytes = half_rows * self.table.o_group_range(o_groups).1 * o_lora * 2;
        let site = if slot == 0 { PrefillSite::First } else { PrefillSite::Second };
        let z = if prefill_fp8_on() { None } else { InPlace::reserve(&*self.comm, site, bytes) };
        if !std::mem::replace(&mut self.pipe_logged, true) {
            eprintln!(
                "rexl3 event=dsv41_prefill_exchange rank={} dtype={} form={} rows={} bytes={bytes}",
                self.table.topo.rank,
                if prefill_fp8_on() { "fp8" } else { "f16" },
                if z.is_some() { "in_place" } else { "staged" },
                2 * half_rows,
            );
        }
        let z = z?;
        let out = z.halves[self.table.topo.rank].subview(0, bytes);
        self.olora_pipe[slot] = Some(z);
        Some(out)
    }

    /// Stage 2 of the pipelined `olora` gather: swaps slot `slot` with the peer's into `o_peer` on `comm_st`, beside the main stream's work.
    /// `olora_half` must stay unwritten until the slot is placed ([`Self::olora_pipe_place`]).
    pub fn olora_pipe_swap(
        &mut self,
        olora_half: &DevBuf,
        half_rows: usize,
        o_groups: usize,
        o_lora: usize,
        slot: usize,
        comm_st: &Stream,
    ) -> Result<(), ModelError> {
        let local = self.table.o_group_range(o_groups).1 * o_lora;
        let (bytes, stride) = Self::olora_pipe_slot(half_rows, local);
        if let Some(z) = &self.olora_pipe[slot] {
            z.sent.publish(&*self.comm, comm_st).map_err(|e| ModelError::Config(format!("the pipelined olora exchange: {e}")))?;
            self.exchanged_bytes += z.sent.bytes as u64;
            self.exchanges += 1;
            self.in_place += 1;
            return Ok(());
        }
        let (own, own_at) = if prefill_fp8_on() { (&self.fp8_own, slot * stride) } else { (olora_half, 0) };
        let count = (&mut self.exchanged_bytes, &mut self.exchanges);
        swap_in_steps(&*self.comm, own, &mut self.o_peer, (own_at, slot * stride), bytes, count, comm_st)
            .map_err(|e| ModelError::Config(format!("the pipelined olora exchange: {e}")))
    }

    /// Stage 3 of the pipelined `olora` gather: interleaves this rank's half of slot `slot` and the peer's into `o_full[row0..row0 + half_rows]`.
    #[allow(clippy::too_many_arguments)]
    pub fn olora_pipe_place(
        &mut self,
        olora_half: &DevBuf,
        row0: usize,
        half_rows: usize,
        o_groups: usize,
        o_lora: usize,
        slot: usize,
        st: &Stream,
    ) -> Result<DevBuf, ModelError> {
        let total = o_groups * o_lora;
        let (g0, g_local) = self.table.o_group_range(o_groups);
        let local = g_local * o_lora;
        let (bytes, stride) = Self::olora_pipe_slot(half_rows, local);
        let mut dst = self.o_full.subview(row0 * total * 2, half_rows * total * 2);
        if let Some(z) = self.olora_pipe[slot].take() {
            let me = self.table.topo.rank;
            let (lo, hi) = if g0 == 0 { (me, 1 - me) } else { (1 - me, me) };
            gb_cuda::dsv4_moe::interleave_o_halves(&z.halves[lo], &z.halves[hi], &mut dst, half_rows, local, st)?;
            return Ok(dst);
        }
        let peer_v = self.o_peer.subview(slot * stride, bytes);
        if prefill_fp8_on() {
            let own_v = self.fp8_own.subview(slot * stride, bytes);
            let (lo, hi) = if g0 == 0 { (&own_v, &peer_v) } else { (&peer_v, &own_v) };
            gb_cuda::dsv4_moe::dequant_interleave_e4m3_to_f16(lo, hi, &mut dst, half_rows, local, st)?;
        } else if g0 == 0 {
            gb_cuda::dsv4_moe::interleave_o_halves(olora_half, &peer_v, &mut dst, half_rows, local, st)?;
        } else {
            gb_cuda::dsv4_moe::interleave_o_halves(&peer_v, olora_half, &mut dst, half_rows, local, st)?;
        }
        Ok(dst)
    }

    /// Swap a contiguous byte range inside `buf` (`own_off` <-> `peer_off`, non-overlapping) across the 2 TP ranks
    /// (used by prefill row-sharded DSA indexer top-k selection: 5 MiB swap on 8 layers to halve `index_score_q4_kernel`!).
    pub fn swap_subview_in_buf(
        &mut self,
        buf: &DevBuf,
        own_off: usize,
        peer_off: usize,
        bytes: usize,
        st: &Stream,
    ) -> Result<(), gb_cuda::rt::CudaError> {
        let own_v = buf.subview(own_off, bytes);
        let mut peer_v = buf.subview(peer_off, bytes);
        let mut off = 0usize;
        while off < bytes {
            let step = (bytes - off).min(MAX_SWAP);
            self.comm.swap_bytes(&own_v, off, step, &mut peer_v, off, step, st)?;
            self.exchanged_bytes += step as u64;
            self.exchanges += 1;
            off += step;
        }
        Ok(())
    }

    /// K-split EXL3 `wo_b` for decode (`rows <= 16`): each rank projects ONLY its local half of `olora_compact`
    /// (`[rows, 4096]` f16) through its half of `wo_b` (`per = sk / 2` splits -> half DRAM reads), reduces its
    /// local splits to `[rows, 5120]` f32, runs ONE `allreduce_sum_f32` (replacing `olora_gather`), and finishes
    /// `rot_out` (`sk = 1`) into `out_f16` (`s.sub_out`).
    pub fn wob_split_decode(
        &mut self,
        wo_b: &Exl3Weights,
        olora_compact: &DevBuf,
        rows: usize,
        out_f16: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let (sk, _) = wo_b.plan()?;
        let per = sk / 2;
        let r = self.table.topo.rank;
        let count = rows * wo_b.n;
        wo_b.forward_split_partials(
            r * per,
            (r + 1) * per,
            olora_compact,
            Dtype::F16,
            &mut self.wo_z,
            0,
            rows,
            &mut self.wo_ws,
            st,
        )?;
        gb_cuda::dsv4_moe::reduce_sk_f32(&self.wo_z, &mut self.wo_sum, per, count, st)?;
        if !wo_b.has_bias()
            && decode_e4m3_exchange_on(rows, decode_fp8_on())
            && rows * wo_b.n + rows * 4 <= self.fp8_own.bytes().min(self.o_peer.bytes())
        {
            // `H_16 / sqrt(128) * svh` is linear: finish locally -> pack E4M3 -> swap -> symmetric add (uniform across rows 1..=16).
            wo_b.finish_partials_sk(&self.wo_sum, 1, rows, &mut self.wo_own_f16, Dtype::F16, st)?;
            gb_cuda::dsv4_moe::quant_f16_to_e4m3_row(&self.wo_own_f16, &mut self.fp8_own, rows, wo_b.n, st)?;
            let bytes = rows * wo_b.n + rows * 4;
            self.comm
                .swap_bytes(&self.fp8_own, 0, bytes, &mut self.o_peer, 0, bytes, st)
                .map_err(|e| ModelError::Config(format!("the wo_b K-split e4m3 swap: {e}")))?;
            self.exchanged_bytes += bytes as u64;
            self.exchanges += 1;
            if r == 0 {
                gb_cuda::dsv4_moe::add_e4m3_pair_to_f16(&self.fp8_own, &self.o_peer, out_f16, rows, wo_b.n, st)?;
            } else {
                gb_cuda::dsv4_moe::add_e4m3_pair_to_f16(&self.o_peer, &self.fp8_own, out_f16, rows, wo_b.n, st)?;
            }
        } else if !wo_b.has_bias() && decode_f16_exchange_on(rows) {
            // `H_16 / sqrt(128) * svh` is linear: run `finish_partials_sk(1, F16)` locally and swap f16 across all decode rows 1..=16.
            wo_b.finish_partials_sk(&self.wo_sum, 1, rows, &mut self.wo_own_f16, Dtype::F16, st)?;
            let bytes = count * 2;
            self.comm
                .swap_bytes(&self.wo_own_f16, 0, bytes, &mut self.wo_peer_f16, 0, bytes, st)
                .map_err(|e| ModelError::Config(format!("the wo_b K-split f16 swap: {e}")))?;
            self.exchanged_bytes += bytes as u64;
            self.exchanges += 1;
            if r == 0 {
                gb_cuda::dsv4_moe::add_f16_pair(&self.wo_own_f16, &self.wo_peer_f16, out_f16, count, st)?;
            } else {
                gb_cuda::dsv4_moe::add_f16_pair(&self.wo_peer_f16, &self.wo_own_f16, out_f16, count, st)?;
            }
        } else {
            self.comm
                .allreduce_sum_f32(&mut self.wo_sum, 0, count, st)
                .map_err(|e| ModelError::Config(format!("the wo_b K-split allreduce: {e}")))?;
            self.exchanged_bytes += (count * 4) as u64;
            self.exchanges += 1;
            wo_b.finish_partials_sk(&self.wo_sum, 1, rows, out_f16, Dtype::F16, st)?;
        }
        Ok(())
    }

    /// Sharded EXL3 `shared_experts` for decode (`rows <= 16`, runs on `shared_stream`):
    /// `w1`/`w3` N-sharded (`9` strips/rank = half `inter`), `swiglu_f16` on `inter/2`,
    /// `w2` K-sharded (`per = sk / 2` splits = half `w2` reads) -> local reduce + linear `rot_out` into
    /// `self.sh_out_f32` (`[rows, 5120]` f32), which is folded into the MoE `allreduce_sum_f32` with ZERO extra collective.
    #[allow(clippy::too_many_arguments)]
    pub fn shared_split_decode(
        &mut self,
        w1: &Exl3Weights,
        w3: &Exl3Weights,
        w2: &Exl3Weights,
        hidden: &DevBuf,
        gate: &mut DevBuf,
        up: &mut DevBuf,
        act: &mut DevBuf,
        rows: usize,
        limit: f32,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let r = self.table.topo.rank;
        let half_strips = w1.n / 128 / 2;
        let half_inter = half_strips * 128;
        w1.forward_strip(
            r * half_strips,
            (r + 1) * half_strips,
            hidden,
            gate,
            rows,
            Dtype::F16,
            Dtype::F16,
            &mut self.sh_ws,
            st,
        )?;
        w3.forward_strip(r * half_strips, (r + 1) * half_strips, hidden, up, rows, Dtype::F16, Dtype::F16, &mut self.sh_ws, st)?;
        gb_cuda::dsv4_moe::swiglu_f16(gate, up, None, act, rows, half_inter, limit, st)?;
        let (sk, _) = w2.plan()?;
        let per = sk / 2;
        let count = rows * w2.n;
        w2.forward_split_partials(r * per, (r + 1) * per, act, Dtype::F16, &mut self.sh_z, 0, rows, &mut self.sh_ws, st)?;
        gb_cuda::dsv4_moe::reduce_sk_f32(&self.sh_z, &mut self.sh_sum, per, count, st)?;
        w2.finish_partials_sk(&self.sh_sum, 1, rows, &mut self.sh_out_f32, Dtype::F32, st)?;
        Ok(())
    }

    /// Reduced-exchange fast grouped MoE with optional prefill `roce_bulk_k` overlap: when `overlap_shared` is `Some`,
    /// `swap_bytes` launches on `comm_st` while `run_shared(st)` executes `shared_experts` concurrently on the main
    /// compute stream (`46` SMs compute while `2` SMs poll CX7 NIC!).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn moe_fast_reduced_overlap(
        &mut self,
        layer: usize,
        s: &mut gb_cuda::dsv4_moe::MoeScratch,
        descs: &DevBuf,
        join_shared: Option<&mut dyn FnMut(&Stream) -> Result<(), gb_cuda::rt::CudaError>>,
        mut overlap_shared: Option<(
            &Stream,
            &gb_cuda::rt::Event,
            &gb_cuda::rt::Event,
            &mut dyn FnMut(&mut DevBuf, &Stream) -> Result<(), gb_cuda::rt::CudaError>,
        )>,
        shared_split: bool,
        rows: usize,
        gemm_only: bool,
        hidden_in: &DevBuf,
        shared_f16: &mut DevBuf,
        picks: &DevBuf,
        wts: &DevBuf,
        moe_out_f32: &mut DevBuf,
        limit: f32,
        st: &Stream,
    ) -> Result<gb_cuda::dsv4_moe::MoeStats, ModelError> {
        let own_spec = self.table.trunk_expert_kernel_spec();
        let own_mask = self.table.trunk_layer_mask(layer).copied();
        let rank = self.table.topo.rank;
        let comm = &self.comm;
        let exchanged_bytes = &mut self.exchanged_bytes;
        let exchanges = &mut self.exchanges;
        let h = super::tp::splits::HIDDEN;
        let packed_e4m3 = rows * h + rows * 4;
        let use_e4m3 = ((gemm_only && !shared_split && prefill_fp8_on())
            || (!gemm_only && decode_e4m3_exchange_on(rows, decode_fp8_on())))
            && packed_e4m3 <= self.fp8_own.bytes()
            && packed_e4m3 <= self.o_peer.bytes();
        if use_e4m3 {
            let sp = shared_split.then_some(&self.sh_out_f32);
            return gb_cuda::dsv4_moe::moe_experts_resident_tp_reduced_e4m3(
                s,
                descs,
                own_spec,
                own_mask.as_ref(),
                rank,
                join_shared,
                sp,
                &mut self.fp8_own,
                &mut self.o_peer,
                |own_buf, peer_buf, total_bytes, sh_out, stream| {
                    if let Some((comm_st, ev_fork, ev_join, run_shared)) = overlap_shared.as_mut() {
                        gb_cuda::graph::fork(stream, comm_st, ev_fork)?;
                        let mut off = 0usize;
                        while off < total_bytes {
                            let step = (total_bytes - off).min(MAX_SWAP);
                            comm.swap_bytes(own_buf, off, step, peer_buf, off, step, comm_st)?;
                            *exchanged_bytes += step as u64;
                            *exchanges += 1;
                            off += step;
                        }
                        run_shared(sh_out, stream)?;
                        gb_cuda::graph::join(stream, comm_st, ev_join)?;
                    } else {
                        let mut off = 0usize;
                        while off < total_bytes {
                            let step = (total_bytes - off).min(MAX_SWAP);
                            comm.swap_bytes(own_buf, off, step, peer_buf, off, step, stream)?;
                            *exchanged_bytes += step as u64;
                            *exchanges += 1;
                            off += step;
                        }
                    }
                    Ok(())
                },
                rows,
                gemm_only,
                hidden_in,
                shared_f16,
                picks,
                wts,
                moe_out_f32,
                limit,
                st,
            )
            .map_err(ModelError::from);
        }
        let bytes_f16 = rows * h * 2;
        if let Some((comm_st, ev_fork, ev_join, run_shared)) = overlap_shared
            .as_mut()
            .filter(|_| gemm_only && !shared_split && bytes_f16 <= self.o_full.bytes().min(self.o_peer.bytes()))
        {
            // the exact exchange: the shared expert runs on the main stream while the partial sums cross the link, in place when it can
            let mut z = InPlace::reserve(&**comm, PrefillSite::Second, bytes_f16);
            let sent = z.as_ref().map(|z| z.sent);
            self.in_place += u64::from(sent.is_some());
            let (own, peer) = match &mut z {
                Some(z) => {
                    let [r0, r1] = &mut z.halves;
                    if rank == 0 {
                        (r0, r1)
                    } else {
                        (r1, r0)
                    }
                }
                None => (&mut self.o_full, &mut self.o_peer),
            };
            return gb_cuda::dsv4_moe::moe_experts_resident_tp_reduced_f16(
                s,
                descs,
                own_spec,
                own_mask.as_ref(),
                rank,
                join_shared,
                None,
                own,
                peer,
                |own_buf, peer_buf, total_bytes, sh_out, stream| {
                    gb_cuda::graph::fork(stream, comm_st, ev_fork)?;
                    let count = (&mut *exchanged_bytes, &mut *exchanges);
                    match sent {
                        Some(sent) => {
                            *count.0 += total_bytes as u64;
                            *count.1 += 1;
                            sent.publish(&**comm, comm_st)?;
                        }
                        None => swap_in_steps(&**comm, own_buf, peer_buf, (0, 0), total_bytes, count, comm_st)?,
                    }
                    run_shared(sh_out, stream)?;
                    gb_cuda::graph::join(stream, comm_st, ev_join)
                },
                rows,
                gemm_only,
                hidden_in,
                shared_f16,
                picks,
                wts,
                moe_out_f32,
                limit,
                st,
            )
            .map_err(ModelError::from);
        }
        // no room for either exchange beside the shared expert: run it now, then the plain step
        if let Some((_, _, _, run_shared)) = overlap_shared.as_mut() {
            run_shared(shared_f16, st)?;
        }
        self.moe_fast_reduced(
            layer,
            s,
            descs,
            join_shared,
            shared_split,
            rows,
            gemm_only,
            hidden_in,
            shared_f16,
            picks,
            wts,
            moe_out_f32,
            limit,
            st,
        )
    }

    /// Reduced-exchange fast grouped MoE: computes only this rank's owned experts (contiguous or interleaved),
    /// joins `shared_stream`, locally scatters owned experts into `[rows, h]`, exchanges across ranks (compact f16
    /// swap `40 MiB` in prefill -> 2x fewer bytes; f32 `allreduce_sum_f32` in decode folding `shared` partial),
    /// and finalizes `moe_out_f32` + `shared_f16` (`s.sub_out`).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn moe_fast_reduced(
        &mut self,
        layer: usize,
        s: &mut gb_cuda::dsv4_moe::MoeScratch,
        descs: &DevBuf,
        join_shared: Option<&mut dyn FnMut(&Stream) -> Result<(), gb_cuda::rt::CudaError>>,
        shared_split: bool,
        rows: usize,
        gemm_only: bool,
        hidden_in: &DevBuf,
        shared_f16: &mut DevBuf,
        picks: &DevBuf,
        wts: &DevBuf,
        moe_out_f32: &mut DevBuf,
        limit: f32,
        st: &Stream,
    ) -> Result<gb_cuda::dsv4_moe::MoeStats, ModelError> {
        let own_spec = self.table.trunk_expert_kernel_spec();
        let own_mask = self.table.trunk_layer_mask(layer).copied();
        let rank = self.table.topo.rank;
        let comm = &self.comm;
        let exchanged_bytes = &mut self.exchanged_bytes;
        let exchanges = &mut self.exchanges;
        let h = super::tp::splits::HIDDEN;
        let packed_e4m3 = rows * h + rows * 4;
        let use_e4m3 = ((gemm_only && !shared_split && prefill_fp8_on())
            || (!gemm_only && decode_e4m3_exchange_on(rows, decode_fp8_on())))
            && packed_e4m3 <= self.fp8_own.bytes()
            && packed_e4m3 <= self.o_peer.bytes();
        if use_e4m3 {
            let sp = shared_split.then_some(&self.sh_out_f32);
            return gb_cuda::dsv4_moe::moe_experts_resident_tp_reduced_e4m3(
                s,
                descs,
                own_spec,
                own_mask.as_ref(),
                rank,
                join_shared,
                sp,
                &mut self.fp8_own,
                &mut self.o_peer,
                |own_buf, peer_buf, total_bytes, _sh_out, stream| {
                    let mut off = 0usize;
                    while off < total_bytes {
                        let step = (total_bytes - off).min(MAX_SWAP);
                        comm.swap_bytes(own_buf, off, step, peer_buf, off, step, stream)?;
                        *exchanged_bytes += step as u64;
                        *exchanges += 1;
                        off += step;
                    }
                    Ok(())
                },
                rows,
                gemm_only,
                hidden_in,
                shared_f16,
                picks,
                wts,
                moe_out_f32,
                limit,
                st,
            )
            .map_err(ModelError::from);
        }
        let bytes_f16 = rows * h * 2;
        if (gemm_only || decode_f16_exchange_on(rows)) && bytes_f16 <= self.o_full.bytes() && bytes_f16 <= self.o_peer.bytes() {
            let sp = shared_split.then_some(&self.sh_out_f32);
            return gb_cuda::dsv4_moe::moe_experts_resident_tp_reduced_f16(
                s,
                descs,
                own_spec,
                own_mask.as_ref(),
                rank,
                join_shared,
                sp,
                &mut self.o_full,
                &mut self.o_peer,
                |own_buf, peer_buf, total_bytes, _sh_out, stream| {
                    let mut off = 0usize;
                    while off < total_bytes {
                        let step = (total_bytes - off).min(MAX_SWAP);
                        comm.swap_bytes(own_buf, off, step, peer_buf, off, step, stream)?;
                        *exchanged_bytes += step as u64;
                        *exchanges += 1;
                        off += step;
                    }
                    Ok(())
                },
                rows,
                gemm_only,
                hidden_in,
                shared_f16,
                picks,
                wts,
                moe_out_f32,
                limit,
                st,
            )
            .map_err(ModelError::from);
        }
        let sp = shared_split.then_some(&self.sh_out_f32);
        gb_cuda::dsv4_moe::moe_experts_resident_tp_reduced(
            s,
            descs,
            own_spec,
            own_mask.as_ref(),
            join_shared,
            sp,
            |buf, elems, stream| {
                const MAX_SUM_ELEMS: usize = (8 << 20) / 4; // 8 MiB RoCE sum cap
                let mut off_elems = 0usize;
                while off_elems < elems {
                    let step = (elems - off_elems).min(MAX_SUM_ELEMS);
                    comm.allreduce_sum_f32(buf, off_elems * 4, step, stream)?;
                    *exchanged_bytes += (step * 4) as u64;
                    *exchanges += 1;
                    off_elems += step;
                }
                Ok(())
            },
            rows,
            gemm_only,
            hidden_in,
            shared_f16,
            picks,
            wts,
            moe_out_f32,
            limit,
            st,
        )
        .map_err(ModelError::from)
    }

    /// Decode-only N-sharded `engram.wkv` (`[25600, 6144]` FP8): each rank projects half the output rows (`12800`),
    /// swaps `[rows, 12800]` bf16 (`<= 400 KiB`), and interleaves into `engram_kv` (`[rows, 25600]` bf16).
    pub fn engram_wkv_split_decode(
        &mut self,
        wkv: &gb_cuda::fp8_linear::Fp8Weights,
        engram_in: &DevBuf,
        engram_kv: &mut DevBuf,
        rows: usize,
        st: &Stream,
    ) -> Result<bool, ModelError> {
        let (n, _) = wkv.shape();
        if rows == 0 || rows > SPLIT_DECODE_MAX_ROWS || n % 64 != 0 {
            return Ok(false);
        }
        let half = n / 2;
        let bytes = rows * half * 2;
        if bytes > self.engram_own.bytes() || bytes > self.engram_peer.bytes() || engram_kv.bytes() < bytes * 2 {
            return Ok(false);
        }
        let r = self.table.topo.rank;
        let Some(w_half) = wkv.row_slice(r * half, half) else {
            return Ok(false);
        };
        w_half
            .forward(engram_in, &mut self.engram_own, rows, Dtype::BF16, st)
            .map_err(|e| ModelError::Config(format!("the split engram wkv forward: {e}")))?;
        self.comm
            .swap_bytes(&self.engram_own, 0, bytes, &mut self.engram_peer, 0, bytes, st)
            .map_err(|e| ModelError::Config(format!("the split engram wkv swap: {e}")))?;
        self.exchanged_bytes += bytes as u64;
        self.exchanges += 1;
        if r == 0 {
            gb_cuda::dsv4_moe::interleave_o_halves(&self.engram_own, &self.engram_peer, engram_kv, rows, half, st)?;
        } else {
            gb_cuda::dsv4_moe::interleave_o_halves(&self.engram_peer, &self.engram_own, engram_kv, rows, half, st)?;
        }
        Ok(true)
    }

    /// Vocab-sharded `lm_head`: computes ONLY this rank's `vocab/2` columns (`505` strips) into `head_out[0..rows*half_vocab]` f16.
    pub fn lm_head_split(
        &mut self,
        w: &Exl3Weights,
        x: &DevBuf,
        head_out: &mut DevBuf,
        rows_out: usize,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let r = self.table.topo.rank;
        let half_strips = w.n / 128 / 2;
        let half_vocab = half_strips * 128;
        let mut yv = head_out.subview(0, rows_out * half_vocab * 2);
        w.forward_strip(r * half_strips, (r + 1) * half_strips, x, &mut yv, rows_out, Dtype::F16, Dtype::F16, ws, st)?;
        Ok(())
    }

    /// Materialize full `[rows, vocab]` f16 logits in `head_out` from the local `[rows, half_vocab]` half
    /// (used only by rare full-logit readers `head_row` / `head_rows`; decode `candidates_of` uses [`Self::topk_swap`]). A collective:
    /// the peer has to run it too, for the same rows.
    pub fn lm_head_gather_full(
        &mut self,
        head_out: &mut DevBuf,
        rows: usize,
        half_vocab: usize,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let r = self.table.topo.rank;
        let bytes = rows * half_vocab * 2;
        if self.o_peer.bytes() < bytes || self.o_full.bytes() < bytes {
            return Err(ModelError::Config(format!(
                "lm_head_gather_full: need {bytes} B staging, have o_peer={} o_full={}",
                self.o_peer.bytes(),
                self.o_full.bytes()
            )));
        }
        // Copy local half into `o_full[0..bytes]` so `head_out` can be safely overwritten by `interleave_o_halves`!
        let local_src = head_out.subview(0, bytes);
        self.o_full.copy_from_at(0, &local_src, 0, bytes, st)?;
        const MAX_SWAP: usize = 8 << 20;
        let mut off = 0usize;
        while off < bytes {
            let step = (bytes - off).min(MAX_SWAP);
            self.comm
                .swap_bytes(&self.o_full, off, step, &mut self.o_peer, off, step, st)
                .map_err(|e| ModelError::Config(format!("lm_head logits exchange: {e}")))?;
            self.exchanged_bytes += step as u64;
            self.exchanges += 1;
            off += step;
        }
        let mut dst = head_out.subview(0, bytes * 2);
        if r == 0 {
            gb_cuda::dsv4_moe::interleave_o_halves(&self.o_full, &self.o_peer, &mut dst, rows, half_vocab, st)?;
        } else {
            gb_cuda::dsv4_moe::interleave_o_halves(&self.o_peer, &self.o_full, &mut dst, rows, half_vocab, st)?;
        }
        Ok(())
    }

    /// Pack local `(topk_ids, topk_vals)` (`n = rows * count` each) into `topk_own`, swap with peer into `topk_peer` (~2 KiB, ~5 us),
    /// and return `(&topk_own, &topk_peer)` ready for async D2H and exact global top-K merge on CPU.
    pub fn topk_swap(
        &mut self,
        topk_ids: &DevBuf,
        topk_vals: &DevBuf,
        n: usize,
        st: &Stream,
    ) -> Result<(&DevBuf, &DevBuf), ModelError> {
        let half_b = n * 4;
        let total_b = half_b * 2;
        if total_b > self.topk_own.bytes() {
            return Err(ModelError::Request(format!("topk_swap: {total_b} B exceeds buffer {}", self.topk_own.bytes())));
        }
        self.topk_own.copy_from_at(0, topk_ids, 0, half_b, st)?;
        self.topk_own.copy_from_at(half_b, topk_vals, 0, half_b, st)?;
        self.comm
            .swap_bytes(&self.topk_own, 0, total_b, &mut self.topk_peer, 0, total_b, st)
            .map_err(|e| ModelError::Config(format!("lm_head topk exchange: {e}")))?;
        self.exchanged_bytes += total_b as u64;
        self.exchanges += 1;
        Ok((&self.topk_own, &self.topk_peer))
    }

    /// Fast grouped MoE for a layer whose owned experts (`table.trunk_expert_range()`) are all resident in `descs`:
    /// zero host stream syncs, 5 compute launches + 1 fixed-size `slots * h * 2` byte swap into `y_peer` + 1 scatter launch.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn moe_fast(
        &mut self,
        s: &mut gb_cuda::dsv4_moe::MoeScratch,
        descs: &DevBuf,
        join_shared: Option<&mut dyn FnMut(&Stream) -> Result<(), gb_cuda::rt::CudaError>>,
        rows: usize,
        gemm_only: bool,
        hidden_in: &DevBuf,
        shared_f16: &mut DevBuf,
        picks: &DevBuf,
        wts: &DevBuf,
        moe_out_f32: &mut DevBuf,
        limit: f32,
        st: &Stream,
    ) -> Result<gb_cuda::dsv4_moe::MoeStats, ModelError> {
        let own_range = self.table.trunk_expert_range();
        let own = own_range.clone();
        let row_bytes = s.hidden() * 2;
        let comm = &self.comm;
        let exchanged_bytes = &mut self.exchanged_bytes;
        let exchanges = &mut self.exchanges;
        let y_peer = &mut self.y_peer;
        let mut join_opt = join_shared;
        gb_cuda::dsv4_moe::moe_experts_resident_tp(
            s,
            descs,
            own_range,
            |y, yp, offsets, bytes, stream| {
                const MAX_SWAP: usize = 8 << 20;
                // a prefill chunk's array: each rank sends the slots it filled, not the whole array (about half the bytes). A decode
                // step's fits one exchange and keeps the fixed-size swap its captured graphs hold
                let split = if split_swap_on() {
                    comm.roce_tp().and_then(|r| r.split_swap(y, yp, offsets, own.clone(), bytes / row_bytes, row_bytes, stream))
                } else {
                    None
                };
                if let Some(n) = split {
                    *exchanges += n? as u64;
                    *exchanged_bytes += bytes as u64;
                } else {
                    let mut off = 0usize;
                    while off < bytes {
                        let step = (bytes - off).min(MAX_SWAP);
                        comm.swap_bytes(y, off, step, yp, off, step, stream)?;
                        *exchanged_bytes += (2 * step) as u64;
                        *exchanges += 1;
                        off += step;
                    }
                }
                if let Some(j) = join_opt.as_mut() {
                    j(stream)?;
                }
                Ok(())
            },
            y_peer,
            rows,
            gemm_only,
            hidden_in,
            shared_f16,
            picks,
            wts,
            moe_out_f32,
            limit,
            st,
        )
        .map_err(ModelError::from)
    }

    /// The rank's routed-expert `y` combine: the slot range `[own.start, own.end)` of `y` (`[slots, hidden]` f16, the
    /// single-node packing) holds this rank's experts' down projections and the peer's range holds scratch garbage — one
    /// `swap_bytes` of each rank's range into the other's place, in the same buffer, and `y` is the whole buffer the
    /// unchanged scatter reads. `hidden` is the layer's hidden width; the ranges are the layout's own (`moe_experts_tp`'s
    /// hook passes what the grouping produced), and this rank's range must be the mirror of the peer's.
    pub fn y_gather(
        &mut self,
        y: &mut DevBuf,
        own: Range<usize>,
        slots: usize,
        hidden: usize,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let peers = self.peer_slot_range(slots, own.clone());
        let (send_off, send_len) = (own.start * hidden * 2, own.len() * hidden * 2);
        let (recv_off, recv_len) = (peers.start * hidden * 2, peers.len() * hidden * 2);
        if send_off + send_len > y.bytes() || recv_off + recv_len > y.bytes() {
            return Err(ModelError::Request(format!(
                "tensor parallelism: the routed-expert exchange of [{}, {}) + [{}, {}) slots does not fit the {}-slot y buffer",
                own.start,
                own.end,
                peers.start,
                peers.end,
                y.bytes() / (hidden * 2)
            )));
        }
        // the send range is a VIEW of the same buffer the receive range lands in (the two are disjoint), because the
        // collective's signature takes the send by share: same bytes, no second buffer
        let send = y.subview(send_off, send_len);
        self.comm
            .swap_bytes(&send, 0, send_len, y, recv_off, recv_len, st)
            .map_err(|e| ModelError::Config(format!("the routed-expert exchange: {e}")))?;
        self.exchanged_bytes += (send_len + recv_len) as u64;
        self.exchanges += 1;
        Ok(())
    }

    /// The peer's o-projection column range (the other half of the heads at two ranks).
    fn peer_o_range(&self) -> Range<usize> {
        let total = self.table.q_heads * self.table.head_dim;
        let mine = self.table.o_row_range();
        total - mine.end..total - mine.start
    }

    /// The peer's slot range of a `slots`-slot packing: the complement of this rank's `own`. `slots` is the PACKING's
    /// own slot count (the offsets' last entry) — never the scratch buffer's capacity, which is sized for the worst
    /// case and would have this rank wait for bytes the peer never sends. At two ranks the owned range is a prefix
    /// or a suffix of the packing (the split table's contiguous expert range makes it one), so the complement is one
    /// range; the two are disjoint and cover the packing exactly, which is what the in-place swap needs.
    fn peer_slot_range(&self, slots: usize, own: Range<usize>) -> Range<usize> {
        if own.start == 0 {
            own.end..slots
        } else {
            0..own.start
        }
    }

    /// [`Self::peer_slot_range`] over an explicit table, for the tests.
    #[cfg(test)]
    fn peer_slot_range_for_test(slots: usize, own: Range<usize>) -> Range<usize> {
        if own.start == 0 {
            own.end..slots
        } else {
            0..own.start
        }
    }
}

/// The refusals of [`super::model::Dsv41Model::enable_tp`], as one check the model and the tests share: the arms are
/// two-rank byte exchanges, so a wider group is refused by name (the plan seam still admits it — this is the model-step
/// choke, where a wider group's exchange would otherwise wait on a collective that never comes).
pub fn check_two_rank(topo: crate::families::nemotron_h_omni::tp::TpTopology) -> Result<(), ModelError> {
    if topo.ranks == 2 {
        return Ok(());
    }
    Err(ModelError::Config(format!(
        "deepseek_v41: the model step's tensor-parallel combine arms exchange bytes pairwise and are built for two ranks, \
         not {} (the plan, the load and the admission already shard to any count; a wider group needs the strided-place \
         kernel of a later lane)",
        topo.ranks
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::deepseek_v41::config::DeepseekV41Config;
    use crate::families::nemotron_h_omni::tp::TpTopology;

    fn table(rank: usize) -> ShardTable {
        let cfg = DeepseekV41Config::from_json(
            &serde_json::from_str(include_str!("../../../../../testdata/deepseek_v41/config.json")).unwrap(),
        )
        .unwrap();
        ShardTable::for_config(TpTopology { rank, ranks: 2 }, &cfg).unwrap()
    }

    /// The two ranks' o halves are adjacent and complementary — the invariant the placement writes its two destination
    /// column ranges by (each element of a full-width row is written by exactly one rank's copy).
    #[test]
    fn the_o_halves_are_adjacent_and_complementary() {
        let (t0, t1) = (table(0), table(1));
        let (a, b) = (t0.o_row_range(), t1.o_row_range());
        let total = t0.q_heads * t0.head_dim;
        assert_eq!((a.start, a.end, b.start, b.end), (0, total / 2, total / 2, total));
        assert_eq!(a.end, b.start, "rank 0's half ends where rank 1's begins");
        assert_eq!(a.len() + b.len(), total, "the two halves are the whole width");
    }

    /// The slot ranges mirror the same way: whatever this rank does not own of a packing is the peer's, and the two are
    /// disjoint (the in-place swap's source and destination must not overlap).
    #[test]
    fn the_slot_ranges_mirror_and_never_overlap() {
        for (slots, own) in [(22usize, 0..13usize), (22, 13..22), (8, 0..0), (8, 0..8), (64, 0..64)] {
            let peers = TpArms::peer_slot_range_for_test(slots, own.clone());
            assert_eq!(peers.len() + own.len(), slots, "the two ranges cover the packing");
            assert!(own.start >= peers.end || own.end <= peers.start, "disjoint at {own:?} vs {peers:?}");
        }
    }

    /// A wider group is refused by name, a two-rank group passes: the model-step choke the plan seam deliberately does
    /// not make (the split table shards to four).
    #[test]
    fn the_arms_refuse_a_wider_group_by_name() {
        assert!(check_two_rank(TpTopology { rank: 0, ranks: 2 }).is_ok());
        for ranks in [1usize, 4] {
            let e = check_two_rank(TpTopology { rank: 0, ranks }).unwrap_err().to_string();
            assert!(e.contains("two ranks") && e.contains(&ranks.to_string()), "names the count: {e}");
        }
    }
}
