//! GPU runtime model for Mistral 5 Flash (single-node TP=1 and multi-node TP=N over NCCL).
//!
//! Full tensor parallelism across GDP heads (40/R), MQA Q heads (32/R), Dense FFNs (22528/R),
//! Shared Experts (7168/R), Routed EXL3 Experts (512/R), and LM Head vocab (262144/R), plus
//! CUDA Graph decode (`rows == 1`) keyed by `(slot_id, sparse_bucket, top_k)`.

use super::config::{BlockKind, Mistral5Config};
use super::weights::{BlockWeights, GdpWeights, Mistral5Weights, MqaWeights, ShortcutMoeWeights};

pub const M5_MTP_MAX_DEPTH: usize = 3;
use crate::error::ModelError;
use gb_cuda::graph::Graph;
use gb_cuda::mistral5::{self, M5MoeScratch, M5_EXPERTS, M5_LATENT_DIM};
use gb_cuda::nccl::NcclComm;
use gb_cuda::roce::{Mode as RoceMode, RoceComm};
use gb_cuda::rt::{DevBuf, Stream};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Default)]
pub(super) struct M5Prof {
    #[allow(dead_code)]
    pub(super) steps: u64,
    pub(super) us: [u64; 24],
}
pub(super) const PROF_NAMES: [&str; 24] = [
    "embed",
    "wide_read_norm",
    "wide_write",
    "gdp_qkvg_fp8",
    "gdp_bd_bf16",
    "gdp_split",
    "gdp_conv",
    "gdp_rec",
    "gdp_wo_fp8",
    "mqa_qkvk_fp8",
    "mqa_idx_attn",
    "mqa_wo_fp8",
    "moe_down_fp8",
    "moe_exl3_all",
    "moe_up_fp8",
    "moe_lat_norm",
    "shared_w1_fp8",
    "shared_relu",
    "shared_w2_fp8",
    "dense_ffn_fp8",
    "ar_single_nccl",
    "ar_fused_nccl",
    "lm_head_fp8",
    "lm_topk_gather",
];

pub(super) fn dump_act_dir() -> Option<&'static str> {
    static DIR: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| std::env::var("REXL3_M5_DUMP_ACTS").ok().filter(|s| !s.is_empty())).as_deref()
}

pub(super) fn maybe_dump_bf16(name: &str, buf: &DevBuf, rows: usize, dim: usize, st: &Stream) {
    if rows < 64 {
        return;
    }
    let Some(dir) = dump_act_dir() else {
        return;
    };
    let _ = st.sync();
    let nbytes = rows * dim * 2;
    let mut host = vec![0u8; nbytes];
    if buf.download_range(0, &mut host).is_ok() {
        let _ = std::fs::create_dir_all(dir);
        let path = format!("{dir}/{name}.bf16");
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            use std::io::Write;
            let _ = f.write_all(&host);
        }
    }
}

pub(super) fn prof_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("REXL3_M5_PROFILE").is_some())
}

#[inline]
pub(super) fn prof_mark(prof: &mut Option<M5Prof>, st: &Stream, idx: usize, t: &mut std::time::Instant) {
    if let Some(p) = prof.as_mut() {
        let _ = st.sync();
        p.us[idx] += t.elapsed().as_micros() as u64;
        *t = std::time::Instant::now();
    }
}

/// Per-slot KV + DSA Indexer + TP-sharded GDP recurrent/conv state.
pub struct M5SlotState {
    pub active: bool,
    pub pos: usize,
    // 12 MQA layers: k_cache[max_ctx, 256], v_cache[max_ctx, 256], idx_k_cache[max_ctx, 128] (BF16)
    pub k_cache: Vec<DevBuf>,
    pub v_cache: Vec<DevBuf>,
    pub idx_k_cache: Vec<DevBuf>,
    // 40 GDP layers: conv states [ch_local, 3] BF16 + recurrent state [gdp_heads_local, 128, 192] F32
    pub q_conv: Vec<DevBuf>,
    pub k_conv: Vec<DevBuf>,
    pub v_conv: Vec<DevBuf>,
    pub gdp_state: Vec<DevBuf>,
    // Optional MTP KV cache + 3-step GDP rollback snapshots (allocated only when weights.mtp.is_some())
    pub gdp_state_snaps: Vec<Vec<DevBuf>>,
    pub q_conv_snaps: Vec<Vec<DevBuf>>,
    pub k_conv_snaps: Vec<Vec<DevBuf>>,
    pub v_conv_snaps: Vec<Vec<DevBuf>>,
    pub verify_start_pos: usize,
    pub verify_rows: usize,
    pub gdp_has_snaps: bool,
    pub mtp_k_cache: Option<DevBuf>,
    pub mtp_v_cache: Option<DevBuf>,
    pub mtp_idx_k_cache: Option<DevBuf>,
    pub mtp_h_ring: Option<DevBuf>,    // [M5_MTP_MAX_DEPTH + 1, H] BF16
    pub mtp_pending_h: Option<DevBuf>, // [M5_MTP_MAX_DEPTH + 1, H] BF16
    pub mtp_pending_count: usize,
    pub mtp_pending_pos: usize,
    pub mtp_kv_len: usize,
}

impl M5SlotState {
    pub fn new(cfg: &Mistral5Config, ranks: usize, max_ctx: usize, with_mtp: bool) -> Result<Self, ModelError> {
        let ce = |e| ModelError::Config(format!("mistral5 slot alloc: {e}"));
        let kv_bytes = max_ctx * cfg.head_dim * 2;
        let idx_bytes = max_ctx * cfg.dsa_head_dim * 2;
        let mut k_cache = Vec::with_capacity(cfg.n_mqa);
        let mut v_cache = Vec::with_capacity(cfg.n_mqa);
        let mut idx_k_cache = Vec::with_capacity(cfg.n_mqa);
        for _ in 0..cfg.n_mqa {
            k_cache.push(DevBuf::zeroed(kv_bytes).map_err(ce)?);
            v_cache.push(DevBuf::zeroed(kv_bytes).map_err(ce)?);
            idx_k_cache.push(DevBuf::zeroed(idx_bytes).map_err(ce)?);
        }

        let h_loc = cfg.gdp_n_heads / ranks;
        let q_ch = h_loc * cfg.gdp_qk_dim;
        let k_ch = h_loc * cfg.gdp_householder * cfg.gdp_qk_dim;
        let v_ch = h_loc * cfg.gdp_householder * cfg.gdp_v_dim;
        let rec_bytes = h_loc * cfg.gdp_v_dim * cfg.gdp_qk_dim * 4;
        let mut q_conv = Vec::with_capacity(cfg.n_gdp);
        let mut k_conv = Vec::with_capacity(cfg.n_gdp);
        let mut v_conv = Vec::with_capacity(cfg.n_gdp);
        let mut gdp_state = Vec::with_capacity(cfg.n_gdp);
        for _ in 0..cfg.n_gdp {
            q_conv.push(DevBuf::zeroed(q_ch * 3 * 2).map_err(ce)?);
            k_conv.push(DevBuf::zeroed(k_ch * 3 * 2).map_err(ce)?);
            v_conv.push(DevBuf::zeroed(v_ch * 3 * 2).map_err(ce)?);
            gdp_state.push(DevBuf::zeroed(rec_bytes).map_err(ce)?);
        }
        let (
            gdp_state_snaps,
            q_conv_snaps,
            k_conv_snaps,
            v_conv_snaps,
            mtp_k_cache,
            mtp_v_cache,
            mtp_idx_k_cache,
            mtp_h_ring,
            mtp_pending_h,
        ) = if with_mtp {
            let mut gs = Vec::with_capacity(M5_MTP_MAX_DEPTH);
            let mut qs = Vec::with_capacity(M5_MTP_MAX_DEPTH);
            let mut ks = Vec::with_capacity(M5_MTP_MAX_DEPTH);
            let mut vs = Vec::with_capacity(M5_MTP_MAX_DEPTH);
            for _ in 0..M5_MTP_MAX_DEPTH {
                let mut g1 = Vec::with_capacity(cfg.n_gdp);
                let mut q1 = Vec::with_capacity(cfg.n_gdp);
                let mut k1 = Vec::with_capacity(cfg.n_gdp);
                let mut v1 = Vec::with_capacity(cfg.n_gdp);
                for _ in 0..cfg.n_gdp {
                    g1.push(DevBuf::zeroed(rec_bytes).map_err(ce)?);
                    q1.push(DevBuf::zeroed(q_ch * 3 * 2).map_err(ce)?);
                    k1.push(DevBuf::zeroed(k_ch * 3 * 2).map_err(ce)?);
                    v1.push(DevBuf::zeroed(v_ch * 3 * 2).map_err(ce)?);
                }
                gs.push(g1);
                qs.push(q1);
                ks.push(k1);
                vs.push(v1);
            }
            let ring_bytes = (M5_MTP_MAX_DEPTH + 1) * cfg.dim * 2;
            (
                gs,
                qs,
                ks,
                vs,
                Some(DevBuf::zeroed(kv_bytes).map_err(ce)?),
                Some(DevBuf::zeroed(kv_bytes).map_err(ce)?),
                Some(DevBuf::zeroed(idx_bytes).map_err(ce)?),
                Some(DevBuf::zeroed(ring_bytes).map_err(ce)?),
                Some(DevBuf::zeroed(ring_bytes).map_err(ce)?),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), None, None, None, None, None)
        };
        Ok(Self {
            active: false,
            pos: 0,
            k_cache,
            v_cache,
            idx_k_cache,
            q_conv,
            k_conv,
            v_conv,
            gdp_state,
            gdp_state_snaps,
            q_conv_snaps,
            k_conv_snaps,
            v_conv_snaps,
            verify_start_pos: 0,
            verify_rows: 0,
            gdp_has_snaps: false,
            mtp_k_cache,
            mtp_v_cache,
            mtp_idx_k_cache,
            mtp_h_ring,
            mtp_pending_h,
            mtp_pending_count: 0,
            mtp_pending_pos: 0,
            mtp_kv_len: 0,
        })
    }

    pub fn reset(&mut self, st: &Stream) -> Result<(), ModelError> {
        let ce = |e| ModelError::Config(format!("mistral5 slot reset: {e}"));
        self.pos = 0;
        self.verify_start_pos = 0;
        self.verify_rows = 0;
        self.gdp_has_snaps = false;
        self.mtp_pending_count = 0;
        self.mtp_pending_pos = 0;
        self.mtp_kv_len = 0;
        for b in &mut self.q_conv {
            b.memset_async(0, st).map_err(ce)?;
        }
        for b in &mut self.k_conv {
            b.memset_async(0, st).map_err(ce)?;
        }
        for b in &mut self.v_conv {
            b.memset_async(0, st).map_err(ce)?;
        }
        for b in &mut self.gdp_state {
            b.memset_async(0, st).map_err(ce)?;
        }
        Ok(())
    }
}

/// Reusable activation buffers sized for up to `max_rows` tokens in one forward call.
pub struct M5Scratch {
    pub max_rows: usize,
    pub max_ctx: usize,
    pub tok_ids: DevBuf,    // [max_rows] i32
    pub pos_dev: DevBuf,    // [1] i32 (for CUDA Graph decode replay)
    pub streams: DevBuf,    // [max_rows, 3, 5632] BF16
    pub x_norm: DevBuf,     // [max_rows, 5632] BF16
    pub tmp_h: DevBuf,      // [max_rows, 5632] BF16
    pub reduce_f32: DevBuf, // [max_rows, 5632 + 1536] F32 (fused mixer + routed TP AllReduce)
    pub r_out: DevBuf,      // [max_rows, 5632] BF16
    pub ffn_mid: DevBuf,    // [max_rows, hidden_dim/R] BF16
    pub lat_bf16: DevBuf,   // [max_rows, 1536] BF16
    pub lat_norm: DevBuf,   // [max_rows, 1536] BF16
    pub lat_lo: DevBuf,     // [max_rows, 1536/R] BF16
    pub lat_hi: DevBuf,     // [max_rows, 1536/R] BF16
    // TP-sharded GDP scratch
    pub gdp_qkvg: DevBuf,  // [max_rows, (q+k+v+og)/R] BF16
    pub gdp_bd: DevBuf,    // [max_rows, (120+40)/R] BF16
    pub gdp_q_bf: DevBuf,  // [max_rows, q_ch/R] BF16
    pub gdp_k_bf: DevBuf,  // [max_rows, k_ch/R] BF16
    pub gdp_v_bf: DevBuf,  // [max_rows, v_ch/R] BF16
    pub gdp_q_f32: DevBuf, // [max_rows, q_ch/R] F32
    pub gdp_k_f32: DevBuf, // [max_rows, k_ch/R] F32
    pub gdp_v_f32: DevBuf, // [max_rows, v_ch/R] F32
    pub gdp_beta: DevBuf,  // [max_rows, 120/R] BF16
    pub gdp_decay: DevBuf, // [max_rows, 40/R] BF16
    pub gdp_ogate: DevBuf, // [max_rows, o_ch/R] BF16
    pub gdp_out: DevBuf,   // [max_rows, o_ch/R] BF16
    // MQA + Indexer scratch
    pub mqa_qkvk: DevBuf,   // [max_rows, (n_heads/R)*256 + 256 + 256 + 128] BF16
    pub mqa_q: DevBuf,      // [max_rows, (n_heads/R)*256] BF16
    pub mqa_k: DevBuf,      // [max_rows, 256] BF16
    pub mqa_v: DevBuf,      // [max_rows, 256] BF16
    pub mqa_out: DevBuf,    // [max_rows, (n_heads/R)*256] BF16
    pub mqa_split: DevBuf,  // [n_heads/R, 16, 258] F32 (Flash-Decoding Split-K decode scratch)
    pub idx_q_in: DevBuf,   // [max_rows, 5632] BF16
    pub idx_q: DevBuf,      // [max_rows, 1024] BF16
    pub idx_k_raw: DevBuf,  // [max_rows, 128] BF16
    pub idx_k: DevBuf,      // [max_rows, 128] BF16
    pub idx_w: DevBuf,      // [max_rows, 8] BF16
    pub idx_scores: DevBuf, // [max_rows, max_ctx] F32
    pub idx_topk: DevBuf,   // [max_rows, 2048] i32
    // MoE scratch
    pub moe: M5MoeScratch,
    // TP-sharded logits & top-k readout
    pub logits_bf16: DevBuf,       // [max_rows, vocab/R] BF16
    pub logits_f32: DevBuf,        // [max_rows, vocab/R] F32
    pub local_topk_ids: DevBuf,    // [max_rows, 64] i32
    pub local_topk_vals: DevBuf,   // [max_rows, 64] F32
    pub local_topk_packed: DevBuf, // [max_rows, 64] TopkPair (8 B each)
    pub topk_gather: DevBuf,       // [ranks, max_rows, 64] TopkPair (8 B each)
    pub topk_ids: DevBuf,          // [max_rows, 64] i32
    pub topk_vals: DevBuf,         // [max_rows, 64] F32
    // Single-row GDP verify staging buffers (for rollback snapshots on rows = 2..=4)
    pub gdp_r1_q_bf: DevBuf,
    pub gdp_r1_k_bf: DevBuf,
    pub gdp_r1_v_bf: DevBuf,
    pub gdp_r1_q_f32: DevBuf,
    pub gdp_r1_k_f32: DevBuf,
    pub gdp_r1_v_f32: DevBuf,
    pub gdp_r1_beta: DevBuf,
    pub gdp_r1_decay: DevBuf,
    pub gdp_r1_ogate: DevBuf,
    pub gdp_r1_out: DevBuf,
    // MTP scratch
    pub mtp_tok_ids: DevBuf,
    pub mtp_pos_dev: DevBuf,
    pub mtp_draft_out: DevBuf, // [max_rows] i32
    pub mtp_emb: DevBuf,       // [max_rows, H] BF16
    pub mtp_h_in: DevBuf,      // [max_rows, H] BF16
    pub mtp_e_norm: DevBuf,    // [max_rows, H] BF16
    pub mtp_h_norm: DevBuf,    // [max_rows, H] BF16
    pub mtp_cat: DevBuf,       // [max_rows, 2*H] BF16
    pub mtp_res: DevBuf,       // [max_rows, H] BF16
}

impl M5Scratch {
    pub fn new(cfg: &Mistral5Config, ranks: usize, max_rows: usize, max_ctx: usize) -> Result<Self, ModelError> {
        let ce = |e| ModelError::Config(format!("mistral5 scratch alloc: {e}"));
        let h = cfg.dim;
        let h_loc = cfg.gdp_n_heads / ranks;
        let q_ch = h_loc * cfg.gdp_qk_dim;
        let k_ch = h_loc * cfg.gdp_householder * cfg.gdp_qk_dim;
        let v_ch = h_loc * cfg.gdp_householder * cfg.gdp_v_dim;
        let o_ch = h_loc * cfg.gdp_v_dim;
        let mqa_h_loc = cfg.n_heads / ranks;
        let ffn_loc = cfg.hidden_dim / ranks;
        let vocab_loc = cfg.vocab_size / ranks;
        Ok(Self {
            max_rows,
            max_ctx,
            tok_ids: DevBuf::alloc(max_rows * 4).map_err(ce)?,
            pos_dev: DevBuf::zeroed(4).map_err(ce)?,
            streams: DevBuf::alloc(max_rows * cfg.num_residuals * h * 2).map_err(ce)?,
            x_norm: DevBuf::alloc(max_rows * h * 2).map_err(ce)?,
            tmp_h: DevBuf::alloc(max_rows * h * 2).map_err(ce)?,
            reduce_f32: DevBuf::alloc(max_rows * (h + M5_LATENT_DIM) * 4).map_err(ce)?,
            r_out: DevBuf::alloc(max_rows * h * 2).map_err(ce)?,
            ffn_mid: DevBuf::alloc(max_rows * ffn_loc * 2).map_err(ce)?,
            lat_bf16: DevBuf::alloc(max_rows * M5_LATENT_DIM * 2).map_err(ce)?,
            lat_norm: DevBuf::alloc(max_rows * M5_LATENT_DIM * 2).map_err(ce)?,
            lat_lo: DevBuf::alloc(max_rows * (M5_LATENT_DIM / ranks) * 2).map_err(ce)?,
            lat_hi: DevBuf::alloc(max_rows * (M5_LATENT_DIM / ranks) * 2).map_err(ce)?,
            gdp_qkvg: DevBuf::alloc(max_rows * (q_ch + k_ch + v_ch + o_ch) * 2).map_err(ce)?,
            gdp_bd: DevBuf::alloc(max_rows * h_loc * (cfg.gdp_householder + 1) * 2).map_err(ce)?,
            gdp_q_bf: DevBuf::alloc(max_rows * q_ch * 2).map_err(ce)?,
            gdp_k_bf: DevBuf::alloc(max_rows * k_ch * 2).map_err(ce)?,
            gdp_v_bf: DevBuf::alloc(max_rows * v_ch * 2).map_err(ce)?,
            gdp_q_f32: DevBuf::alloc(max_rows * q_ch * 4).map_err(ce)?,
            gdp_k_f32: DevBuf::alloc(max_rows * k_ch * 4).map_err(ce)?,
            gdp_v_f32: DevBuf::alloc(max_rows * v_ch * 4).map_err(ce)?,
            gdp_beta: DevBuf::alloc(max_rows * h_loc * cfg.gdp_householder * 2).map_err(ce)?,
            gdp_decay: DevBuf::alloc(max_rows * h_loc * 2).map_err(ce)?,
            gdp_ogate: DevBuf::alloc(max_rows * o_ch * 2).map_err(ce)?,
            gdp_out: DevBuf::alloc(max_rows * o_ch * 2).map_err(ce)?,
            mqa_qkvk: DevBuf::alloc(max_rows * (mqa_h_loc * cfg.head_dim + 2 * cfg.head_dim + cfg.dsa_head_dim) * 2)
                .map_err(ce)?,
            mqa_q: DevBuf::alloc(max_rows * mqa_h_loc * cfg.head_dim * 2).map_err(ce)?,
            mqa_k: DevBuf::alloc(max_rows * cfg.head_dim * 2).map_err(ce)?,
            mqa_v: DevBuf::alloc(max_rows * cfg.head_dim * 2).map_err(ce)?,
            mqa_out: DevBuf::alloc(max_rows * mqa_h_loc * cfg.head_dim * 2).map_err(ce)?,
            mqa_split: DevBuf::alloc(mqa_h_loc * 16 * 258 * 4).map_err(ce)?,
            idx_q_in: DevBuf::alloc(max_rows * h * 2).map_err(ce)?,
            idx_q: DevBuf::alloc(max_rows * cfg.dsa_n_heads * cfg.dsa_head_dim * 2).map_err(ce)?,
            idx_k_raw: DevBuf::alloc(max_rows * cfg.dsa_head_dim * 2).map_err(ce)?,
            idx_k: DevBuf::alloc(max_rows * cfg.dsa_head_dim * 2).map_err(ce)?,
            idx_w: DevBuf::alloc(max_rows * cfg.dsa_n_heads * 2).map_err(ce)?,
            idx_scores: DevBuf::alloc(max_rows * max_ctx * 4).map_err(ce)?,
            idx_topk: DevBuf::alloc(max_rows * cfg.dsa_topk * 4).map_err(ce)?,
            moe: M5MoeScratch::new(max_rows).map_err(ce)?,
            logits_bf16: DevBuf::alloc(max_rows * vocab_loc * 2).map_err(ce)?,
            logits_f32: DevBuf::alloc(max_rows * vocab_loc * 4).map_err(ce)?,
            local_topk_ids: DevBuf::alloc(max_rows * 64 * 4).map_err(ce)?,
            local_topk_vals: DevBuf::alloc(max_rows * 64 * 4).map_err(ce)?,
            local_topk_packed: DevBuf::alloc(max_rows * 64 * 8).map_err(ce)?,
            topk_gather: DevBuf::alloc(ranks * max_rows * 64 * 8).map_err(ce)?,
            topk_ids: DevBuf::alloc(max_rows * 64 * 4).map_err(ce)?,
            topk_vals: DevBuf::alloc(max_rows * 64 * 4).map_err(ce)?,
            gdp_r1_q_bf: DevBuf::alloc(q_ch * 2).map_err(ce)?,
            gdp_r1_k_bf: DevBuf::alloc(k_ch * 2).map_err(ce)?,
            gdp_r1_v_bf: DevBuf::alloc(v_ch * 2).map_err(ce)?,
            gdp_r1_q_f32: DevBuf::alloc(q_ch * 4).map_err(ce)?,
            gdp_r1_k_f32: DevBuf::alloc(k_ch * 4).map_err(ce)?,
            gdp_r1_v_f32: DevBuf::alloc(v_ch * 4).map_err(ce)?,
            gdp_r1_beta: DevBuf::alloc(h_loc * cfg.gdp_householder * 2).map_err(ce)?,
            gdp_r1_decay: DevBuf::alloc(h_loc * 2).map_err(ce)?,
            gdp_r1_ogate: DevBuf::alloc(o_ch * 2).map_err(ce)?,
            gdp_r1_out: DevBuf::alloc(o_ch * 2).map_err(ce)?,
            mtp_tok_ids: DevBuf::alloc(max_rows * 4).map_err(ce)?,
            mtp_pos_dev: DevBuf::zeroed(4).map_err(ce)?,
            mtp_draft_out: DevBuf::zeroed((M5_MTP_MAX_DEPTH + 1) * 4).map_err(ce)?,
            mtp_emb: DevBuf::alloc(max_rows * h * 2).map_err(ce)?,
            mtp_h_in: DevBuf::alloc(max_rows * h * 2).map_err(ce)?,
            mtp_e_norm: DevBuf::alloc(max_rows * h * 2).map_err(ce)?,
            mtp_h_norm: DevBuf::alloc(max_rows * h * 2).map_err(ce)?,
            mtp_cat: DevBuf::alloc(max_rows * 2 * h * 2).map_err(ce)?,
            mtp_res: DevBuf::alloc(max_rows * h * 2).map_err(ce)?,
        })
    }
}

pub struct Mistral5Model {
    pub cfg: Mistral5Config,
    pub weights: Mistral5Weights,
    pub rank: usize,
    pub ranks: usize,
    pub owned_lo: usize,
    pub owned_hi: usize,
    pub gdp_heads_local: usize,
    pub mqa_heads_local: usize,
    pub dense_hidden_local: usize,
    pub shared_hidden_local: usize,
    pub comm: Option<Arc<NcclComm>>,
    pub roce: Option<Arc<RoceComm>>,
    pub max_ctx: usize,
    pub max_rows: usize,
    pub st: Stream,
    pub slots: Vec<M5SlotState>,
    pub sc: M5Scratch,
    pub graphs_enabled: bool,
    pub warmed_up: bool,
    pub decode_graphs: HashMap<(usize, usize, u8, usize), Graph>,
    pub mtp_chain_graphs: HashMap<(usize, usize, u8), Graph>,
    pub graph_captures: u64,
    pub graph_replays: u64,
}

pub(super) fn sparse_bucket_and_cap(pos: usize, dsa_topk: usize, max_ctx: usize) -> (u8, usize) {
    let seq = pos + 1;
    if seq <= dsa_topk {
        return (0, 0);
    }
    if seq <= 4096 {
        (1, 4096.min(max_ctx))
    } else if seq <= 8192 {
        (2, 8192.min(max_ctx))
    } else if seq <= 16384 {
        (3, 16384.min(max_ctx))
    } else if seq <= 32768 {
        (4, 32768.min(max_ctx))
    } else {
        (5, max_ctx)
    }
}

impl Mistral5Model {
    pub fn new(
        cfg: Mistral5Config,
        weights: Mistral5Weights,
        rank: usize,
        ranks: usize,
        comm: Option<Arc<NcclComm>>,
        roce: Option<Arc<RoceComm>>,
        n_slots: usize,
        max_ctx: usize,
        max_rows: usize,
    ) -> Result<Self, ModelError> {
        let per_rank = M5_EXPERTS / ranks;
        let owned_lo = rank * per_rank;
        let owned_hi = owned_lo + per_rank;
        let st = Stream::new_nonblocking().map_err(|e| ModelError::Config(format!("cuda stream: {e}")))?;
        let mut slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            slots.push(M5SlotState::new(&cfg, ranks, max_ctx, weights.mtp.is_some())?);
        }
        let sc = M5Scratch::new(&cfg, ranks, max_rows, max_ctx)?;
        let graphs_enabled = std::env::var_os("REXL3_M5_NO_GRAPH").is_none();
        Ok(Self {
            gdp_heads_local: cfg.gdp_n_heads / ranks,
            mqa_heads_local: cfg.n_heads / ranks,
            dense_hidden_local: cfg.hidden_dim / ranks,
            shared_hidden_local: cfg.shared_hidden_dim / ranks,
            cfg,
            weights,
            rank,
            ranks,
            owned_lo,
            owned_hi,
            comm,
            roce,
            max_ctx,
            max_rows,
            st,
            slots,
            sc,
            graphs_enabled,
            warmed_up: false,
            decode_graphs: HashMap::new(),
            mtp_chain_graphs: HashMap::new(),
            graph_captures: 0,
            graph_replays: 0,
        })
    }

    pub fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        let s = self.slots.get_mut(slot).ok_or_else(|| ModelError::Config(format!("invalid slot {slot}")))?;
        s.active = true;
        s.reset(&self.st)
    }

    pub fn end_slot(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.active = false;
            s.pos = 0;
        }
    }

    pub(super) fn sum_f32_tp(
        reduce_f32: &mut DevBuf,
        comm: Option<&Arc<NcclComm>>,
        roce: Option<&Arc<RoceComm>>,
        count: usize,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let Some(c) = comm else {
            return Ok(());
        };
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("tp allreduce cuda: {e}"));
        let nbytes = count * 4;
        if let Some(r) = roce {
            if let Some(site) = r.site_for(nbytes) {
                r.sum_f32(site, reduce_f32, 0, count, st).map_err(ce)?;
                return Ok(());
            }
        }
        if nbytes <= c.oneshot_capacity_bytes() {
            c.oneshot_sum_f32(reduce_f32, 0, count, st).map_err(ce)?;
        } else {
            c.allreduce_sum_f32(reduce_f32, 0, count, st).map_err(ce)?;
        }
        Ok(())
    }

    pub(super) fn allreduce_bf16(
        buf: &mut DevBuf,
        reduce_f32: &mut DevBuf,
        comm: Option<&Arc<NcclComm>>,
        roce: Option<&Arc<RoceComm>>,
        count: usize,
        st: &Stream,
    ) -> Result<(), ModelError> {
        if comm.is_none() {
            return Ok(());
        }
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("tp allreduce cuda: {e}"));
        mistral5::bf16_to_f32(buf, reduce_f32, count, st).map_err(ce)?;
        Self::sum_f32_tp(reduce_f32, comm, roce, count, st)?;
        mistral5::f32_to_bf16(reduce_f32, buf, count, st).map_err(ce)?;
        Ok(())
    }

    pub(super) fn run_gdp_local(
        cfg: &Mistral5Config,
        gdp_heads_local: usize,
        w: &GdpWeights,
        slot: &mut M5SlotState,
        gdp_idx: usize,
        sc: &mut M5Scratch,
        rows: usize,
        save_snaps: bool,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("gdp cuda: {e}"));
        let fe = |e: gb_cuda::fp8_linear::Fp8Error| ModelError::Config(format!("gdp fp8: {e}"));
        let h = cfg.dim;
        let q_ch = gdp_heads_local * cfg.gdp_qk_dim;
        let k_ch = gdp_heads_local * cfg.gdp_householder * cfg.gdp_qk_dim;
        let v_ch = gdp_heads_local * cfg.gdp_householder * cfg.gdp_v_dim;
        let o_ch = gdp_heads_local * cfg.gdp_v_dim;
        let b_ch = gdp_heads_local * cfg.gdp_householder;
        let d_ch = gdp_heads_local;

        mistral5::wide_read_norm(
            &sc.streams,
            &w.conn.read_logit,
            &w.norm,
            &mut sc.x_norm,
            rows,
            h,
            cfg.num_residuals,
            cfg.norm_eps,
            st,
        )
        .map_err(ce)?;
        maybe_dump_bf16(&format!("gdp{gdp_idx}_in"), &sc.x_norm, rows, h, st);
        w.w_qkvg.forward_bf16(&sc.x_norm, &mut sc.gdp_qkvg, rows, st).map_err(fe)?;
        mistral5::split4_bf16(
            &sc.gdp_qkvg,
            &mut sc.gdp_q_bf,
            q_ch,
            &mut sc.gdp_k_bf,
            k_ch,
            &mut sc.gdp_v_bf,
            v_ch,
            &mut sc.gdp_ogate,
            o_ch,
            rows,
            st,
        )
        .map_err(ce)?;
        mistral5::bf16_linear(&sc.x_norm, &w.w_bd, &mut sc.gdp_bd, rows, h, b_ch + d_ch, false, st).map_err(ce)?;
        mistral5::split2_bf16(&sc.gdp_bd, &mut sc.gdp_beta, b_ch, &mut sc.gdp_decay, d_ch, rows, st).map_err(ce)?;

        if save_snaps && rows > 1 && rows <= M5_MTP_MAX_DEPTH + 1 && slot.gdp_state_snaps.len() >= 3 {
            let qs0 = slot.q_conv_snaps[0][gdp_idx].ptr();
            let qs1 = slot.q_conv_snaps[1][gdp_idx].ptr();
            let qs2 = slot.q_conv_snaps[2][gdp_idx].ptr();
            let ks0 = slot.k_conv_snaps[0][gdp_idx].ptr();
            let ks1 = slot.k_conv_snaps[1][gdp_idx].ptr();
            let ks2 = slot.k_conv_snaps[2][gdp_idx].ptr();
            let vs0 = slot.v_conv_snaps[0][gdp_idx].ptr();
            let vs1 = slot.v_conv_snaps[1][gdp_idx].ptr();
            let vs2 = slot.v_conv_snaps[2][gdp_idx].ptr();
            let ss0 = slot.gdp_state_snaps[0][gdp_idx].ptr();
            let ss1 = slot.gdp_state_snaps[1][gdp_idx].ptr();
            let ss2 = slot.gdp_state_snaps[2][gdp_idx].ptr();
            mistral5::gdp_conv_silu_snaps(
                &sc.gdp_q_bf,
                &w.q_conv1d,
                &mut slot.q_conv[gdp_idx],
                &mut sc.gdp_q_f32,
                qs0,
                qs1,
                qs2,
                rows,
                q_ch,
                st,
            )
            .map_err(ce)?;
            mistral5::gdp_conv_silu_snaps(
                &sc.gdp_k_bf,
                &w.k_conv1d,
                &mut slot.k_conv[gdp_idx],
                &mut sc.gdp_k_f32,
                ks0,
                ks1,
                ks2,
                rows,
                k_ch,
                st,
            )
            .map_err(ce)?;
            mistral5::gdp_conv_silu_snaps(
                &sc.gdp_v_bf,
                &w.v_conv1d,
                &mut slot.v_conv[gdp_idx],
                &mut sc.gdp_v_f32,
                vs0,
                vs1,
                vs2,
                rows,
                v_ch,
                st,
            )
            .map_err(ce)?;
            mistral5::gdp_recurrence_snaps(
                &sc.gdp_q_f32,
                &sc.gdp_k_f32,
                &sc.gdp_v_f32,
                &sc.gdp_beta,
                &sc.gdp_decay,
                &w.a_log,
                &w.dt_bias,
                &sc.gdp_ogate,
                &w.o_norm,
                &mut slot.gdp_state[gdp_idx],
                &mut sc.gdp_out,
                ss0,
                ss1,
                ss2,
                rows,
                gdp_heads_local,
                cfg.norm_eps,
                st,
            )
            .map_err(ce)?;
        } else {
            mistral5::gdp_conv_silu(&sc.gdp_q_bf, &w.q_conv1d, &mut slot.q_conv[gdp_idx], &mut sc.gdp_q_f32, rows, q_ch, st)
                .map_err(ce)?;
            mistral5::gdp_conv_silu(&sc.gdp_k_bf, &w.k_conv1d, &mut slot.k_conv[gdp_idx], &mut sc.gdp_k_f32, rows, k_ch, st)
                .map_err(ce)?;
            mistral5::gdp_conv_silu(&sc.gdp_v_bf, &w.v_conv1d, &mut slot.v_conv[gdp_idx], &mut sc.gdp_v_f32, rows, v_ch, st)
                .map_err(ce)?;

            mistral5::gdp_recurrence(
                &sc.gdp_q_f32,
                &sc.gdp_k_f32,
                &sc.gdp_v_f32,
                &sc.gdp_beta,
                &sc.gdp_decay,
                &w.a_log,
                &w.dt_bias,
                &sc.gdp_ogate,
                &w.o_norm,
                &mut slot.gdp_state[gdp_idx],
                &mut sc.gdp_out,
                rows,
                gdp_heads_local,
                cfg.norm_eps,
                st,
            )
            .map_err(ce)?;
        }

        maybe_dump_bf16(&format!("gdp{gdp_idx}_wo"), &sc.gdp_out, rows, o_ch, st);
        w.wo.forward_bf16(&sc.gdp_out, &mut sc.tmp_h, rows, st).map_err(fe)?;
        Ok(())
    }

    pub(super) fn run_gdp(
        cfg: &Mistral5Config,
        gdp_heads_local: usize,
        w: &GdpWeights,
        slot: &mut M5SlotState,
        gdp_idx: usize,
        comm: Option<&Arc<NcclComm>>,
        roce: Option<&Arc<RoceComm>>,
        sc: &mut M5Scratch,
        rows: usize,
        save_snaps: bool,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("gdp cuda: {e}"));
        Self::run_gdp_local(cfg, gdp_heads_local, w, slot, gdp_idx, sc, rows, save_snaps, st)?;
        Self::allreduce_bf16(&mut sc.tmp_h, &mut sc.reduce_f32, comm, roce, rows * cfg.dim, st)?;
        mistral5::wide_write(
            &mut sc.streams,
            &sc.tmp_h,
            None,
            &w.conn.write_logit,
            &w.conn.retention_logit,
            rows,
            cfg.dim,
            cfg.num_residuals,
            cfg.max_forget,
            st,
        )
        .map_err(ce)?;
        Ok(())
    }

    pub(super) fn run_mqa_local(
        cfg: &Mistral5Config,
        mqa_heads_local: usize,
        w: &MqaWeights,
        slot: &mut M5SlotState,
        mqa_idx: usize,
        pos: usize,
        use_pos_dev: bool,
        need_sparse: bool,
        max_seq_cap: usize,
        sc: &mut M5Scratch,
        rows: usize,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("mqa cuda: {e}"));
        let fe = |e: gb_cuda::fp8_linear::Fp8Error| ModelError::Config(format!("mqa fp8: {e}"));
        let h = cfg.dim;
        let q_loc = mqa_heads_local * cfg.head_dim;
        let kv_out = cfg.n_kv_heads * cfg.head_dim;
        let pos_dev = if use_pos_dev { Some(&sc.pos_dev) } else { None };

        mistral5::wide_read_norm(
            &sc.streams,
            &w.conn.read_logit,
            &w.norm,
            &mut sc.x_norm,
            rows,
            h,
            cfg.num_residuals,
            cfg.norm_eps,
            st,
        )
        .map_err(ce)?;
        maybe_dump_bf16(&format!("mqa{mqa_idx}_in"), &sc.x_norm, rows, h, st);
        w.w_qkvk.forward_bf16(&sc.x_norm, &mut sc.mqa_qkvk, rows, st).map_err(fe)?;
        mistral5::split4_bf16(
            &sc.mqa_qkvk,
            &mut sc.mqa_q,
            q_loc,
            &mut sc.mqa_k,
            kv_out,
            &mut sc.mqa_v,
            kv_out,
            &mut sc.idx_k_raw,
            cfg.dsa_head_dim,
            rows,
            st,
        )
        .map_err(ce)?;
        mistral5::layernorm_bf16(
            &sc.idx_k_raw,
            &w.indexer.k_norm_w,
            &w.indexer.k_norm_b,
            &mut sc.idx_k,
            rows,
            cfg.dsa_head_dim,
            cfg.dsa_norm_eps,
            st,
        )
        .map_err(ce)?;

        mistral5::kv_write(
            &sc.mqa_k,
            &sc.mqa_v,
            Some(&sc.idx_k),
            &mut slot.k_cache[mqa_idx],
            &mut slot.v_cache[mqa_idx],
            Some(&mut slot.idx_k_cache[mqa_idx]),
            pos,
            pos_dev,
            rows,
            st,
        )
        .map_err(ce)?;

        if need_sparse {
            mistral5::layernorm_bf16(
                &sc.x_norm,
                &w.indexer.q_input_norm_w,
                &w.indexer.q_input_norm_b,
                &mut sc.idx_q_in,
                rows,
                h,
                cfg.dsa_norm_eps,
                st,
            )
            .map_err(ce)?;
            w.indexer.wq_b.forward_bf16(&sc.idx_q_in, &mut sc.idx_q, rows, st).map_err(fe)?;
            mistral5::bf16_linear(&sc.x_norm, &w.indexer.weights_proj, &mut sc.idx_w, rows, h, cfg.dsa_n_heads, false, st)
                .map_err(ce)?;
            mistral5::indexer_topk(
                &sc.idx_q,
                &sc.idx_w,
                &slot.idx_k_cache[mqa_idx],
                &mut sc.idx_scores,
                &mut sc.idx_topk,
                pos,
                pos_dev,
                max_seq_cap,
                rows,
                cfg.dsa_topk,
                st,
            )
            .map_err(ce)?;
        }

        let tk = if need_sparse { Some(&sc.idx_topk) } else { None };
        let split_opt = if rows == 1 { Some(&mut sc.mqa_split) } else { None };
        mistral5::mqa_attn(
            &sc.mqa_q,
            &slot.k_cache[mqa_idx],
            &slot.v_cache[mqa_idx],
            tk,
            &mut sc.mqa_out,
            split_opt,
            pos,
            pos_dev,
            rows,
            mqa_heads_local,
            cfg.dsa_topk,
            st,
        )
        .map_err(ce)?;

        maybe_dump_bf16(&format!("mqa{mqa_idx}_wo"), &sc.mqa_out, rows, q_loc, st);
        w.wo.forward_bf16(&sc.mqa_out, &mut sc.tmp_h, rows, st).map_err(fe)?;
        Ok(())
    }

    /// Shortcut MoE step A (local owned experts only — AllReduce fused with mixer output!).
    pub(super) fn run_shortcut_moe_routed_local(
        cfg: &Mistral5Config,
        w: &ShortcutMoeWeights,
        owned_lo: usize,
        owned_hi: usize,
        sc: &mut M5Scratch,
        rows: usize,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("moe cuda: {e}"));
        let fe = |e: gb_cuda::fp8_linear::Fp8Error| ModelError::Config(format!("moe fp8: {e}"));
        let h = cfg.dim;

        mistral5::wide_read_norm(
            &sc.streams,
            &w.sc_read_logit,
            &w.sc_pre_norm,
            &mut sc.x_norm,
            rows,
            h,
            cfg.num_residuals,
            cfg.norm_eps,
            st,
        )
        .map_err(ce)?;
        if rows >= 64 && dump_act_dir().is_some() {
            static C: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let mi = C.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 36;
            maybe_dump_bf16(&format!("moe{mi}_down"), &sc.x_norm, rows, h, st);
        }
        w.down_proj.forward_bf16(&sc.x_norm, &mut sc.lat_bf16, rows, st).map_err(fe)?;

        sc.moe
            .forward_owned(
                &sc.x_norm,
                &sc.lat_bf16,
                &w.gate,
                &w.router_bias,
                &w.w1_table,
                &w.w2_table,
                rows,
                h,
                owned_lo,
                owned_hi,
                st,
            )
            .map_err(ce)?;
        Ok(())
    }

    /// Fused TP AllReduce for `[mixer_out (rows*5632), routed_f32 (rows*1536)]` in ONE RoCE hop,
    /// followed by mixer `wide_write` and routed latent norm + `up_proj`!
    pub(super) fn finish_fused_mixer_and_routed(
        cfg: &Mistral5Config,
        rank: usize,
        ranks: usize,
        mixer_conn: &super::weights::WideConnWeights,
        moe: &ShortcutMoeWeights,
        comm: Option<&Arc<NcclComm>>,
        roce: Option<&Arc<RoceComm>>,
        sc: &mut M5Scratch,
        rows: usize,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("fused reduce cuda: {e}"));
        let fe = |e: gb_cuda::fp8_linear::Fp8Error| ModelError::Config(format!("fused reduce fp8: {e}"));
        let n_mixer = rows * cfg.dim;
        let n_routed = rows * M5_LATENT_DIM;
        if let Some(c) = comm {
            mistral5::pack_fused_reduce(&sc.tmp_h, &sc.moe.routed_f32, &mut sc.reduce_f32, n_mixer, n_routed, st).map_err(ce)?;
            let count = n_mixer + n_routed;
            Self::sum_f32_tp(&mut sc.reduce_f32, Some(c), roce, count, st)?;
            mistral5::unpack_fused_reduce(&sc.reduce_f32, &mut sc.tmp_h, &mut sc.lat_bf16, n_mixer, n_routed, st).map_err(ce)?;
        } else {
            mistral5::f32_to_bf16(&sc.moe.routed_f32, &mut sc.lat_bf16, n_routed, st).map_err(ce)?;
        }
        mistral5::wide_write(
            &mut sc.streams,
            &sc.tmp_h,
            None,
            &mixer_conn.write_logit,
            &mixer_conn.retention_logit,
            rows,
            cfg.dim,
            cfg.num_residuals,
            cfg.max_forget,
            st,
        )
        .map_err(ce)?;
        mistral5::rmsnorm_bf16(&sc.lat_bf16, &moe.latent_norm, &mut sc.lat_norm, rows, M5_LATENT_DIM, cfg.norm_eps, st)
            .map_err(ce)?;
        if ranks == 2 {
            let half = M5_LATENT_DIM / 2;
            mistral5::split2_bf16(&sc.lat_norm, &mut sc.lat_lo, half, &mut sc.lat_hi, half, rows, st).map_err(ce)?;
            let lat_in = if rank == 0 { &sc.lat_lo } else { &sc.lat_hi };
            if rows >= 64 && dump_act_dir().is_some() {
                static C: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let mi = C.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 36;
                maybe_dump_bf16(&format!("moe{mi}_up"), lat_in, rows, half, st);
            }
            moe.up_proj.forward_bf16(lat_in, &mut sc.r_out, rows, st).map_err(fe)?;
        } else {
            moe.up_proj.forward_bf16(&sc.lat_norm, &mut sc.r_out, rows, st).map_err(fe)?;
        }
        Ok(())
    }

    pub(super) fn run_shortcut_moe_epilogue(
        cfg: &Mistral5Config,
        shared_hidden_local: usize,
        w: &ShortcutMoeWeights,
        comm: Option<&Arc<NcclComm>>,
        roce: Option<&Arc<RoceComm>>,
        sc: &mut M5Scratch,
        rows: usize,
        st: &Stream,
    ) -> Result<(), ModelError> {
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("moe epilogue cuda: {e}"));
        let fe = |e: gb_cuda::fp8_linear::Fp8Error| ModelError::Config(format!("moe epilogue fp8: {e}"));
        let h = cfg.dim;

        mistral5::wide_read_norm(
            &sc.streams,
            &w.ffn_conn.read_logit,
            &w.ffn_norm,
            &mut sc.x_norm,
            rows,
            h,
            cfg.num_residuals,
            cfg.norm_eps,
            st,
        )
        .map_err(ce)?;
        if rows >= 64 && dump_act_dir().is_some() {
            static C1: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let mi = C1.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 36;
            maybe_dump_bf16(&format!("moe{mi}_sh1"), &sc.x_norm, rows, h, st);
        }
        w.shared_w1.forward_bf16(&sc.x_norm, &mut sc.ffn_mid, rows, st).map_err(fe)?;
        mistral5::clamped_relu2_bf16(&mut sc.ffn_mid, rows * shared_hidden_local, cfg.clamped_relu2_scale, st).map_err(ce)?;
        if rows >= 64 && dump_act_dir().is_some() {
            static C2: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let mi = C2.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 36;
            maybe_dump_bf16(&format!("moe{mi}_sh2"), &sc.ffn_mid, rows, shared_hidden_local, st);
        }
        w.shared_w2.forward_bf16(&sc.ffn_mid, &mut sc.tmp_h, rows, st).map_err(fe)?;
        // Fuse column-sharded shared_w2 + column-sharded up_proj partials BEFORE the single AllReduce!
        mistral5::add_bf16_inplace(&mut sc.tmp_h, &sc.r_out, rows * h, st).map_err(ce)?;
        Self::allreduce_bf16(&mut sc.tmp_h, &mut sc.reduce_f32, comm, roce, rows * h, st)?;
        mistral5::wide_write(
            &mut sc.streams,
            &sc.tmp_h,
            None,
            &w.ffn_conn.write_logit,
            &w.ffn_conn.retention_logit,
            rows,
            h,
            cfg.num_residuals,
            cfg.max_forget,
            st,
        )
        .map_err(ce)?;
        Ok(())
    }

    /// Enqueue the full model body + optional LM-head top-k onto `self.st` (graph-capturable when `rows == 1`).
    pub(super) fn enqueue_forward(
        cfg: &Mistral5Config,
        weights: &Mistral5Weights,
        rank: usize,
        ranks: usize,
        owned_lo: usize,
        owned_hi: usize,
        gdp_heads_local: usize,
        mqa_heads_local: usize,
        dense_hidden_local: usize,
        shared_hidden_local: usize,
        comm: Option<&Arc<NcclComm>>,
        roce: Option<&Arc<RoceComm>>,
        slot: &mut M5SlotState,
        sc: &mut M5Scratch,
        st: &Stream,
        rows: usize,
        pos: usize,
        use_pos_dev: bool,
        need_sparse: bool,
        max_seq_cap: usize,
        want_k: Option<usize>,
        last_only: bool,
        save_snaps: bool,
    ) -> Result<usize, ModelError> {
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("mistral5 step: {e}"));
        let fe = |e: gb_cuda::fp8_linear::Fp8Error| ModelError::Config(format!("mistral5 fp8: {e}"));
        let h = cfg.dim;

        mistral5::embed_wide(
            &sc.tok_ids,
            &weights.tok_embeddings,
            &mut sc.streams,
            rows,
            h,
            cfg.num_residuals,
            cfg.vocab_size,
            st,
        )
        .map_err(ce)?;

        for (bi, desc) in cfg.blocks.iter().enumerate() {
            match (&weights.blocks[bi], desc.kind) {
                (BlockWeights::Gdp(w), BlockKind::Gdp) => {
                    Self::run_gdp(cfg, gdp_heads_local, w, slot, desc.gdp_idx.unwrap(), comm, roce, sc, rows, save_snaps, st)?;
                }
                (BlockWeights::DenseFfn(w), BlockKind::DenseFfn) => {
                    mistral5::wide_read_norm(
                        &sc.streams,
                        &w.conn.read_logit,
                        &w.norm,
                        &mut sc.x_norm,
                        rows,
                        h,
                        cfg.num_residuals,
                        cfg.norm_eps,
                        st,
                    )
                    .map_err(ce)?;
                    maybe_dump_bf16(&format!("L{}_dense_w1", desc.layer_idx), &sc.x_norm, rows, h, st);
                    w.w1.forward_bf16(&sc.x_norm, &mut sc.ffn_mid, rows, st).map_err(fe)?;
                    mistral5::clamped_relu2_bf16(&mut sc.ffn_mid, rows * dense_hidden_local, cfg.clamped_relu2_scale, st)
                        .map_err(ce)?;
                    maybe_dump_bf16(&format!("L{}_dense_w2", desc.layer_idx), &sc.ffn_mid, rows, dense_hidden_local, st);
                    w.w2.forward_bf16(&sc.ffn_mid, &mut sc.tmp_h, rows, st).map_err(fe)?;
                    Self::allreduce_bf16(&mut sc.tmp_h, &mut sc.reduce_f32, comm, roce, rows * h, st)?;
                    mistral5::wide_write(
                        &mut sc.streams,
                        &sc.tmp_h,
                        None,
                        &w.conn.write_logit,
                        &w.conn.retention_logit,
                        rows,
                        h,
                        cfg.num_residuals,
                        cfg.max_forget,
                        st,
                    )
                    .map_err(ce)?;
                }
                (BlockWeights::MqaShortcutMoe { attn, moe }, BlockKind::MqaShortcutMoe) => {
                    Self::run_shortcut_moe_routed_local(cfg, moe, owned_lo, owned_hi, sc, rows, st)?;
                    Self::run_mqa_local(
                        cfg,
                        mqa_heads_local,
                        attn,
                        slot,
                        desc.mqa_idx.unwrap(),
                        pos,
                        use_pos_dev,
                        need_sparse,
                        max_seq_cap,
                        sc,
                        rows,
                        st,
                    )?;
                    Self::finish_fused_mixer_and_routed(cfg, rank, ranks, &attn.conn, moe, comm, roce, sc, rows, st)?;
                    Self::run_shortcut_moe_epilogue(cfg, shared_hidden_local, moe, comm, roce, sc, rows, st)?;
                }
                (BlockWeights::GdpShortcutMoe { gdp, moe }, BlockKind::GdpShortcutMoe) => {
                    Self::run_shortcut_moe_routed_local(cfg, moe, owned_lo, owned_hi, sc, rows, st)?;
                    Self::run_gdp_local(cfg, gdp_heads_local, gdp, slot, desc.gdp_idx.unwrap(), sc, rows, save_snaps, st)?;
                    Self::finish_fused_mixer_and_routed(cfg, rank, ranks, &gdp.conn, moe, comm, roce, sc, rows, st)?;
                    Self::run_shortcut_moe_epilogue(cfg, shared_hidden_local, moe, comm, roce, sc, rows, st)?;
                }
                _ => unreachable!("block weight/kind mismatch"),
            }
        }

        let has_mtp = weights.mtp.is_some();
        if want_k.is_some() || has_mtp {
            mistral5::wide_read_norm(
                &sc.streams,
                &weights.readout_logit,
                &weights.final_norm,
                &mut sc.x_norm,
                rows,
                h,
                cfg.num_residuals,
                cfg.norm_eps,
                st,
            )
            .map_err(ce)?;
        }
        // Snapshot post-final_norm hidden states for MTP before last_only copy_within overwrites row 0!
        if has_mtp && !last_only && rows <= M5_MTP_MAX_DEPTH + 1 {
            if let Some(ring) = slot.mtp_h_ring.as_mut() {
                ring.copy_range_from(0, &sc.x_norm, 0, rows * h * 2, st).map_err(ce)?;
            }
        }

        let Some(k) = want_k else {
            return Ok(0);
        };

        maybe_dump_bf16("lm_head_in", &sc.x_norm, rows, h, st);
        let (logit_rows, row_offset) = if last_only && rows > 1 { (1usize, rows - 1) } else { (rows, 0usize) };
        if row_offset > 0 {
            sc.mtp_h_in.copy_range_from(0, &sc.x_norm, 0, rows * h * 2, st).map_err(ce)?;
            sc.x_norm.copy_within(0, row_offset * h * 2, h * 2, st).map_err(ce)?;
        } else if has_mtp && last_only {
            sc.mtp_h_in.copy_range_from(0, &sc.x_norm, 0, rows * h * 2, st).map_err(ce)?;
        }
        weights.output_weight.forward_bf16(&sc.x_norm, &mut sc.logits_bf16, logit_rows, st).map_err(fe)?;
        mistral5::bf16_to_f32(&sc.logits_bf16, &mut sc.logits_f32, logit_rows * weights.vocab_local, st).map_err(ce)?;

        if let Some(c) = comm {
            mistral5::topk_f32(
                &sc.logits_f32,
                &mut sc.local_topk_ids,
                &mut sc.local_topk_vals,
                None,
                logit_rows,
                weights.vocab_local,
                k,
                weights.vocab_lo,
                st,
            )
            .map_err(ce)?;
            let total = logit_rows * k;
            let gbytes = total * 8;
            if let Some(r) = roce {
                if let Some(site) = r.site_for(gbytes) {
                    mistral5::pack_topk_pairs(&sc.local_topk_ids, &sc.local_topk_vals, &mut sc.local_topk_packed, 0, total, st)
                        .map_err(ce)?;
                    r.exchange(
                        site,
                        Some((&sc.local_topk_packed, 0)),
                        Some((&mut sc.topk_gather, 0)),
                        gbytes,
                        gbytes,
                        gbytes,
                        RoceMode::Gather,
                        st,
                    )
                    .map_err(ce)?;
                } else {
                    mistral5::pack_topk_pairs(
                        &sc.local_topk_ids,
                        &sc.local_topk_vals,
                        &mut sc.topk_gather,
                        rank * total,
                        total,
                        st,
                    )
                    .map_err(ce)?;
                    c.allgather_bytes(&mut sc.topk_gather, 0, gbytes, st).map_err(ce)?;
                }
            } else {
                mistral5::pack_topk_pairs(&sc.local_topk_ids, &sc.local_topk_vals, &mut sc.topk_gather, rank * total, total, st)
                    .map_err(ce)?;
                c.allgather_bytes(&mut sc.topk_gather, 0, gbytes, st).map_err(ce)?;
            }
            mistral5::merge_topk(&sc.topk_gather, &mut sc.topk_ids, &mut sc.topk_vals, logit_rows, k, ranks, st).map_err(ce)?;
        } else {
            mistral5::topk_f32(
                &sc.logits_f32,
                &mut sc.topk_ids,
                &mut sc.topk_vals,
                None,
                logit_rows,
                weights.vocab_local,
                k,
                0,
                st,
            )
            .map_err(ce)?;
        }
        Ok(logit_rows)
    }
}
