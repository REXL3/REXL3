//! GPU runtime model for Mistral 5 Flash (single-node TP=1 and multi-node TP=N over NCCL).
//!
//! Full tensor parallelism across GDP heads (40/R), MQA Q heads (32/R), Dense FFNs (22528/R),
//! Shared Experts (7168/R), Routed EXL3 Experts (512/R), and LM Head vocab (262144/R), plus
//! CUDA Graph decode (`rows == 1`) keyed by `(slot_id, sparse_bucket, top_k)`.

use super::config::{BlockKind, Mistral5Config};
use super::weights::{BlockWeights, GdpWeights, Mistral5Weights, MqaWeights, MtpWeights, ShortcutMoeWeights};

pub const M5_MTP_MAX_DEPTH: usize = 3;
use crate::error::ModelError;
use gb_cuda::graph::{CaptureError, Graph};
use gb_cuda::mistral5::{self, M5MoeScratch, M5_EXPERTS, M5_LATENT_DIM};
use gb_cuda::nccl::NcclComm;
use gb_cuda::roce::{Mode as RoceMode, RoceComm};
use gb_cuda::rt::{DevBuf, Stream};
use gb_engine::RowOutput;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Default)]
struct M5Prof {
    #[allow(dead_code)]
    steps: u64,
    us: [u64; 24],
}
const PROF_NAMES: [&str; 24] = [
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

fn dump_act_dir() -> Option<&'static str> {
    static DIR: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| std::env::var("REXL3_M5_DUMP_ACTS").ok().filter(|s| !s.is_empty())).as_deref()
}

fn maybe_dump_bf16(name: &str, buf: &DevBuf, rows: usize, dim: usize, st: &Stream) {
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

fn prof_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("REXL3_M5_PROFILE").is_some())
}

#[inline]
fn prof_mark(prof: &mut Option<M5Prof>, st: &Stream, idx: usize, t: &mut std::time::Instant) {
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

fn sparse_bucket_and_cap(pos: usize, dsa_topk: usize, max_ctx: usize) -> (u8, usize) {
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

    fn sum_f32_tp(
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

    fn allreduce_bf16(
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

    fn run_gdp_local(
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

    fn run_gdp(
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

    fn run_mqa_local(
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
    fn run_shortcut_moe_routed_local(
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
    fn finish_fused_mixer_and_routed(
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

    fn run_shortcut_moe_epilogue(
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
    fn enqueue_forward(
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

    /// Run `rows` contiguous tokens for `slot_id` starting at position `pos`.
    /// When `rows == 1` and `want_candidates.is_some()`, replays a captured CUDA Graph.
    #[allow(clippy::too_many_arguments)]
    fn profile_forward_one(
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
        pos: usize,
        need_sparse: bool,
        max_seq_cap: usize,
        k: usize,
    ) -> Result<usize, ModelError> {
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("m5 prof cuda: {e}"));
        let fe = |e: gb_cuda::fp8_linear::Fp8Error| ModelError::Config(format!("m5 prof fp8: {e}"));
        let h = cfg.dim;
        let _rows = 1usize;
        let mut prof = Some(M5Prof::default());
        st.sync().map_err(ce)?;
        let wall0 = std::time::Instant::now();
        let mut t = wall0;

        mistral5::embed_wide(&sc.tok_ids, &weights.tok_embeddings, &mut sc.streams, 1, h, cfg.num_residuals, cfg.vocab_size, st)
            .map_err(ce)?;
        prof_mark(&mut prof, st, 0, &mut t);

        for (bi, block) in weights.blocks.iter().enumerate() {
            let desc = &cfg.blocks[bi];
            match (block, desc.kind) {
                (BlockWeights::Gdp(w), BlockKind::Gdp) => {
                    let gidx = desc.gdp_idx.unwrap();
                    let q_ch = gdp_heads_local * cfg.gdp_qk_dim;
                    let k_ch = gdp_heads_local * cfg.gdp_householder * cfg.gdp_qk_dim;
                    let v_ch = gdp_heads_local * cfg.gdp_householder * cfg.gdp_v_dim;
                    let o_ch = gdp_heads_local * cfg.gdp_v_dim;
                    mistral5::wide_read_norm(
                        &sc.streams,
                        &w.conn.read_logit,
                        &w.norm,
                        &mut sc.x_norm,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.norm_eps,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 1, &mut t);
                    w.w_qkvg.forward_bf16(&sc.x_norm, &mut sc.gdp_qkvg, 1, st).map_err(fe)?;
                    prof_mark(&mut prof, st, 3, &mut t);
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
                        1,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 5, &mut t);
                    let nb = gdp_heads_local * cfg.gdp_householder;
                    mistral5::bf16_linear(&sc.x_norm, &w.w_bd, &mut sc.gdp_bd, 1, h, nb + gdp_heads_local, false, st)
                        .map_err(ce)?;
                    prof_mark(&mut prof, st, 4, &mut t);
                    mistral5::split2_bf16(&sc.gdp_bd, &mut sc.gdp_beta, nb, &mut sc.gdp_decay, gdp_heads_local, 1, st)
                        .map_err(ce)?;
                    prof_mark(&mut prof, st, 5, &mut t);
                    mistral5::gdp_conv_silu(&sc.gdp_q_bf, &w.q_conv1d, &mut slot.q_conv[gidx], &mut sc.gdp_q_f32, 1, q_ch, st)
                        .map_err(ce)?;
                    mistral5::gdp_conv_silu(&sc.gdp_k_bf, &w.k_conv1d, &mut slot.k_conv[gidx], &mut sc.gdp_k_f32, 1, k_ch, st)
                        .map_err(ce)?;
                    mistral5::gdp_conv_silu(&sc.gdp_v_bf, &w.v_conv1d, &mut slot.v_conv[gidx], &mut sc.gdp_v_f32, 1, v_ch, st)
                        .map_err(ce)?;
                    prof_mark(&mut prof, st, 6, &mut t);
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
                        &mut slot.gdp_state[gidx],
                        &mut sc.gdp_out,
                        1,
                        gdp_heads_local,
                        cfg.norm_eps,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 7, &mut t);
                    w.wo.forward_bf16(&sc.gdp_out, &mut sc.tmp_h, 1, st).map_err(fe)?;
                    prof_mark(&mut prof, st, 8, &mut t);
                    Self::allreduce_bf16(&mut sc.tmp_h, &mut sc.reduce_f32, comm, roce, h, st)?;
                    prof_mark(&mut prof, st, 20, &mut t);
                    mistral5::wide_write(
                        &mut sc.streams,
                        &sc.tmp_h,
                        None,
                        &w.conn.write_logit,
                        &w.conn.retention_logit,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.max_forget,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 2, &mut t);
                }
                (BlockWeights::DenseFfn(w), BlockKind::DenseFfn) => {
                    mistral5::wide_read_norm(
                        &sc.streams,
                        &w.conn.read_logit,
                        &w.norm,
                        &mut sc.x_norm,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.norm_eps,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 1, &mut t);
                    w.w1.forward_bf16(&sc.x_norm, &mut sc.ffn_mid, 1, st).map_err(fe)?;
                    mistral5::clamped_relu2_bf16(&mut sc.ffn_mid, dense_hidden_local, cfg.clamped_relu2_scale, st).map_err(ce)?;
                    w.w2.forward_bf16(&sc.ffn_mid, &mut sc.tmp_h, 1, st).map_err(fe)?;
                    prof_mark(&mut prof, st, 19, &mut t);
                    Self::allreduce_bf16(&mut sc.tmp_h, &mut sc.reduce_f32, comm, roce, h, st)?;
                    prof_mark(&mut prof, st, 20, &mut t);
                    mistral5::wide_write(
                        &mut sc.streams,
                        &sc.tmp_h,
                        None,
                        &w.conn.write_logit,
                        &w.conn.retention_logit,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.max_forget,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 2, &mut t);
                }
                (BlockWeights::MqaShortcutMoe { attn, moe }, BlockKind::MqaShortcutMoe) => {
                    // Shortcut routed
                    mistral5::wide_read_norm(
                        &sc.streams,
                        &moe.sc_read_logit,
                        &moe.sc_pre_norm,
                        &mut sc.x_norm,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.norm_eps,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 1, &mut t);
                    moe.down_proj.forward_bf16(&sc.x_norm, &mut sc.lat_bf16, 1, st).map_err(fe)?;
                    prof_mark(&mut prof, st, 12, &mut t);
                    sc.moe
                        .forward_owned(
                            &sc.x_norm,
                            &sc.lat_bf16,
                            &moe.gate,
                            &moe.router_bias,
                            &moe.w1_table,
                            &moe.w2_table,
                            1,
                            h,
                            owned_lo,
                            owned_hi,
                            st,
                        )
                        .map_err(ce)?;
                    prof_mark(&mut prof, st, 13, &mut t);
                    // MQA
                    let midx = desc.mqa_idx.unwrap();
                    let q_loc = mqa_heads_local * cfg.head_dim;
                    mistral5::wide_read_norm(
                        &sc.streams,
                        &attn.conn.read_logit,
                        &attn.norm,
                        &mut sc.x_norm,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.norm_eps,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 1, &mut t);
                    attn.w_qkvk.forward_bf16(&sc.x_norm, &mut sc.mqa_qkvk, 1, st).map_err(fe)?;
                    prof_mark(&mut prof, st, 9, &mut t);
                    mistral5::split4_bf16(
                        &sc.mqa_qkvk,
                        &mut sc.mqa_q,
                        q_loc,
                        &mut sc.mqa_k,
                        cfg.head_dim,
                        &mut sc.mqa_v,
                        cfg.head_dim,
                        &mut sc.idx_k_raw,
                        cfg.dsa_head_dim,
                        1,
                        st,
                    )
                    .map_err(ce)?;
                    mistral5::layernorm_bf16(
                        &sc.idx_k_raw,
                        &attn.indexer.k_norm_w,
                        &attn.indexer.k_norm_b,
                        &mut sc.idx_k,
                        1,
                        cfg.dsa_head_dim,
                        cfg.norm_eps,
                        st,
                    )
                    .map_err(ce)?;
                    mistral5::kv_write(
                        &sc.mqa_k,
                        &sc.mqa_v,
                        Some(&sc.idx_k),
                        &mut slot.k_cache[midx],
                        &mut slot.v_cache[midx],
                        Some(&mut slot.idx_k_cache[midx]),
                        pos,
                        None,
                        1,
                        st,
                    )
                    .map_err(ce)?;
                    if need_sparse {
                        mistral5::layernorm_bf16(
                            &sc.x_norm,
                            &attn.indexer.q_input_norm_w,
                            &attn.indexer.q_input_norm_b,
                            &mut sc.idx_q_in,
                            1,
                            h,
                            cfg.dsa_norm_eps,
                            st,
                        )
                        .map_err(ce)?;
                        attn.indexer.wq_b.forward_bf16(&sc.idx_q_in, &mut sc.idx_q, 1, st).map_err(fe)?;
                        mistral5::bf16_linear(
                            &sc.x_norm,
                            &attn.indexer.weights_proj,
                            &mut sc.idx_w,
                            1,
                            h,
                            cfg.dsa_n_heads,
                            false,
                            st,
                        )
                        .map_err(ce)?;
                        mistral5::indexer_topk(
                            &sc.idx_q,
                            &sc.idx_w,
                            &slot.idx_k_cache[midx],
                            &mut sc.idx_scores,
                            &mut sc.idx_topk,
                            pos,
                            None,
                            max_seq_cap,
                            1,
                            cfg.dsa_topk,
                            st,
                        )
                        .map_err(ce)?;
                    }
                    let tk = if need_sparse { Some(&sc.idx_topk) } else { None };
                    mistral5::mqa_attn(
                        &sc.mqa_q,
                        &slot.k_cache[midx],
                        &slot.v_cache[midx],
                        tk,
                        &mut sc.mqa_out,
                        Some(&mut sc.mqa_split),
                        pos,
                        None,
                        1,
                        mqa_heads_local,
                        cfg.dsa_topk,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 10, &mut t);
                    attn.wo.forward_bf16(&sc.mqa_out, &mut sc.tmp_h, 1, st).map_err(fe)?;
                    prof_mark(&mut prof, st, 11, &mut t);
                    // Fused AR
                    let n_mixer = h;
                    let n_routed = M5_LATENT_DIM;
                    if let Some(c) = comm {
                        mistral5::pack_fused_reduce(&sc.tmp_h, &sc.moe.routed_f32, &mut sc.reduce_f32, n_mixer, n_routed, st)
                            .map_err(ce)?;
                        Self::sum_f32_tp(&mut sc.reduce_f32, Some(c), roce, n_mixer + n_routed, st)?;
                        mistral5::unpack_fused_reduce(&sc.reduce_f32, &mut sc.tmp_h, &mut sc.lat_bf16, n_mixer, n_routed, st)
                            .map_err(ce)?;
                    } else {
                        mistral5::f32_to_bf16(&sc.moe.routed_f32, &mut sc.lat_bf16, n_routed, st).map_err(ce)?;
                    }
                    prof_mark(&mut prof, st, 21, &mut t);
                    mistral5::wide_write(
                        &mut sc.streams,
                        &sc.tmp_h,
                        None,
                        &attn.conn.write_logit,
                        &attn.conn.retention_logit,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.max_forget,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 2, &mut t);
                    mistral5::rmsnorm_bf16(&sc.lat_bf16, &moe.latent_norm, &mut sc.lat_norm, 1, M5_LATENT_DIM, cfg.norm_eps, st)
                        .map_err(ce)?;
                    if ranks == 2 {
                        let half = M5_LATENT_DIM / 2;
                        mistral5::split2_bf16(&sc.lat_norm, &mut sc.lat_lo, half, &mut sc.lat_hi, half, 1, st).map_err(ce)?;
                    }
                    prof_mark(&mut prof, st, 15, &mut t);
                    if ranks == 2 {
                        let src_lat = if rank == 0 { &sc.lat_lo } else { &sc.lat_hi };
                        moe.up_proj.forward_bf16(src_lat, &mut sc.r_out, 1, st).map_err(fe)?;
                    } else {
                        moe.up_proj.forward_bf16(&sc.lat_norm, &mut sc.r_out, 1, st).map_err(fe)?;
                    }
                    prof_mark(&mut prof, st, 14, &mut t);
                    // Epilogue
                    mistral5::wide_read_norm(
                        &sc.streams,
                        &moe.ffn_conn.read_logit,
                        &moe.ffn_norm,
                        &mut sc.x_norm,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.norm_eps,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 1, &mut t);
                    moe.shared_w1.forward_bf16(&sc.x_norm, &mut sc.ffn_mid, 1, st).map_err(fe)?;
                    prof_mark(&mut prof, st, 16, &mut t);
                    mistral5::clamped_relu2_bf16(&mut sc.ffn_mid, shared_hidden_local, cfg.clamped_relu2_scale, st)
                        .map_err(ce)?;
                    prof_mark(&mut prof, st, 17, &mut t);
                    moe.shared_w2.forward_bf16(&sc.ffn_mid, &mut sc.tmp_h, 1, st).map_err(fe)?;
                    mistral5::add_bf16_inplace(&mut sc.tmp_h, &sc.r_out, h, st).map_err(ce)?;
                    prof_mark(&mut prof, st, 18, &mut t);
                    Self::allreduce_bf16(&mut sc.tmp_h, &mut sc.reduce_f32, comm, roce, h, st)?;
                    prof_mark(&mut prof, st, 20, &mut t);
                    mistral5::wide_write(
                        &mut sc.streams,
                        &sc.tmp_h,
                        None,
                        &moe.ffn_conn.write_logit,
                        &moe.ffn_conn.retention_logit,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.max_forget,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 2, &mut t);
                }
                (BlockWeights::GdpShortcutMoe { gdp, moe }, BlockKind::GdpShortcutMoe) => {
                    mistral5::wide_read_norm(
                        &sc.streams,
                        &moe.sc_read_logit,
                        &moe.sc_pre_norm,
                        &mut sc.x_norm,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.norm_eps,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 1, &mut t);
                    moe.down_proj.forward_bf16(&sc.x_norm, &mut sc.lat_bf16, 1, st).map_err(fe)?;
                    prof_mark(&mut prof, st, 12, &mut t);
                    sc.moe
                        .forward_owned(
                            &sc.x_norm,
                            &sc.lat_bf16,
                            &moe.gate,
                            &moe.router_bias,
                            &moe.w1_table,
                            &moe.w2_table,
                            1,
                            h,
                            owned_lo,
                            owned_hi,
                            st,
                        )
                        .map_err(ce)?;
                    prof_mark(&mut prof, st, 13, &mut t);
                    // GDP
                    let gidx = desc.gdp_idx.unwrap();
                    let q_ch = gdp_heads_local * cfg.gdp_qk_dim;
                    let k_ch = gdp_heads_local * cfg.gdp_householder * cfg.gdp_qk_dim;
                    let v_ch = gdp_heads_local * cfg.gdp_householder * cfg.gdp_v_dim;
                    let o_ch = gdp_heads_local * cfg.gdp_v_dim;
                    mistral5::wide_read_norm(
                        &sc.streams,
                        &gdp.conn.read_logit,
                        &gdp.norm,
                        &mut sc.x_norm,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.norm_eps,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 1, &mut t);
                    gdp.w_qkvg.forward_bf16(&sc.x_norm, &mut sc.gdp_qkvg, 1, st).map_err(fe)?;
                    prof_mark(&mut prof, st, 3, &mut t);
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
                        1,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 5, &mut t);
                    let nb = gdp_heads_local * cfg.gdp_householder;
                    mistral5::bf16_linear(&sc.x_norm, &gdp.w_bd, &mut sc.gdp_bd, 1, h, nb + gdp_heads_local, false, st)
                        .map_err(ce)?;
                    prof_mark(&mut prof, st, 4, &mut t);
                    mistral5::split2_bf16(&sc.gdp_bd, &mut sc.gdp_beta, nb, &mut sc.gdp_decay, gdp_heads_local, 1, st)
                        .map_err(ce)?;
                    prof_mark(&mut prof, st, 5, &mut t);
                    mistral5::gdp_conv_silu(&sc.gdp_q_bf, &gdp.q_conv1d, &mut slot.q_conv[gidx], &mut sc.gdp_q_f32, 1, q_ch, st)
                        .map_err(ce)?;
                    mistral5::gdp_conv_silu(&sc.gdp_k_bf, &gdp.k_conv1d, &mut slot.k_conv[gidx], &mut sc.gdp_k_f32, 1, k_ch, st)
                        .map_err(ce)?;
                    mistral5::gdp_conv_silu(&sc.gdp_v_bf, &gdp.v_conv1d, &mut slot.v_conv[gidx], &mut sc.gdp_v_f32, 1, v_ch, st)
                        .map_err(ce)?;
                    prof_mark(&mut prof, st, 6, &mut t);
                    mistral5::gdp_recurrence(
                        &sc.gdp_q_f32,
                        &sc.gdp_k_f32,
                        &sc.gdp_v_f32,
                        &sc.gdp_beta,
                        &sc.gdp_decay,
                        &gdp.a_log,
                        &gdp.dt_bias,
                        &sc.gdp_ogate,
                        &gdp.o_norm,
                        &mut slot.gdp_state[gidx],
                        &mut sc.gdp_out,
                        1,
                        gdp_heads_local,
                        cfg.norm_eps,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 7, &mut t);
                    gdp.wo.forward_bf16(&sc.gdp_out, &mut sc.tmp_h, 1, st).map_err(fe)?;
                    prof_mark(&mut prof, st, 8, &mut t);
                    // Fused AR
                    let n_mixer = h;
                    let n_routed = M5_LATENT_DIM;
                    if let Some(c) = comm {
                        mistral5::pack_fused_reduce(&sc.tmp_h, &sc.moe.routed_f32, &mut sc.reduce_f32, n_mixer, n_routed, st)
                            .map_err(ce)?;
                        Self::sum_f32_tp(&mut sc.reduce_f32, Some(c), roce, n_mixer + n_routed, st)?;
                        mistral5::unpack_fused_reduce(&sc.reduce_f32, &mut sc.tmp_h, &mut sc.lat_bf16, n_mixer, n_routed, st)
                            .map_err(ce)?;
                    } else {
                        mistral5::f32_to_bf16(&sc.moe.routed_f32, &mut sc.lat_bf16, n_routed, st).map_err(ce)?;
                    }
                    prof_mark(&mut prof, st, 21, &mut t);
                    mistral5::wide_write(
                        &mut sc.streams,
                        &sc.tmp_h,
                        None,
                        &gdp.conn.write_logit,
                        &gdp.conn.retention_logit,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.max_forget,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 2, &mut t);
                    mistral5::rmsnorm_bf16(&sc.lat_bf16, &moe.latent_norm, &mut sc.lat_norm, 1, M5_LATENT_DIM, cfg.norm_eps, st)
                        .map_err(ce)?;
                    if ranks == 2 {
                        let half = M5_LATENT_DIM / 2;
                        mistral5::split2_bf16(&sc.lat_norm, &mut sc.lat_lo, half, &mut sc.lat_hi, half, 1, st).map_err(ce)?;
                    }
                    prof_mark(&mut prof, st, 15, &mut t);
                    if ranks == 2 {
                        let src_lat = if rank == 0 { &sc.lat_lo } else { &sc.lat_hi };
                        moe.up_proj.forward_bf16(src_lat, &mut sc.r_out, 1, st).map_err(fe)?;
                    } else {
                        moe.up_proj.forward_bf16(&sc.lat_norm, &mut sc.r_out, 1, st).map_err(fe)?;
                    }
                    prof_mark(&mut prof, st, 14, &mut t);
                    // Epilogue
                    mistral5::wide_read_norm(
                        &sc.streams,
                        &moe.ffn_conn.read_logit,
                        &moe.ffn_norm,
                        &mut sc.x_norm,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.norm_eps,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 1, &mut t);
                    moe.shared_w1.forward_bf16(&sc.x_norm, &mut sc.ffn_mid, 1, st).map_err(fe)?;
                    prof_mark(&mut prof, st, 16, &mut t);
                    mistral5::clamped_relu2_bf16(&mut sc.ffn_mid, shared_hidden_local, cfg.clamped_relu2_scale, st)
                        .map_err(ce)?;
                    prof_mark(&mut prof, st, 17, &mut t);
                    moe.shared_w2.forward_bf16(&sc.ffn_mid, &mut sc.tmp_h, 1, st).map_err(fe)?;
                    mistral5::add_bf16_inplace(&mut sc.tmp_h, &sc.r_out, h, st).map_err(ce)?;
                    prof_mark(&mut prof, st, 18, &mut t);
                    Self::allreduce_bf16(&mut sc.tmp_h, &mut sc.reduce_f32, comm, roce, h, st)?;
                    prof_mark(&mut prof, st, 20, &mut t);
                    mistral5::wide_write(
                        &mut sc.streams,
                        &sc.tmp_h,
                        None,
                        &moe.ffn_conn.write_logit,
                        &moe.ffn_conn.retention_logit,
                        1,
                        h,
                        cfg.num_residuals,
                        cfg.max_forget,
                        st,
                    )
                    .map_err(ce)?;
                    prof_mark(&mut prof, st, 2, &mut t);
                }
                _ => return Err(ModelError::Config(format!("block {bi} mismatch"))),
            }
        }
        mistral5::wide_read_norm(
            &sc.streams,
            &weights.readout_logit,
            &weights.final_norm,
            &mut sc.x_norm,
            1,
            h,
            cfg.num_residuals,
            cfg.norm_eps,
            st,
        )
        .map_err(ce)?;
        prof_mark(&mut prof, st, 1, &mut t);
        weights.output_weight.forward_bf16(&sc.x_norm, &mut sc.logits_bf16, 1, st).map_err(fe)?;
        mistral5::bf16_to_f32(&sc.logits_bf16, &mut sc.logits_f32, weights.vocab_local, st).map_err(ce)?;
        prof_mark(&mut prof, st, 22, &mut t);
        if let Some(c) = comm {
            mistral5::topk_f32(
                &sc.logits_f32,
                &mut sc.local_topk_ids,
                &mut sc.local_topk_vals,
                None,
                1,
                weights.vocab_local,
                k,
                weights.vocab_lo,
                st,
            )
            .map_err(ce)?;
            let gbytes = k * 8;
            if let Some(r) = roce {
                if let Some(site) = r.site_for(gbytes) {
                    mistral5::pack_topk_pairs(&sc.local_topk_ids, &sc.local_topk_vals, &mut sc.local_topk_packed, 0, k, st)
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
                    mistral5::pack_topk_pairs(&sc.local_topk_ids, &sc.local_topk_vals, &mut sc.topk_gather, rank * k, k, st)
                        .map_err(ce)?;
                    c.allgather_bytes(&mut sc.topk_gather, 0, gbytes, st).map_err(ce)?;
                }
            } else {
                mistral5::pack_topk_pairs(&sc.local_topk_ids, &sc.local_topk_vals, &mut sc.topk_gather, rank * k, k, st)
                    .map_err(ce)?;
                c.allgather_bytes(&mut sc.topk_gather, 0, gbytes, st).map_err(ce)?;
            }
            mistral5::merge_topk(&sc.topk_gather, &mut sc.topk_ids, &mut sc.topk_vals, 1, k, ranks, st).map_err(ce)?;
        } else {
            mistral5::topk_f32(&sc.logits_f32, &mut sc.topk_ids, &mut sc.topk_vals, None, 1, weights.vocab_local, k, 0, st)
                .map_err(ce)?;
        }
        prof_mark(&mut prof, st, 23, &mut t);
        let wall_us = wall0.elapsed().as_micros() as u64;
        if rank == 0 {
            if let Some(p) = prof.as_ref() {
                let mut pairs: Vec<(&str, f64)> =
                    PROF_NAMES.iter().enumerate().map(|(i, &nm)| (nm, p.us[i] as f64 / 1000.0)).collect();
                pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                let summary: Vec<String> = pairs.iter().filter(|x| x.1 >= 0.05).map(|(nm, ms)| format!("{nm}={ms:.2}")).collect();
                eprintln!("rexl3 event=m5_prof_step pos={pos} total_ms={:.2} {}", wall_us as f64 / 1000.0, summary.join(" "));
            }
        }
        Ok(1)
    }

    pub fn forward_rows(
        &mut self,
        slot_id: usize,
        tokens: &[u32],
        pos: usize,
        want_candidates: Option<usize>,
        last_only: bool,
    ) -> Result<Vec<RowOutput>, ModelError> {
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("mistral5 step: {e}"));
        let rows = tokens.len();
        if rows == 0 || rows > self.max_rows {
            return Err(ModelError::Config(format!("mistral5: invalid rows={rows} (max={})", self.max_rows)));
        }
        if pos + rows > self.max_ctx {
            return Err(ModelError::Config(format!("mistral5: pos+rows={} exceeds max_ctx={}", pos + rows, self.max_ctx)));
        }

        let toks_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        self.sc.tok_ids.upload(&toks_i32).map_err(ce)?;

        let want_k = want_candidates.map(|k| k.clamp(1, 64));

        // Fast CUDA Graph decode & MTP-verify path for rows in 1..=M5_MTP_MAX_DEPTH+1
        let can_graph = !last_only && rows <= M5_MTP_MAX_DEPTH + 1 && self.graphs_enabled && self.warmed_up && want_k.is_some();
        let do_op_prof = rows == 1 && prof_enabled() && want_k.is_some() && (self.graph_replays >= 15 && self.graph_replays < 20);
        let mut used_graph = false;
        let logit_rows = if can_graph && !do_op_prof {
            let k = want_k.unwrap();
            let (bucket, cap_seq) = sparse_bucket_and_cap(pos + rows - 1, self.cfg.dsa_topk, self.max_ctx);
            let need_sparse = bucket > 0;
            let save_snaps = rows > 1 && self.weights.mtp.is_some();
            let pos_i32 = [pos as i32];
            self.sc.pos_dev.upload(&pos_i32).map_err(ce)?;
            let key = (slot_id, rows, bucket, k);
            if !self.decode_graphs.contains_key(&key) {
                let slot = self.slots.get_mut(slot_id).ok_or_else(|| ModelError::Config(format!("invalid slot {slot_id}")))?;
                let cfg = &self.cfg;
                let weights = &self.weights;
                let comm = self.comm.as_ref();
                let roce = self.roce.as_ref();
                let sc = &mut self.sc;
                let st = &self.st;
                let (rank, ranks, owned_lo, owned_hi) = (self.rank, self.ranks, self.owned_lo, self.owned_hi);
                let (gdp_h, mqa_h, dense_h, sh_h) =
                    (self.gdp_heads_local, self.mqa_heads_local, self.dense_hidden_local, self.shared_hidden_local);
                match Graph::capture(st, || {
                    Self::enqueue_forward(
                        cfg,
                        weights,
                        rank,
                        ranks,
                        owned_lo,
                        owned_hi,
                        gdp_h,
                        mqa_h,
                        dense_h,
                        sh_h,
                        comm,
                        roce,
                        slot,
                        sc,
                        st,
                        rows,
                        pos,
                        true,
                        need_sparse,
                        cap_seq,
                        Some(k),
                        false,
                        save_snaps,
                    )
                    .map(|_| ())
                }) {
                    Ok(g) => {
                        self.decode_graphs.insert(key, g);
                        self.graph_captures += 1;
                        if self.rank == 0 {
                            eprintln!("rexl3 event=mistral5_graph_captured slot={slot_id} rows={rows} bucket={bucket} cap_seq={cap_seq} k={k} snaps={save_snaps}");
                        }
                    }
                    Err(CaptureError::Refused(e)) if e.is_fatal() && !gb_cuda::graph::is_capture_code(e.0) => {
                        return Err(ce(e));
                    }
                    Err(e) => {
                        if self.rank == 0 {
                            eprintln!("rexl3 level=warn event=mistral5_graph_disabled reason=\"{e}\"");
                        }
                        self.graphs_enabled = false;
                    }
                }
            }
            if let Some(g) = self.decode_graphs.get(&key) {
                let gt0 = if prof_enabled() && self.rank == 0 { Some(std::time::Instant::now()) } else { None };
                g.launch(&self.st).map_err(ce)?;
                if let Some(t0) = gt0 {
                    self.st.sync().map_err(ce)?;
                    let gpu_us = t0.elapsed().as_micros();
                    if self.graph_replays % 20 == 0 || self.graph_replays < 5 {
                        eprintln!(
                            "rexl3 event=m5_prof_graph rows={rows} replay={} gpu_ms={:.3}",
                            self.graph_replays,
                            gpu_us as f64 / 1000.0
                        );
                    }
                }
                self.graph_replays += 1;
                used_graph = true;
                let slot = &mut self.slots[slot_id];
                slot.pos = pos + rows;
                if save_snaps {
                    slot.verify_start_pos = pos;
                    slot.verify_rows = rows;
                    slot.gdp_has_snaps = true;
                }
                rows
            } else {
                let slot = self.slots.get_mut(slot_id).ok_or_else(|| ModelError::Config(format!("invalid slot {slot_id}")))?;
                let lr = Self::enqueue_forward(
                    &self.cfg,
                    &self.weights,
                    self.rank,
                    self.ranks,
                    self.owned_lo,
                    self.owned_hi,
                    self.gdp_heads_local,
                    self.mqa_heads_local,
                    self.dense_hidden_local,
                    self.shared_hidden_local,
                    self.comm.as_ref(),
                    self.roce.as_ref(),
                    slot,
                    &mut self.sc,
                    &self.st,
                    rows,
                    pos,
                    false,
                    pos + rows > self.cfg.dsa_topk,
                    pos + rows,
                    Some(k),
                    false,
                    save_snaps,
                )?;
                slot.pos = pos + rows;
                if save_snaps {
                    slot.verify_start_pos = pos;
                    slot.verify_rows = rows;
                    slot.gdp_has_snaps = true;
                }
                lr
            }
        } else {
            let need_sparse = pos + rows > self.cfg.dsa_topk;
            let slot = self.slots.get_mut(slot_id).ok_or_else(|| ModelError::Config(format!("invalid slot {slot_id}")))?;
            let lr = if do_op_prof || (rows == 1 && !self.graphs_enabled && prof_enabled() && want_k.is_some()) {
                {
                    let r = Self::profile_forward_one(
                        &self.cfg,
                        &self.weights,
                        self.rank,
                        self.ranks,
                        self.owned_lo,
                        self.owned_hi,
                        self.gdp_heads_local,
                        self.mqa_heads_local,
                        self.dense_hidden_local,
                        self.shared_hidden_local,
                        self.comm.as_ref(),
                        self.roce.as_ref(),
                        slot,
                        &mut self.sc,
                        &self.st,
                        pos,
                        need_sparse,
                        pos + 1,
                        want_k.unwrap(),
                    )?;
                    self.graph_replays += 1;
                    r
                }
            } else {
                Self::enqueue_forward(
                    &self.cfg,
                    &self.weights,
                    self.rank,
                    self.ranks,
                    self.owned_lo,
                    self.owned_hi,
                    self.gdp_heads_local,
                    self.mqa_heads_local,
                    self.dense_hidden_local,
                    self.shared_hidden_local,
                    self.comm.as_ref(),
                    self.roce.as_ref(),
                    slot,
                    &mut self.sc,
                    &self.st,
                    rows,
                    pos,
                    false,
                    need_sparse,
                    pos + rows,
                    want_k,
                    last_only,
                    !last_only && rows > 1 && rows <= M5_MTP_MAX_DEPTH + 1 && self.weights.mtp.is_some(),
                )?
            };
            slot.pos = pos + rows;
            if self.weights.mtp.is_some() {
                let h = self.cfg.dim;
                let row_bytes = h * 2;
                if last_only {
                    // Prefill chunk: sc.mtp_h_in (if want_k) or sc.x_norm (if !want_k) holds h[pos..pos+rows]
                    if want_k.is_none() {
                        self.sc.mtp_h_in.copy_range_from(0, &self.sc.x_norm, 0, rows * row_bytes, &self.st).map_err(ce)?;
                    }
                    // Absorb exact-backbone (h_i, tok_{i+1}) pairs into MTP KV cache during prefill!
                    let (abs_rows, abs_pos, abs_toks): (usize, usize, Vec<u32>) = if pos == 0 {
                        if rows > 1 {
                            (rows - 1, 0, tokens[1..rows].to_vec())
                        } else {
                            (0, 0, Vec::new())
                        }
                    } else {
                        // Pair [slot.mtp_pending_h[0], h[0..rows-1]] with tokens[0..rows]
                        if rows > 1 {
                            // Shift h[0..rows-1] up by 1 row in mtp_res temporarily, then prepend pending_h[0]
                            self.sc
                                .mtp_res
                                .copy_range_from(0, &self.sc.mtp_h_in, 0, (rows - 1) * row_bytes, &self.st)
                                .map_err(ce)?;
                            self.sc
                                .mtp_h_in
                                .copy_range_from(row_bytes, &self.sc.mtp_res, 0, (rows - 1) * row_bytes, &self.st)
                                .map_err(ce)?;
                        }
                        if let Some(pend) = slot.mtp_pending_h.as_ref() {
                            self.sc.mtp_h_in.copy_range_from(0, pend, 0, row_bytes, &self.st).map_err(ce)?;
                        }
                        (rows, pos - 1, tokens.to_vec())
                    };
                    // Save h[rows - 1] BEFORE mtp_h_in is reused
                    let last_h_src_off = if pos > 0 && rows > 1 {
                        // original h[rows-1] was never overwritten if we read it first? Wait: copy h[rows-1] from mtp_res/x_norm!
                        // Note: for want_k.is_some() && rows > 1, sc.x_norm[0] ALREADY holds h[rows-1] (copied by copy_within)!
                        // For want_k.is_none(), sc.x_norm[(rows-1)] holds h[rows-1]!
                        if want_k.is_some() {
                            0
                        } else {
                            (rows - 1) * row_bytes
                        }
                    } else if want_k.is_some() && rows > 1 {
                        0
                    } else {
                        (rows - 1) * row_bytes
                    };
                    if let Some(pend) = slot.mtp_pending_h.as_mut() {
                        pend.copy_range_from(0, &self.sc.x_norm, last_h_src_off, row_bytes, &self.st).map_err(ce)?;
                    }
                    slot.mtp_pending_count = 1;
                    slot.mtp_pending_pos = pos + rows - 1;
                    if abs_rows > 0 {
                        let mtp_w = self.weights.mtp.as_ref().unwrap();
                        Self::run_mtp_rows(
                            &self.cfg,
                            &self.weights,
                            mtp_w,
                            self.rank,
                            self.ranks,
                            self.owned_lo,
                            self.owned_hi,
                            self.mqa_heads_local,
                            self.comm.as_ref(),
                            self.roce.as_ref(),
                            slot,
                            &mut self.sc,
                            &self.st,
                            &abs_toks,
                            abs_pos,
                            false,
                        )?;
                        slot.mtp_kv_len = abs_pos + abs_rows;
                    }
                } else if rows > 1 && rows <= M5_MTP_MAX_DEPTH + 1 {
                    // Verify step: snapshots saved in run_gdp_local, hidden states saved in mtp_h_ring!
                    slot.verify_start_pos = pos;
                    slot.verify_rows = rows;
                    slot.gdp_has_snaps = true;
                } else if rows == 1 {
                    if let (Some(ring), Some(pend)) = (slot.mtp_h_ring.as_ref(), slot.mtp_pending_h.as_mut()) {
                        pend.copy_range_from(0, ring, 0, row_bytes, &self.st).map_err(ce)?;
                    }
                    slot.mtp_pending_count = 1;
                    slot.mtp_pending_pos = pos;
                }
            }
            if want_k.is_some() {
                self.warmed_up = true;
            }
            lr
        };
        if used_graph && rows == 1 && self.weights.mtp.is_some() {
            let slot = &mut self.slots[slot_id];
            let row_bytes = self.cfg.dim * 2;
            if let (Some(ring), Some(pend)) = (slot.mtp_h_ring.as_ref(), slot.mtp_pending_h.as_mut()) {
                pend.copy_range_from(0, ring, 0, row_bytes, &self.st).map_err(ce)?;
            }
            slot.mtp_pending_count = 1;
            slot.mtp_pending_pos = pos;
        }

        let Some(k) = want_k else {
            return Ok(Vec::new());
        };
        self.st.sync().map_err(ce)?;

        let total = logit_rows * k;
        let mut all_ids = vec![0i32; total];
        let mut all_vals = vec![0.0f32; total];
        self.sc.topk_ids.download_range(0, &mut all_ids).map_err(ce)?;
        self.sc.topk_vals.download_range(0, &mut all_vals).map_err(ce)?;

        let mut outs = Vec::with_capacity(logit_rows);
        for r in 0..logit_rows {
            let base = r * k;
            let ids: Vec<u32> = all_ids[base..base + k].iter().map(|&id| id as u32).collect();
            let values: Vec<f32> = all_vals[base..base + k].to_vec();
            outs.push(RowOutput { ids, values });
        }
        Ok(outs)
    }

    pub fn has_mtp(&self) -> bool {
        self.weights.mtp.is_some()
    }

    pub fn mtp_depth(&self) -> usize {
        static D: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *D.get_or_init(|| {
            std::env::var("REXL3_M5_MTP_DEPTH")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(M5_MTP_MAX_DEPTH)
                .clamp(1, M5_MTP_MAX_DEPTH)
        })
    }

    /// Commit `keep` tokens from the most recent verify window, rolling back GDP state if `keep < verify_rows`.
    pub fn commit_slot(&mut self, slot_id: usize, keep: usize) {
        let Some(slot) = self.slots.get_mut(slot_id) else {
            return;
        };
        if !slot.gdp_has_snaps {
            return;
        }
        let keep = keep.clamp(1, slot.verify_rows);
        if keep < slot.verify_rows {
            let snap = keep - 1;
            for gi in 0..self.cfg.n_gdp {
                let nb_s = slot.gdp_state[gi].bytes();
                let _ = slot.gdp_state[gi].copy_range_from(0, &slot.gdp_state_snaps[snap][gi], 0, nb_s, &self.st);
                let nb_q = slot.q_conv[gi].bytes();
                let _ = slot.q_conv[gi].copy_range_from(0, &slot.q_conv_snaps[snap][gi], 0, nb_q, &self.st);
                let nb_k = slot.k_conv[gi].bytes();
                let _ = slot.k_conv[gi].copy_range_from(0, &slot.k_conv_snaps[snap][gi], 0, nb_k, &self.st);
                let nb_v = slot.v_conv[gi].bytes();
                let _ = slot.v_conv[gi].copy_range_from(0, &slot.v_conv_snaps[snap][gi], 0, nb_v, &self.st);
            }
        }
        slot.pos = slot.verify_start_pos + keep;
        let row_bytes = self.cfg.dim * 2;
        if let (Some(ring), Some(pend)) = (slot.mtp_h_ring.as_ref(), slot.mtp_pending_h.as_mut()) {
            let _ = pend.copy_range_from(0, ring, 0, keep * row_bytes, &self.st);
        }
        slot.mtp_pending_count = keep;
        slot.mtp_pending_pos = slot.verify_start_pos;
        slot.gdp_has_snaps = false;
    }

    /// Run `mtp_layers.0` on `(sc.mtp_h_in[0..rows], tokens[0..rows])` at `mtp_pos`.
    /// Leaves post-`mtp_norm` hidden state in `sc.x_norm[0..rows]`.
    /// When `want_top1` is true (single-row draft step), also computes LM head argmax in `sc.topk_ids[0]`.
    #[allow(clippy::too_many_arguments)]
    fn run_mtp_rows(
        cfg: &Mistral5Config,
        weights: &Mistral5Weights,
        mtp: &MtpWeights,
        rank: usize,
        ranks: usize,
        owned_lo: usize,
        owned_hi: usize,
        mqa_heads_local: usize,
        comm: Option<&Arc<NcclComm>>,
        roce: Option<&Arc<RoceComm>>,
        slot: &mut M5SlotState,
        sc: &mut M5Scratch,
        st: &Stream,
        tokens: &[u32],
        mtp_pos: usize,
        want_top1: bool,
    ) -> Result<(), ModelError> {
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("mtp cuda: {e}"));
        let fe = |e: gb_cuda::fp8_linear::Fp8Error| ModelError::Config(format!("mtp fp8: {e}"));
        let rows = tokens.len();
        let h = cfg.dim;
        let q_loc = mqa_heads_local * cfg.head_dim;
        let kv_out = cfg.n_kv_heads * cfg.head_dim;

        let toks_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        sc.mtp_tok_ids.upload(&toks_i32).map_err(ce)?;
        // 1. embed + rmsnorm(e) + rmsnorm(h) + concat([e, h]) -> eagle_linear
        mistral5::embed_wide(&sc.mtp_tok_ids, &weights.tok_embeddings, &mut sc.mtp_emb, rows, h, 1, cfg.vocab_size, st)
            .map_err(ce)?;
        mistral5::rmsnorm_bf16(&sc.mtp_emb, &mtp.norm_e, &mut sc.mtp_e_norm, rows, h, cfg.norm_eps, st).map_err(ce)?;
        mistral5::rmsnorm_bf16(&sc.mtp_h_in, &mtp.norm_h, &mut sc.mtp_h_norm, rows, h, cfg.norm_eps, st).map_err(ce)?;
        mistral5::concat2_bf16(&sc.mtp_e_norm, &sc.mtp_h_norm, &mut sc.mtp_cat, rows, h, h, st).map_err(ce)?;
        mtp.eagle_linear.forward_bf16(&sc.mtp_cat, &mut sc.mtp_res, rows, st).map_err(fe)?;

        // 2. Sparse MQA Attention (single-stream residual)
        mistral5::rmsnorm_bf16(&sc.mtp_res, &mtp.attn_norm, &mut sc.x_norm, rows, h, cfg.norm_eps, st).map_err(ce)?;
        mtp.w_qkvk.forward_bf16(&sc.x_norm, &mut sc.mqa_qkvk, rows, st).map_err(fe)?;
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
            &mtp.indexer.k_norm_w,
            &mtp.indexer.k_norm_b,
            &mut sc.idx_k,
            rows,
            cfg.dsa_head_dim,
            cfg.dsa_norm_eps,
            st,
        )
        .map_err(ce)?;

        let k_cache = slot.mtp_k_cache.as_mut().unwrap();
        let v_cache = slot.mtp_v_cache.as_mut().unwrap();
        let idx_k_cache = slot.mtp_idx_k_cache.as_mut().unwrap();
        mistral5::kv_write(&sc.mqa_k, &sc.mqa_v, Some(&sc.idx_k), k_cache, v_cache, Some(idx_k_cache), mtp_pos, None, rows, st)
            .map_err(ce)?;

        let need_sparse = mtp_pos + rows > cfg.dsa_topk;
        if need_sparse {
            mistral5::layernorm_bf16(
                &sc.x_norm,
                &mtp.indexer.q_input_norm_w,
                &mtp.indexer.q_input_norm_b,
                &mut sc.idx_q_in,
                rows,
                h,
                cfg.dsa_norm_eps,
                st,
            )
            .map_err(ce)?;
            mtp.indexer.wq_b.forward_bf16(&sc.idx_q_in, &mut sc.idx_q, rows, st).map_err(fe)?;
            mistral5::bf16_linear(&sc.x_norm, &mtp.indexer.weights_proj, &mut sc.idx_w, rows, h, cfg.dsa_n_heads, false, st)
                .map_err(ce)?;
            mistral5::indexer_topk(
                &sc.idx_q,
                &sc.idx_w,
                idx_k_cache,
                &mut sc.idx_scores,
                &mut sc.idx_topk,
                mtp_pos,
                None,
                mtp_pos + rows,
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
            k_cache,
            v_cache,
            tk,
            &mut sc.mqa_out,
            split_opt,
            mtp_pos,
            None,
            rows,
            mqa_heads_local,
            cfg.dsa_topk,
            st,
        )
        .map_err(ce)?;
        mtp.wo.forward_bf16(&sc.mqa_out, &mut sc.tmp_h, rows, st).map_err(fe)?;
        Self::allreduce_bf16(&mut sc.tmp_h, &mut sc.reduce_f32, comm, roce, rows * h, st)?;
        mistral5::add_bf16_inplace(&mut sc.mtp_res, &sc.tmp_h, rows * h, st).map_err(ce)?;

        // 3. Latent Routed MoE + Shared Experts (standard post-attn ffn_norm -> both routed & shared!)
        let shared_hidden_local = cfg.expert_hidden_dim / ranks;
        mistral5::rmsnorm_bf16(&sc.mtp_res, &mtp.ffn_norm, &mut sc.x_norm, rows, h, cfg.norm_eps, st).map_err(ce)?;
        mtp.down_proj.forward_bf16(&sc.x_norm, &mut sc.lat_bf16, rows, st).map_err(fe)?;
        sc.moe
            .forward_owned(
                &sc.x_norm,
                &sc.lat_bf16,
                &mtp.gate,
                &mtp.router_bias,
                &mtp.w1_table,
                &mtp.w2_table,
                rows,
                h,
                owned_lo,
                owned_hi,
                st,
            )
            .map_err(ce)?;
        let n_routed = rows * M5_LATENT_DIM;
        if let Some(c) = comm {
            sc.reduce_f32.copy_range_from(0, &sc.moe.routed_f32, 0, n_routed * 4, st).map_err(ce)?;
            Self::sum_f32_tp(&mut sc.reduce_f32, Some(c), roce, n_routed, st)?;
            mistral5::f32_to_bf16(&sc.reduce_f32, &mut sc.lat_bf16, n_routed, st).map_err(ce)?;
        } else {
            mistral5::f32_to_bf16(&sc.moe.routed_f32, &mut sc.lat_bf16, n_routed, st).map_err(ce)?;
        }
        mistral5::rmsnorm_bf16(&sc.lat_bf16, &mtp.latent_norm, &mut sc.lat_norm, rows, M5_LATENT_DIM, cfg.norm_eps, st)
            .map_err(ce)?;
        if ranks == 2 {
            let half = M5_LATENT_DIM / 2;
            mistral5::split2_bf16(&sc.lat_norm, &mut sc.lat_lo, half, &mut sc.lat_hi, half, rows, st).map_err(ce)?;
            let src_lat = if rank == 0 { &sc.lat_lo } else { &sc.lat_hi };
            mtp.up_proj.forward_bf16(src_lat, &mut sc.r_out, rows, st).map_err(fe)?;
        } else {
            mtp.up_proj.forward_bf16(&sc.lat_norm, &mut sc.r_out, rows, st).map_err(fe)?;
        }
        mtp.shared_w1.forward_bf16(&sc.x_norm, &mut sc.ffn_mid, rows, st).map_err(fe)?;
        mistral5::clamped_relu2_bf16(&mut sc.ffn_mid, rows * shared_hidden_local, cfg.clamped_relu2_scale, st).map_err(ce)?;
        mtp.shared_w2.forward_bf16(&sc.ffn_mid, &mut sc.tmp_h, rows, st).map_err(fe)?;
        mistral5::add_bf16_inplace(&mut sc.tmp_h, &sc.r_out, rows * h, st).map_err(ce)?;
        Self::allreduce_bf16(&mut sc.tmp_h, &mut sc.reduce_f32, comm, roce, rows * h, st)?;
        mistral5::add_bf16_inplace(&mut sc.mtp_res, &sc.tmp_h, rows * h, st).map_err(ce)?;

        // 4. Final MTP norm -> sc.x_norm
        mistral5::rmsnorm_bf16(&sc.mtp_res, &mtp.norm, &mut sc.x_norm, rows, h, cfg.norm_eps, st).map_err(ce)?;

        if want_top1 {
            weights.output_weight.forward_bf16(&sc.x_norm, &mut sc.logits_bf16, 1, st).map_err(fe)?;
            if let Some(c) = comm {
                mistral5::argmax_bf16(
                    &sc.logits_bf16,
                    &mut sc.idx_scores,
                    &mut sc.logits_f32,
                    &mut sc.local_topk_ids,
                    &mut sc.local_topk_vals,
                    weights.vocab_local,
                    weights.vocab_lo,
                    st,
                )
                .map_err(ce)?;
                let gbytes = 8usize;
                if let Some(r) = roce {
                    if let Some(site) = r.site_for(gbytes) {
                        mistral5::pack_topk_pairs(&sc.local_topk_ids, &sc.local_topk_vals, &mut sc.local_topk_packed, 0, 1, st)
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
                        mistral5::pack_topk_pairs(&sc.local_topk_ids, &sc.local_topk_vals, &mut sc.topk_gather, rank, 1, st)
                            .map_err(ce)?;
                        c.allgather_bytes(&mut sc.topk_gather, 0, gbytes, st).map_err(ce)?;
                    }
                } else {
                    mistral5::pack_topk_pairs(&sc.local_topk_ids, &sc.local_topk_vals, &mut sc.topk_gather, rank, 1, st)
                        .map_err(ce)?;
                    c.allgather_bytes(&mut sc.topk_gather, 0, gbytes, st).map_err(ce)?;
                }
                mistral5::merge_topk(&sc.topk_gather, &mut sc.topk_ids, &mut sc.topk_vals, 1, 1, ranks, st).map_err(ce)?;
            } else {
                mistral5::argmax_bf16(
                    &sc.logits_bf16,
                    &mut sc.idx_scores,
                    &mut sc.logits_f32,
                    &mut sc.topk_ids,
                    &mut sc.topk_vals,
                    weights.vocab_local,
                    0,
                    st,
                )
                .map_err(ce)?;
            }
        }
        Ok(())
    }

    /// Single-row MTP forward step reading token id from `sc.mtp_tok_ids[0]` and pos from `sc.mtp_pos_dev[0]`.
    /// 100% CUDA-Graph capturable (zero host uploads or syncs).
    #[allow(clippy::too_many_arguments)]
    fn run_mtp_step_dev(
        cfg: &Mistral5Config,
        weights: &Mistral5Weights,
        mtp: &MtpWeights,
        rank: usize,
        ranks: usize,
        owned_lo: usize,
        owned_hi: usize,
        mqa_heads_local: usize,
        comm: Option<&Arc<NcclComm>>,
        roce: Option<&Arc<RoceComm>>,
        slot: &mut M5SlotState,
        sc: &mut M5Scratch,
        st: &Stream,
        need_sparse: bool,
        cap_seq: usize,
    ) -> Result<(), ModelError> {
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("mtp dev cuda: {e}"));
        let fe = |e: gb_cuda::fp8_linear::Fp8Error| ModelError::Config(format!("mtp dev fp8: {e}"));
        let h = cfg.dim;
        let q_loc = mqa_heads_local * cfg.head_dim;
        let kv_out = cfg.n_kv_heads * cfg.head_dim;
        let pos_dev = Some(&sc.mtp_pos_dev);

        mistral5::embed_wide(&sc.mtp_tok_ids, &weights.tok_embeddings, &mut sc.mtp_emb, 1, h, 1, cfg.vocab_size, st)
            .map_err(ce)?;
        mistral5::rmsnorm_bf16(&sc.mtp_emb, &mtp.norm_e, &mut sc.mtp_e_norm, 1, h, cfg.norm_eps, st).map_err(ce)?;
        mistral5::rmsnorm_bf16(&sc.mtp_h_in, &mtp.norm_h, &mut sc.mtp_h_norm, 1, h, cfg.norm_eps, st).map_err(ce)?;
        mistral5::concat2_bf16(&sc.mtp_e_norm, &sc.mtp_h_norm, &mut sc.mtp_cat, 1, h, h, st).map_err(ce)?;
        mtp.eagle_linear.forward_bf16(&sc.mtp_cat, &mut sc.mtp_res, 1, st).map_err(fe)?;

        mistral5::rmsnorm_bf16(&sc.mtp_res, &mtp.attn_norm, &mut sc.x_norm, 1, h, cfg.norm_eps, st).map_err(ce)?;
        mtp.w_qkvk.forward_bf16(&sc.x_norm, &mut sc.mqa_qkvk, 1, st).map_err(fe)?;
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
            1,
            st,
        )
        .map_err(ce)?;
        mistral5::layernorm_bf16(
            &sc.idx_k_raw,
            &mtp.indexer.k_norm_w,
            &mtp.indexer.k_norm_b,
            &mut sc.idx_k,
            1,
            cfg.dsa_head_dim,
            cfg.dsa_norm_eps,
            st,
        )
        .map_err(ce)?;

        let k_cache = slot.mtp_k_cache.as_mut().unwrap();
        let v_cache = slot.mtp_v_cache.as_mut().unwrap();
        let idx_k_cache = slot.mtp_idx_k_cache.as_mut().unwrap();
        mistral5::kv_write(&sc.mqa_k, &sc.mqa_v, Some(&sc.idx_k), k_cache, v_cache, Some(idx_k_cache), 0, pos_dev, 1, st)
            .map_err(ce)?;

        if need_sparse {
            mistral5::layernorm_bf16(
                &sc.x_norm,
                &mtp.indexer.q_input_norm_w,
                &mtp.indexer.q_input_norm_b,
                &mut sc.idx_q_in,
                1,
                h,
                cfg.dsa_norm_eps,
                st,
            )
            .map_err(ce)?;
            mtp.indexer.wq_b.forward_bf16(&sc.idx_q_in, &mut sc.idx_q, 1, st).map_err(fe)?;
            mistral5::bf16_linear(&sc.x_norm, &mtp.indexer.weights_proj, &mut sc.idx_w, 1, h, cfg.dsa_n_heads, false, st)
                .map_err(ce)?;
            mistral5::indexer_topk(
                &sc.idx_q,
                &sc.idx_w,
                idx_k_cache,
                &mut sc.idx_scores,
                &mut sc.idx_topk,
                0,
                pos_dev,
                cap_seq,
                1,
                cfg.dsa_topk,
                st,
            )
            .map_err(ce)?;
        }
        let tk = if need_sparse { Some(&sc.idx_topk) } else { None };
        mistral5::mqa_attn(
            &sc.mqa_q,
            k_cache,
            v_cache,
            tk,
            &mut sc.mqa_out,
            Some(&mut sc.mqa_split),
            0,
            pos_dev,
            1,
            mqa_heads_local,
            cfg.dsa_topk,
            st,
        )
        .map_err(ce)?;
        mtp.wo.forward_bf16(&sc.mqa_out, &mut sc.tmp_h, 1, st).map_err(fe)?;
        Self::allreduce_bf16(&mut sc.tmp_h, &mut sc.reduce_f32, comm, roce, h, st)?;
        mistral5::add_bf16_inplace(&mut sc.mtp_res, &sc.tmp_h, h, st).map_err(ce)?;

        let shared_hidden_local = cfg.expert_hidden_dim / ranks;
        mistral5::rmsnorm_bf16(&sc.mtp_res, &mtp.ffn_norm, &mut sc.x_norm, 1, h, cfg.norm_eps, st).map_err(ce)?;
        mtp.down_proj.forward_bf16(&sc.x_norm, &mut sc.lat_bf16, 1, st).map_err(fe)?;
        sc.moe
            .forward_owned(
                &sc.x_norm,
                &sc.lat_bf16,
                &mtp.gate,
                &mtp.router_bias,
                &mtp.w1_table,
                &mtp.w2_table,
                1,
                h,
                owned_lo,
                owned_hi,
                st,
            )
            .map_err(ce)?;
        if let Some(c) = comm {
            sc.reduce_f32.copy_range_from(0, &sc.moe.routed_f32, 0, M5_LATENT_DIM * 4, st).map_err(ce)?;
            Self::sum_f32_tp(&mut sc.reduce_f32, Some(c), roce, M5_LATENT_DIM, st)?;
            mistral5::f32_to_bf16(&sc.reduce_f32, &mut sc.lat_bf16, M5_LATENT_DIM, st).map_err(ce)?;
        } else {
            mistral5::f32_to_bf16(&sc.moe.routed_f32, &mut sc.lat_bf16, M5_LATENT_DIM, st).map_err(ce)?;
        }
        mistral5::rmsnorm_bf16(&sc.lat_bf16, &mtp.latent_norm, &mut sc.lat_norm, 1, M5_LATENT_DIM, cfg.norm_eps, st)
            .map_err(ce)?;
        if ranks == 2 {
            let half = M5_LATENT_DIM / 2;
            mistral5::split2_bf16(&sc.lat_norm, &mut sc.lat_lo, half, &mut sc.lat_hi, half, 1, st).map_err(ce)?;
            let src_lat = if rank == 0 { &sc.lat_lo } else { &sc.lat_hi };
            mtp.up_proj.forward_bf16(src_lat, &mut sc.r_out, 1, st).map_err(fe)?;
        } else {
            mtp.up_proj.forward_bf16(&sc.lat_norm, &mut sc.r_out, 1, st).map_err(fe)?;
        }
        mtp.shared_w1.forward_bf16(&sc.x_norm, &mut sc.ffn_mid, 1, st).map_err(fe)?;
        mistral5::clamped_relu2_bf16(&mut sc.ffn_mid, shared_hidden_local, cfg.clamped_relu2_scale, st).map_err(ce)?;
        mtp.shared_w2.forward_bf16(&sc.ffn_mid, &mut sc.tmp_h, 1, st).map_err(fe)?;
        mistral5::add_bf16_inplace(&mut sc.tmp_h, &sc.r_out, h, st).map_err(ce)?;
        Self::allreduce_bf16(&mut sc.tmp_h, &mut sc.reduce_f32, comm, roce, h, st)?;
        mistral5::add_bf16_inplace(&mut sc.mtp_res, &sc.tmp_h, h, st).map_err(ce)?;

        mistral5::rmsnorm_bf16(&sc.mtp_res, &mtp.norm, &mut sc.x_norm, 1, h, cfg.norm_eps, st).map_err(ce)?;
        weights.output_weight.forward_bf16(&sc.x_norm, &mut sc.logits_bf16, 1, st).map_err(fe)?;
        if let Some(c) = comm {
            mistral5::argmax_bf16(
                &sc.logits_bf16,
                &mut sc.idx_scores,
                &mut sc.logits_f32,
                &mut sc.local_topk_ids,
                &mut sc.local_topk_vals,
                weights.vocab_local,
                weights.vocab_lo,
                st,
            )
            .map_err(ce)?;
            let gbytes = 8usize;
            if let Some(r) = roce {
                if let Some(site) = r.site_for(gbytes) {
                    mistral5::pack_topk_pairs(&sc.local_topk_ids, &sc.local_topk_vals, &mut sc.local_topk_packed, 0, 1, st)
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
                    mistral5::pack_topk_pairs(&sc.local_topk_ids, &sc.local_topk_vals, &mut sc.topk_gather, rank, 1, st)
                        .map_err(ce)?;
                    c.allgather_bytes(&mut sc.topk_gather, 0, gbytes, st).map_err(ce)?;
                }
            } else {
                mistral5::pack_topk_pairs(&sc.local_topk_ids, &sc.local_topk_vals, &mut sc.topk_gather, rank, 1, st)
                    .map_err(ce)?;
                c.allgather_bytes(&mut sc.topk_gather, 0, gbytes, st).map_err(ce)?;
            }
            mistral5::merge_topk(&sc.topk_gather, &mut sc.topk_ids, &mut sc.topk_vals, 1, 1, ranks, st).map_err(ce)?;
        } else {
            mistral5::argmax_bf16(
                &sc.logits_bf16,
                &mut sc.idx_scores,
                &mut sc.logits_f32,
                &mut sc.topk_ids,
                &mut sc.topk_vals,
                weights.vocab_local,
                0,
                st,
            )
            .map_err(ce)?;
        }
        Ok(())
    }

    /// Draft up to `max_drafts` tokens (clamped to `mtp_depth()`) for `slot_id` given the full accepted sequence `tokens`.
    pub fn mtp_draft(&mut self, slot_id: usize, tokens: &[u32], max_drafts: usize) -> Result<Option<Vec<u32>>, ModelError> {
        let Some(mtp) = self.weights.mtp.as_ref() else {
            return Ok(None);
        };
        let depth = max_drafts.min(self.mtp_depth());
        let seq_len = tokens.len();
        if depth == 0 || seq_len < 2 || seq_len + depth >= self.max_ctx {
            return Ok(None);
        }
        let slot = self.slots.get_mut(slot_id).ok_or_else(|| ModelError::Config(format!("invalid slot {slot_id}")))?;
        if slot.mtp_pending_count == 0 {
            return Ok(None);
        }
        let expected_end = slot.mtp_pending_pos + slot.mtp_pending_count;
        if expected_end != seq_len - 1 {
            return Ok(None);
        }
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("mtp draft cuda: {e}"));
        let row_bytes = self.cfg.dim * 2;
        let mtp_t0 = if prof_enabled() && self.rank == 0 { Some(std::time::Instant::now()) } else { None };

        // Step A: absorb any newly-verified bonus tokens (keep - 1 rows) with their exact backbone h!
        let n_abs = slot.mtp_pending_count - 1;
        if n_abs > 0 {
            let p0 = slot.mtp_pending_pos;
            let pend = slot.mtp_pending_h.as_ref().unwrap();
            self.sc.mtp_h_in.copy_range_from(0, pend, 0, n_abs * row_bytes, &self.st).map_err(ce)?;
            let abs_toks = &tokens[p0 + 1..p0 + 1 + n_abs];
            Self::run_mtp_rows(
                &self.cfg,
                &self.weights,
                mtp,
                self.rank,
                self.ranks,
                self.owned_lo,
                self.owned_hi,
                self.mqa_heads_local,
                self.comm.as_ref(),
                self.roce.as_ref(),
                slot,
                &mut self.sc,
                &self.st,
                abs_toks,
                p0,
                false,
            )?;
        }

        // Step B: chain `depth` autoregressive MTP draft steps in ONE single captured CUDA Graph!
        let pend = slot.mtp_pending_h.as_ref().unwrap();
        self.sc.mtp_h_in.copy_range_from(0, pend, n_abs * row_bytes, row_bytes, &self.st).map_err(ce)?;
        let base_pos = seq_len - 2;
        let cur_tok = tokens[seq_len - 1];
        let (bucket, cap_seq) = sparse_bucket_and_cap(base_pos + depth - 1, self.cfg.dsa_topk, self.max_ctx);
        let need_sparse = bucket > 0;
        let mut drafts = Vec::with_capacity(depth);
        let mut used_mtp_graph = false;

        if self.graphs_enabled && self.warmed_up {
            self.sc.mtp_tok_ids.upload(&[cur_tok as i32]).map_err(ce)?;
            self.sc.mtp_pos_dev.upload(&[base_pos as i32]).map_err(ce)?;
            let gkey = (slot_id, depth, bucket);
            if !self.mtp_chain_graphs.contains_key(&gkey) {
                let cfg = &self.cfg;
                let weights = &self.weights;
                let comm = self.comm.as_ref();
                let roce = self.roce.as_ref();
                let sc = &mut self.sc;
                let st = &self.st;
                let (rank, ranks, owned_lo, owned_hi, mqa_h) =
                    (self.rank, self.ranks, self.owned_lo, self.owned_hi, self.mqa_heads_local);
                match Graph::capture(st, || {
                    for d in 0..depth {
                        Self::run_mtp_step_dev(
                            cfg,
                            weights,
                            mtp,
                            rank,
                            ranks,
                            owned_lo,
                            owned_hi,
                            mqa_h,
                            comm,
                            roce,
                            slot,
                            sc,
                            st,
                            need_sparse,
                            cap_seq,
                        )
                        .map_err(|_| gb_cuda::CudaError(1))?;
                        mistral5::mtp_chain_advance(
                            &sc.topk_ids,
                            &mut sc.mtp_tok_ids,
                            &mut sc.mtp_pos_dev,
                            &mut sc.mtp_draft_out,
                            d,
                            d + 1 < depth,
                            &sc.x_norm,
                            &mut sc.mtp_h_in,
                            cfg.dim,
                            st,
                        )?;
                    }
                    Ok::<(), gb_cuda::CudaError>(())
                }) {
                    Ok(g) => {
                        self.mtp_chain_graphs.insert(gkey, g);
                        if self.rank == 0 {
                            eprintln!("rexl3 event=mistral5_mtp_graph_captured slot={slot_id} depth={depth} bucket={bucket} cap_seq={cap_seq}");
                        }
                    }
                    Err(e) => {
                        if self.rank == 0 {
                            eprintln!("rexl3 level=warn event=mistral5_mtp_graph_skip reason=\"{e}\"");
                        }
                    }
                }
            }
            if let Some(g) = self.mtp_chain_graphs.get(&gkey) {
                g.launch(&self.st).map_err(ce)?;
                self.st.sync().map_err(ce)?;
                let mut out_ids = [0i32; M5_MTP_MAX_DEPTH + 1];
                self.sc.mtp_draft_out.download_range(0, &mut out_ids[..depth]).map_err(ce)?;
                for d in 0..depth {
                    drafts.push(out_ids[d] as u32);
                }
                used_mtp_graph = true;
            }
        }

        if !used_mtp_graph {
            let mut tok = cur_tok;
            let mut top1 = [0i32; 1];
            for d in 0..depth {
                Self::run_mtp_rows(
                    &self.cfg,
                    &self.weights,
                    mtp,
                    self.rank,
                    self.ranks,
                    self.owned_lo,
                    self.owned_hi,
                    self.mqa_heads_local,
                    self.comm.as_ref(),
                    self.roce.as_ref(),
                    slot,
                    &mut self.sc,
                    &self.st,
                    &[tok],
                    base_pos + d,
                    true,
                )?;
                self.st.sync().map_err(ce)?;
                self.sc.topk_ids.download_range(0, &mut top1).map_err(ce)?;
                let next_tok = top1[0] as u32;
                drafts.push(next_tok);
                tok = next_tok;
                if d + 1 < depth {
                    self.sc.mtp_h_in.copy_range_from(0, &self.sc.x_norm, 0, row_bytes, &self.st).map_err(ce)?;
                }
            }
        }
        // Keep only the exact-backbone position base_pos in mtp_kv; chained steps get overwritten with exact h next round.
        slot.mtp_kv_len = base_pos + 1;
        if let Some(t0) = mtp_t0 {
            if base_pos % 20 < 3 {
                eprintln!(
                    "rexl3 event=m5_prof_mtp pos={base_pos} n_abs={n_abs} depth={depth} ms={:.3}",
                    t0.elapsed().as_micros() as f64 / 1000.0
                );
            }
        }
        Ok(Some(drafts))
    }

    /// Read full FP32 logits of row `row` (gathering across TP ranks if sharded).
    pub fn read_last_logits_row(&self, row: usize) -> Result<Vec<f32>, ModelError> {
        let ce = |e: gb_cuda::CudaError| ModelError::Config(format!("logits readback: {e}"));
        let vloc = self.weights.vocab_local;
        let byte_off = row * vloc * 4;
        if byte_off + vloc * 4 > self.sc.logits_f32.bytes() {
            return Err(ModelError::Config(format!("logits row {row} out of bounds")));
        }
        if let Some(c) = &self.comm {
            let mut full = DevBuf::alloc(self.cfg.vocab_size * 4).map_err(ce)?;
            let rank_bytes = vloc * 4;
            full.copy_range_from(self.rank * rank_bytes, &self.sc.logits_f32, byte_off, rank_bytes, &self.st).map_err(ce)?;
            c.allgather_bytes(&mut full, 0, rank_bytes, &self.st).map_err(ce)?;
            self.st.sync().map_err(ce)?;
            full.to_vec().map_err(ce)
        } else {
            let mut out = vec![0.0f32; vloc];
            self.sc.logits_f32.download_range(byte_off, &mut out).map_err(ce)?;
            Ok(out)
        }
    }
}
