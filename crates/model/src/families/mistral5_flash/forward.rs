//! GPU runtime model for Mistral 5 Flash (single-node TP=1 and multi-node TP=N over NCCL).
//!
//! Full tensor parallelism across GDP heads (40/R), MQA Q heads (32/R), Dense FFNs (22528/R),
//! Shared Experts (7168/R), Routed EXL3 Experts (512/R), and LM Head vocab (262144/R), plus
//! CUDA Graph decode (`rows == 1`) keyed by `(slot_id, sparse_bucket, top_k)`.

use super::config::{BlockKind, Mistral5Config};
use super::weights::{BlockWeights, Mistral5Weights};

pub const M5_MTP_MAX_DEPTH: usize = 3;
use crate::error::ModelError;
use gb_cuda::graph::{CaptureError, Graph};
use gb_cuda::mistral5::{self, M5_LATENT_DIM};
use gb_cuda::nccl::NcclComm;
use gb_cuda::roce::{Mode as RoceMode, RoceComm};
use gb_cuda::rt::Stream;
use gb_engine::RowOutput;
use std::sync::Arc;

use super::model::*;

impl Mistral5Model {
    /// Run `rows` contiguous tokens for `slot_id` starting at position `pos`.
    /// When `rows == 1` and `want_candidates.is_some()`, replays a captured CUDA Graph.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn profile_forward_one(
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
}
