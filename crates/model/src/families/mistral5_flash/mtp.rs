//! GPU runtime model for Mistral 5 Flash (single-node TP=1 and multi-node TP=N over NCCL).
//!
//! Full tensor parallelism across GDP heads (40/R), MQA Q heads (32/R), Dense FFNs (22528/R),
//! Shared Experts (7168/R), Routed EXL3 Experts (512/R), and LM Head vocab (262144/R), plus
//! CUDA Graph decode (`rows == 1`) keyed by `(slot_id, sparse_bucket, top_k)`.

use super::config::Mistral5Config;
use super::weights::{Mistral5Weights, MtpWeights};

pub const M5_MTP_MAX_DEPTH: usize = 3;
use crate::error::ModelError;
use gb_cuda::graph::Graph;
use gb_cuda::mistral5::{self, M5_LATENT_DIM};
use gb_cuda::nccl::NcclComm;
use gb_cuda::roce::{Mode as RoceMode, RoceComm};
use gb_cuda::rt::{DevBuf, Stream};
use std::sync::Arc;

use super::model::*;

impl Mistral5Model {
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
    pub(super) fn run_mtp_rows(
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
