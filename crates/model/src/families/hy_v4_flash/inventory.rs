//! Fail-closed `tp1v4` pack inventory: 63,253 EXL3 groups, 1,601 plain tensors,
//! and eight NVMe Engram sidecar tensors. No payload is read here.

use super::config::HyV4FlashConfig;
use std::collections::BTreeMap;

pub const EXL3_GROUPS: usize = 63_253;
pub const ROUTED_GROUPS: usize = 62_976;
pub const DFLY_GROUPS: usize = 30;
pub const PLAIN_TENSORS: usize = 1_601;
pub const HY41_EXL3_PLAIN_TENSORS: usize = 1_605;
pub const HY41_PRIMARY_TENSORS: usize = 1_968;
pub const PRIMARY_TENSORS: usize = 254_613;
pub const HY41_EXL3_PRIMARY_TENSORS: usize = 254_617;
pub const SIDECAR_TENSORS: usize = 8;
pub const ENGRAM_Q_BYTES: u64 = 63_360_615_936;
pub const ENGRAM_SCALE_BYTES: u64 = 1_320_012_832;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupKind {
    Routed,
    Trunk,
    Dfly,
    Head,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Expect {
    dtype: &'static str,
    shape: Shape,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Shape {
    Exact(Vec<usize>),
    Trellis { k: usize, n: usize },
}

#[derive(Clone, Debug)]
pub struct Expected {
    primary: BTreeMap<String, Expect>,
    /// Converter order, not lexicographic tensor-name order.
    order: Vec<String>,
    groups: BTreeMap<String, GroupKind>,
    sidecar: BTreeMap<String, Expect>,
}

impl Expected {
    pub fn new(c: &HyV4FlashConfig) -> Result<Self, String> {
        if c.dfly.enable_logit_correction || c.dfly.has_fuse012() {
            return Self::new_hy41(c);
        }
        Self::new_exl3(c)
    }

    /// Expected EXL3 primary tensor count for this config (Hy4.0 `tp1v4` = 254,613;
    /// Hy4.1 `tp1v5` with `logit_correction` + `fuse012` = 254,617).
    pub fn expected_exl3_plain_count(c: &HyV4FlashConfig) -> usize {
        let mut n = PLAIN_TENSORS;
        if c.dfly.has_fuse012() {
            n += 2;
        }
        if c.dfly.enable_logit_correction {
            // Replaces 5 `hidden_correction.*` tensors with 7 `logit_correction.*` tensors (+2).
            n += 2;
        }
        n
    }

    pub fn expected_exl3_primary_count(c: &HyV4FlashConfig) -> usize {
        4 * EXL3_GROUPS + Self::expected_exl3_plain_count(c)
    }

    /// Fail-closed EXL3 pack inventory for both Hy4.0 (`tp1v4`) and Hy4.1 (`tp1v5`, DFly2.1):
    /// 63,253 EXL3 groups, 1,601 (Hy4.0) or 1,605 (Hy4.1) plain tensors, and 8 NVMe Engram sidecar tensors.
    pub fn new_exl3(c: &HyV4FlashConfig) -> Result<Self, String> {
        let mut out = Self { primary: BTreeMap::new(), order: Vec::new(), groups: BTreeMap::new(), sidecar: BTreeMap::new() };
        let h = c.hidden;
        for line in include_str!("testdata/canonical_plain.tsv").lines() {
            let cols: Vec<&str> = line.split('\t').collect();
            let [name, dtype, dims] = cols.as_slice() else {
                return Err(format!("canonical_plain.tsv: malformed row {line:?}"));
            };
            if c.dfly.enable_logit_correction && name.starts_with("model.dfly_layers.hidden_correction.") {
                continue;
            }
            let mut shape = if *dims == "-" {
                Vec::new()
            } else {
                dims.split(',')
                    .map(|d| d.parse::<usize>().map_err(|_| format!("bad shape in {name}")))
                    .collect::<Result<Vec<_>, _>>()?
            };
            if *name == "model.dfly_layers.confidence_head.proj.weight" && c.dfly.confidence_head_with_lc {
                shape = vec![1, h + c.dfly.logit_correction_rank];
            }
            out.add_plain(name, dtype, shape)?;
        }
        if c.dfly.has_fuse012() {
            for name in ["model.dfly_layers.mtp_fusion.gate1", "model.dfly_layers.mtp_fusion.gate2"] {
                out.add_plain(name, "BF16", vec![h])?;
            }
        }
        if c.dfly.enable_logit_correction {
            let p = "model.dfly_layers.logit_correction";
            let (rank, inter, slots) =
                (c.dfly.logit_correction_rank, c.dfly.logit_correction_intermediate_size, c.dfly.logit_correction_num_slots);
            for (name, dt, shape) in [
                (format!("{p}.hidden_norm.weight"), "BF16", vec![h]),
                (format!("{p}.embed_norm.weight"), "BF16", vec![h]),
                (format!("{p}.gate_proj.weight"), "BF16", vec![inter, 2 * h]),
                (format!("{p}.up_proj.weight"), "BF16", vec![inter, 2 * h]),
                (format!("{p}.down_proj.weight"), "BF16", vec![rank, inter]),
                (format!("{p}.out_proj.weight"), "BF16", vec![c.vocab, rank]),
                (format!("{p}.slot_scale"), "BF16", vec![slots]),
            ] {
                out.add_plain(&name, dt, shape)?;
            }
        }
        for l in 1..c.layers {
            let base = format!("model.layers.{l}");
            for e in 0..c.moe.experts {
                for projection in ["gate_proj", "up_proj", "down_proj"] {
                    out.add_group(
                        format!("{base}.mlp.experts.{e}.{projection}"),
                        c.moe.latent,
                        c.moe.intermediate,
                        GroupKind::Routed,
                    )?;
                }
            }
            let heads = if c.layer_types[l] == "deepseek_sparse_attention" { c.heads } else { c.swa_heads };
            let q_width = heads * (c.qk_nope + c.qk_rope);
            for (suffix, k, n) in [
                ("self_attn.q_b_proj", c.q_rank, q_width),
                ("self_attn.linear_gate", c.hidden, q_width),
                ("self_attn.o_proj", q_width, c.hidden),
                ("mlp.shared_experts.gate_proj", c.hidden, c.moe.intermediate),
                ("mlp.shared_experts.up_proj", c.hidden, c.moe.intermediate),
                ("mlp.shared_experts.down_proj", c.moe.intermediate, c.hidden),
            ] {
                out.add_group(format!("{base}.{suffix}"), k, n, GroupKind::Trunk)?;
            }
        }
        for j in 0..c.dfly.layers {
            let base = format!("model.dfly_layers.{j}");
            let q_width = c.heads * (c.qk_nope + c.qk_rope);
            let intermediate = 3 * c.hidden;
            for (suffix, k, n) in [
                ("self_attn.q_b_proj", c.q_rank, q_width),
                ("self_attn.linear_gate", c.hidden, q_width),
                ("self_attn.o_proj", q_width, c.hidden),
                ("mlp.gate_proj", c.hidden, intermediate),
                ("mlp.up_proj", c.hidden, intermediate),
                ("mlp.down_proj", intermediate, c.hidden),
            ] {
                out.add_group(format!("{base}.{suffix}"), k, n, GroupKind::Dfly)?;
            }
        }
        out.add_group("lm_head".into(), c.hidden, c.vocab, GroupKind::Head)?;
        for (i, layer) in c.engram.zero_based_layers().into_iter().enumerate() {
            let name = format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight");
            out.add_sidecar(name.clone(), "F8_E4M3", vec![c.engram.table_rows[i], c.engram.head_dim])?;
            out.add_sidecar(format!("{name}.scale_bf16"), "BF16", vec![c.engram.table_rows[i], 1])?;
        }
        let want_plain = Self::expected_exl3_plain_count(c);
        let want_primary = Self::expected_exl3_primary_count(c);
        if out.group_count() != EXL3_GROUPS || out.plain_count() != want_plain || out.primary_len() != want_primary {
            return Err(format!(
                "config implies {} groups, {} plain and {} primary tensors; expected {EXL3_GROUPS}, {want_plain}, {want_primary}",
                out.group_count(),
                out.plain_count(),
                out.primary_len()
            ));
        }
        Ok(out)
    }

    /// The Hy4.1-flash (DFly2.1) checkpoint layout: every tensor is a plain BF16/F32/I32 tensor (the BF16 source
    /// checkpoint has 1,968 tensors, with stacked MoE expert weights and BF16 Engram tables in the primary shards).
    fn new_hy41(c: &HyV4FlashConfig) -> Result<Self, String> {
        let mut out = Self { primary: BTreeMap::new(), order: Vec::new(), groups: BTreeMap::new(), sidecar: BTreeMap::new() };
        let (h, v, l_total) = (c.hidden, c.vocab, c.layers);
        let d = &c.dfly;
        let dfly_inter = 3 * h;
        let qk = c.qk_nope + c.qk_rope;
        for j in 0..d.layers {
            let p = format!("model.dfly_layers.{j}");
            let qwidth = c.heads * qk;
            let kvb = c.heads * (c.qk_nope + c.v_head);
            for (name, dt, shape) in [
                (format!("{p}.input_layernorm.weight"), "BF16", vec![h]),
                (format!("{p}.post_attention_layernorm.weight"), "BF16", vec![h]),
                (format!("{p}.self_attn.kv_a_layernorm.weight"), "BF16", vec![c.kv_rank]),
                (format!("{p}.self_attn.kv_a_proj_with_mqa.weight"), "BF16", vec![c.kv_rank + c.qk_rope, h]),
                (format!("{p}.self_attn.kv_b_proj.weight"), "BF16", vec![kvb, c.kv_rank]),
                (format!("{p}.self_attn.learnable_sink_param"), "BF16", vec![c.heads]),
                (format!("{p}.self_attn.linear_gate.weight"), "BF16", vec![qwidth, h]),
                (format!("{p}.self_attn.o_proj.weight"), "BF16", vec![h, qwidth]),
                (format!("{p}.self_attn.post_proj_norm.weight"), "BF16", vec![h]),
                (format!("{p}.self_attn.q_a_layernorm.weight"), "BF16", vec![c.q_rank]),
                (format!("{p}.self_attn.q_a_proj.weight"), "BF16", vec![c.q_rank, h]),
                (format!("{p}.self_attn.q_b_proj.weight"), "BF16", vec![qwidth, c.q_rank]),
                (format!("{p}.mlp.gate_proj.weight"), "BF16", vec![dfly_inter, h]),
                (format!("{p}.mlp.up_proj.weight"), "BF16", vec![dfly_inter, h]),
                (format!("{p}.mlp.down_proj.weight"), "BF16", vec![h, dfly_inter]),
            ] {
                out.add_plain(&name, dt, shape)?;
            }
        }
        let p = "model.dfly_layers.mtp_fusion";
        for (name, dt, shape) in [
            (format!("{p}.enorm.weight"), "BF16", vec![h]),
            (format!("{p}.hnorm.weight"), "BF16", vec![h]),
            (format!("{p}.eh_proj.weight"), "BF16", vec![h, 2 * h]),
            (format!("{p}.gate"), "BF16", vec![h]),
        ] {
            out.add_plain(&name, dt, shape)?;
        }
        if d.has_fuse012() {
            for name in [format!("{p}.gate1"), format!("{p}.gate2")] {
                out.add_plain(&name, "BF16", vec![h])?;
            }
        }
        out.add_plain("model.dfly_layers.final_norm.weight", "BF16", vec![h])?;
        if d.enable_logit_correction {
            let p = "model.dfly_layers.logit_correction";
            let (rank, inter, slots) =
                (d.logit_correction_rank, d.logit_correction_intermediate_size, d.logit_correction_num_slots);
            for (name, dt, shape) in [
                (format!("{p}.hidden_norm.weight"), "BF16", vec![h]),
                (format!("{p}.embed_norm.weight"), "BF16", vec![h]),
                (format!("{p}.gate_proj.weight"), "BF16", vec![inter, 2 * h]),
                (format!("{p}.up_proj.weight"), "BF16", vec![inter, 2 * h]),
                (format!("{p}.down_proj.weight"), "BF16", vec![rank, inter]),
                (format!("{p}.out_proj.weight"), "BF16", vec![v, rank]),
                (format!("{p}.slot_scale"), "BF16", vec![slots]),
            ] {
                out.add_plain(&name, dt, shape)?;
            }
        }
        let p = "model.dfly_layers.confidence_head.proj";
        let conf_in = if d.confidence_head_with_lc { h + d.logit_correction_rank } else { h };
        out.add_plain(&format!("{p}.weight"), "BF16", vec![1, conf_in])?;
        out.add_plain(&format!("{p}.bias"), "BF16", vec![1])?;
        out.add_plain("model.embed_tokens.weight", "BF16", vec![v, h])?;
        out.add_plain("model.norm.weight", "BF16", vec![h])?;
        out.add_plain("lm_head.weight", "BF16", vec![v, h])?;
        out.add_plain("model.hc_head.hc_head_fn", "F32", vec![c.ihc.streams, c.ihc.streams * h])?;
        out.add_plain("model.hc_head.hc_head_base", "F32", vec![c.ihc.streams])?;
        out.add_plain("model.hc_head.hc_head_scale", "F32", vec![1])?;
        for l in 0..l_total {
            let p = format!("model.layers.{l}");
            for (name, dt, shape) in [
                (format!("{p}.input_layernorm.weight"), "BF16", vec![h]),
                (format!("{p}.post_attention_layernorm.weight"), "BF16", vec![h]),
                (format!("{p}.hc_attn_layer.hc_pre.hc_fn"), "F32", vec![2 * c.ihc.streams, c.ihc.streams * h]),
                (format!("{p}.hc_attn_layer.hc_pre.hc_base"), "F32", vec![2 * c.ihc.streams]),
                (format!("{p}.hc_attn_layer.hc_pre.hc_scale"), "F32", vec![2]),
                (format!("{p}.hc_mlp_layer.hc_pre.hc_fn"), "F32", vec![2 * c.ihc.streams, c.ihc.streams * h]),
                (format!("{p}.hc_mlp_layer.hc_pre.hc_base"), "F32", vec![2 * c.ihc.streams]),
                (format!("{p}.hc_mlp_layer.hc_pre.hc_scale"), "F32", vec![2]),
            ] {
                out.add_plain(&name, dt, shape)?;
            }
            let sparse = c.layer_types[l] == "deepseek_sparse_attention";
            let heads = if sparse { c.heads } else { c.swa_heads };
            let qwidth = heads * qk;
            let kvb = heads * (c.qk_nope + c.v_head);
            let a = format!("{p}.self_attn");
            for (name, dt, shape) in [
                (format!("{a}.q_a_proj.weight"), "BF16", vec![c.q_rank, h]),
                (format!("{a}.q_a_layernorm.weight"), "BF16", vec![c.q_rank]),
                (format!("{a}.q_b_proj.weight"), "BF16", vec![qwidth, c.q_rank]),
                (format!("{a}.kv_a_proj_with_mqa.weight"), "BF16", vec![c.kv_rank + c.qk_rope, h]),
                (format!("{a}.kv_a_layernorm.weight"), "BF16", vec![c.kv_rank]),
                (format!("{a}.kv_b_proj.weight"), "BF16", vec![kvb, c.kv_rank]),
                (format!("{a}.linear_gate.weight"), "BF16", vec![qwidth, h]),
                (format!("{a}.o_proj.weight"), "BF16", vec![h, qwidth]),
                (format!("{a}.learnable_sink_param"), "F32", vec![heads]),
                (format!("{a}.post_proj_norm.weight"), "BF16", vec![h]),
            ] {
                out.add_plain(&name, dt, shape)?;
            }
            if sparse {
                let ix = format!("{a}.compressed_indexer");
                for (name, dt, shape) in [
                    (format!("{ix}.query_projection.weight"), "BF16", vec![c.ix_heads * c.ix_head_dim, c.q_rank]),
                    (format!("{ix}.token_key_projection.weight"), "BF16", vec![c.ix_head_dim, h]),
                    (format!("{ix}.token_key_norm.weight"), "BF16", vec![c.ix_head_dim]),
                    (format!("{ix}.head_weight_projection.weight"), "BF16", vec![c.ix_heads, h]),
                    (format!("{ix}.key_gate_projection.weight"), "F32", vec![c.ix_head_dim, c.ix_head_dim]),
                    (format!("{ix}.key_value_projection.weight"), "F32", vec![c.ix_head_dim, c.ix_head_dim]),
                    (format!("{ix}.key_norm.weight"), "F32", vec![c.ix_head_dim]),
                    (format!("{ix}.intra_group_ape"), "F32", vec![4, c.ix_head_dim]),
                ] {
                    out.add_plain(&name, dt, shape)?;
                }
            }
            let m = format!("{p}.mlp");
            if l == 0 {
                for (name, dt, shape) in [
                    (format!("{m}.gate_proj.weight"), "BF16", vec![c.dense_intermediate, h]),
                    (format!("{m}.up_proj.weight"), "BF16", vec![c.dense_intermediate, h]),
                    (format!("{m}.down_proj.weight"), "BF16", vec![h, c.dense_intermediate]),
                    (format!("{m}.post_fc2_norm.weight"), "BF16", vec![h]),
                ] {
                    out.add_plain(&name, dt, shape)?;
                }
            } else {
                let (experts, latent, mi) = (c.moe.experts, c.moe.latent, c.moe.intermediate);
                for (name, dt, shape) in [
                    (format!("{m}.gate.weight"), "BF16", vec![experts, h]),
                    (format!("{m}.gate.e_score_correction_bias"), "F32", vec![experts]),
                    (format!("{m}.experts.gate_up_proj"), "BF16", vec![experts, 2 * mi, latent]),
                    (format!("{m}.experts.down_proj"), "BF16", vec![experts, latent, mi]),
                    (format!("{m}.routed_expert_down_proj.weight"), "BF16", vec![latent, h]),
                    (format!("{m}.routed_expert_up_proj.weight"), "BF16", vec![h, latent]),
                    (format!("{m}.shared_experts.gate_proj.weight"), "BF16", vec![mi, h]),
                    (format!("{m}.shared_experts.up_proj.weight"), "BF16", vec![mi, h]),
                    (format!("{m}.shared_experts.down_proj.weight"), "BF16", vec![h, mi]),
                    (format!("{m}.combine_output_norm.weight"), "BF16", vec![h]),
                ] {
                    out.add_plain(&name, dt, shape)?;
                }
            }
        }
        for (i, &layer) in c.engram.zero_based_layers().iter().enumerate() {
            let e = format!("model.layers.{layer}.engram_layer");
            let width = c.engram.max_ngram_size.saturating_sub(1) * c.engram.heads_per_ngram * c.engram.head_dim;
            for cc in 0..4 {
                for (name, dt, shape) in [
                    (format!("{e}.key_projs.{cc}.weight"), "BF16", vec![h, width]),
                    (format!("{e}.key_projs.{cc}.bias"), "BF16", vec![h]),
                    (format!("{e}.norm_key.{cc}.weight"), "BF16", vec![h]),
                    (format!("{e}.norm_query.{cc}.weight"), "BF16", vec![h]),
                    (format!("{e}.unified_per_hc_scales.{cc}"), "BF16", vec![h]),
                ] {
                    out.add_plain(&name, dt, shape)?;
                }
            }
            for hd in 0..16 {
                out.add_plain(&format!("{e}.lookup_per_head_norms.{hd}.weight"), "BF16", vec![c.engram.head_dim])?;
            }
            out.add_plain(&format!("{e}.lookup_table"), "I32", vec![v - 14])?;
            out.add_plain(
                &format!("{e}.multi_head_embedding.embedding.weight"),
                "BF16",
                vec![c.engram.table_rows[i], c.engram.head_dim],
            )?;
            out.add_plain(&format!("{e}.unified_pre_gamma"), "BF16", vec![h])?;
            out.add_plain(&format!("{e}.value_proj.weight"), "BF16", vec![h, width])?;
            out.add_plain(&format!("{e}.value_proj.bias"), "BF16", vec![h])?;
        }
        let vc = &c.vision;
        let vh = vc.hidden;
        out.add_plain("vit.embeddings.patch_embedding.weight", "BF16", vec![vh, vc.channels, vc.patch_size, vc.patch_size])?;
        out.add_plain("vit.embeddings.patch_embedding.bias", "BF16", vec![vh])?;
        out.add_plain("vit.embeddings.position_embedding.weight", "BF16", vec![vc.max_vit_seq_len + 1, vh])?;
        for l in 0..vc.layers {
            let p = format!("vit.layers.{l}");
            for nm in ["input_layernorm", "post_attention_layernorm"] {
                out.add_plain(&format!("{p}.{nm}.weight"), "BF16", vec![vh])?;
                out.add_plain(&format!("{p}.{nm}.bias"), "BF16", vec![vh])?;
            }
            for pr in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                out.add_plain(&format!("{p}.self_attn.{pr}.weight"), "BF16", vec![vh, vh])?;
                out.add_plain(&format!("{p}.self_attn.{pr}.bias"), "BF16", vec![vh])?;
            }
            out.add_plain(&format!("{p}.mlp.dense_h_to_4h.weight"), "BF16", vec![vc.intermediate, vh])?;
            out.add_plain(&format!("{p}.mlp.dense_h_to_4h.bias"), "BF16", vec![vc.intermediate])?;
            out.add_plain(&format!("{p}.mlp.dense_4h_to_h.weight"), "BF16", vec![vh, vc.intermediate])?;
            out.add_plain(&format!("{p}.mlp.dense_4h_to_h.bias"), "BF16", vec![vh])?;
        }
        out.add_plain("vit.perceive.image_newline", "BF16", vec![vc.out_hidden])?;
        out.add_plain("vit.perceive.norm.weight", "BF16", vec![vh])?;
        out.add_plain(
            "vit.perceive.proj.0.weight",
            "BF16",
            vec![vh * vc.merge_size * vc.merge_size, vh, vc.merge_size, vc.merge_size],
        )?;
        out.add_plain("vit.perceive.proj.0.bias", "BF16", vec![vh * vc.merge_size * vc.merge_size])?;
        out.add_plain("vit.perceive.proj.2.weight", "BF16", vec![vc.out_hidden, vh * vc.merge_size * vc.merge_size, 1, 1])?;
        out.add_plain("vit.perceive.proj.2.bias", "BF16", vec![vc.out_hidden])?;
        if out.primary_len() != HY41_PRIMARY_TENSORS {
            return Err(format!(
                "config implies {} Hy4.1 primary tensors; the checkpoint has {HY41_PRIMARY_TENSORS}",
                out.primary_len()
            ));
        }
        Ok(out)
    }

    fn insert(map: &mut BTreeMap<String, Expect>, name: String, dtype: &'static str, shape: Shape) -> Result<(), String> {
        if map.insert(name.clone(), Expect { dtype, shape }).is_some() {
            return Err(format!("inventory generator emitted `{name}` twice"));
        }
        Ok(())
    }

    fn add_plain(&mut self, name: &str, dtype: &'static str, shape: Vec<usize>) -> Result<(), String> {
        Self::insert(&mut self.primary, name.into(), dtype, Shape::Exact(shape))?;
        self.order.push(name.into());
        Ok(())
    }

    fn add_sidecar(&mut self, name: String, dtype: &'static str, shape: Vec<usize>) -> Result<(), String> {
        Self::insert(&mut self.sidecar, name, dtype, Shape::Exact(shape))
    }

    fn add_group(&mut self, prefix: String, k: usize, n: usize, kind: GroupKind) -> Result<(), String> {
        if k % 16 != 0 || n % 16 != 0 {
            return Err(format!("{prefix}: EXL3 K/N must be multiples of 16, got {k}/{n}"));
        }
        if self.groups.insert(prefix.clone(), kind).is_some() {
            return Err(format!("inventory generator emitted group `{prefix}` twice"));
        }
        for (part, dtype, shape) in [
            ("trellis", "I16", Shape::Trellis { k, n }),
            ("suh", "F16", Shape::Exact(vec![k])),
            ("svh", "F16", Shape::Exact(vec![n])),
            ("mul1", "I32", Shape::Exact(vec![])),
        ] {
            let name = format!("{prefix}.{part}");
            Self::insert(&mut self.primary, name.clone(), dtype, shape)?;
            self.order.push(name);
        }
        Ok(())
    }

    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    pub fn plain_count(&self) -> usize {
        self.primary.len() - 4 * self.groups.len()
    }

    pub fn primary_len(&self) -> usize {
        self.primary.len()
    }

    pub fn sidecar_len(&self) -> usize {
        self.sidecar.len()
    }

    pub fn routed_group_count(&self) -> usize {
        self.groups.values().filter(|&&k| k == GroupKind::Routed).count()
    }

    pub fn dfly_group_count(&self) -> usize {
        self.groups.values().filter(|&&k| k == GroupKind::Dfly).count()
    }

    pub fn new_with_mode(c: &HyV4FlashConfig, mode: super::dfly::DflyMode) -> Result<Self, String> {
        let mut out = Self::new_exl3(c)?;
        if mode == super::dfly::DflyMode::Plain && !out.groups.is_empty() {
            for j in 0..c.dfly.layers {
                let base = format!("model.dfly_layers.{j}");
                let q_width = c.heads * (c.qk_nope + c.qk_rope);
                let intermediate = 3 * c.hidden;
                for (suffix, k, n) in [
                    ("self_attn.q_b_proj", c.q_rank, q_width),
                    ("self_attn.linear_gate", c.hidden, q_width),
                    ("self_attn.o_proj", q_width, c.hidden),
                    ("mlp.gate_proj", c.hidden, intermediate),
                    ("mlp.up_proj", c.hidden, intermediate),
                    ("mlp.down_proj", intermediate, c.hidden),
                ] {
                    let prefix = format!("{base}.{suffix}");
                    if out.groups.remove(&prefix).is_none() {
                        return Err(format!("missing generated DFly group {prefix}"));
                    }
                    for part in ["trellis", "suh", "svh", "mul1"] {
                        let name = format!("{prefix}.{part}");
                        if out.primary.remove(&name).is_none() {
                            return Err(format!("missing generated DFly part {name}"));
                        }
                        out.order.retain(|x| x != &name);
                    }
                    out.add_plain(&format!("{prefix}.weight"), "BF16", vec![n, k])?;
                }
            }
        }
        Ok(out)
    }

    pub fn primary_rows(&self, shard: u32) -> Vec<Row> {
        self.order
            .iter()
            .map(|name| (name, &self.primary[name]))
            .map(|(name, x)| {
                let shape = match &x.shape {
                    Shape::Exact(dims) => dims.clone(),
                    Shape::Trellis { k, n } => vec![k / 16, n / 16, 48], // synthetic 3-bit rows
                };
                Row::new(name.clone(), x.dtype, shape, shard)
            })
            .collect()
    }

    pub fn sidecar_rows(&self) -> Vec<Row> {
        self.sidecar
            .iter()
            .enumerate()
            .map(|(i, (name, x))| {
                let Shape::Exact(dims) = &x.shape else { unreachable!("sidecars have exact shapes") };
                Row::new(name.clone(), x.dtype, dims.clone(), (i / 4 + 1) as u32)
            })
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub shard: u32,
    pub bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackInventory {
    pub primary: BTreeMap<String, TensorInfo>,
    pub sidecar: BTreeMap<String, TensorInfo>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub shard: u32,
    pub bytes: u64,
}

impl Row {
    pub fn new(name: impl Into<String>, dtype: impl Into<String>, shape: Vec<usize>, shard: u32) -> Self {
        let dtype = dtype.into();
        let bytes = shape.iter().product::<usize>() as u64 * elem_bytes(&dtype).unwrap_or(0);
        Self { name: name.into(), dtype, shape, shard, bytes }
    }
}

pub fn elem_bytes(dtype: &str) -> Option<u64> {
    match dtype {
        "F64" | "I64" | "U64" => Some(8),
        "F32" | "I32" | "U32" => Some(4),
        "BF16" | "F16" | "I16" | "U16" => Some(2),
        "F8_E4M3" | "F8_E5M2" | "F8_E8M0" | "I8" | "U8" | "BOOL" => Some(1),
        _ => None,
    }
}

impl PackInventory {
    pub fn from_rows(c: &HyV4FlashConfig, primary: Vec<Row>, sidecar: Vec<Row>) -> Result<Self, String> {
        Self::from_rows_with_mode(c, primary, sidecar, super::dfly::DflyMode::Exl3)
    }

    pub fn from_rows_with_mode(
        c: &HyV4FlashConfig,
        primary: Vec<Row>,
        sidecar: Vec<Row>,
        mode: super::dfly::DflyMode,
    ) -> Result<Self, String> {
        let expected = if !primary.iter().any(|r| r.name.ends_with(".trellis"))
            && (c.dfly.enable_logit_correction || c.dfly.has_fuse012())
        {
            Expected::new(c)?
        } else {
            Expected::new_with_mode(c, mode)?
        };
        Ok(Self {
            primary: match_rows("primary", &expected.primary, primary)?,
            sidecar: match_rows("Engram sidecar", &expected.sidecar, sidecar)?,
        })
    }
}

fn match_rows(label: &str, expected: &BTreeMap<String, Expect>, rows: Vec<Row>) -> Result<BTreeMap<String, TensorInfo>, String> {
    let mut actual = BTreeMap::new();
    let mut problems = Vec::new();
    for row in rows {
        let name = row.name.clone();
        let Some(x) = expected.get(&name) else {
            problems.push(format!("{name}: unexpected {label} tensor"));
            continue;
        };
        let shape_ok = match &x.shape {
            Shape::Exact(dims) => *dims == row.shape,
            Shape::Trellis { k, n } => {
                row.shape.len() == 3
                    && row.shape[0] == k / 16
                    && row.shape[1] == n / 16
                    && row.shape[2] % 16 == 0
                    && (16..=128).contains(&row.shape[2])
            }
        };
        let expected_bytes = row.shape.iter().product::<usize>() as u64 * elem_bytes(&x.dtype).unwrap_or(0);
        if row.dtype != x.dtype || !shape_ok || row.bytes != expected_bytes {
            problems.push(format!(
                "{name}: got {} {:?} ({} B), expected {} {:?} ({expected_bytes} B)",
                row.dtype, row.shape, row.bytes, x.dtype, x.shape
            ));
        }
        let info = TensorInfo { dtype: row.dtype, shape: row.shape, shard: row.shard, bytes: row.bytes };
        if actual.insert(name.clone(), info).is_some() {
            problems.push(format!("{name}: duplicate {label} tensor"));
        }
    }
    for name in expected.keys().filter(|name| !actual.contains_key(*name)) {
        problems.push(format!("{name}: missing {label} tensor"));
    }
    if !problems.is_empty() {
        problems.sort();
        return Err(format!(
            "Hy4 Flash {label} inventory refused ({} problems): {}{}",
            problems.len(),
            problems.iter().take(8).cloned().collect::<Vec<_>>().join("; "),
            if problems.len() > 8 { "; ..." } else { "" }
        ));
    }
    Ok(actual)
}

impl PackInventory {
    /// Scan real safetensors headers and fail closed on every missing,
    /// unexpected, malformed, wrongly shaped or wrongly typed tensor.
    pub fn from_checkpoint(root: &std::path::Path) -> Result<Self, String> {
        use gb_exl3::checkpoint::{scan_indexed, Entry};
        let ck = scan_indexed(root, true).map_err(|e| format!("{}: {e}", root.display()))?;
        let files: Vec<String> = ck.files().map(str::to_string).collect();
        if !ck.bad.is_empty() || !ck.issues.is_empty() {
            return Err(format!("HY4-Flash checkpoint scan refused: {:?}; {:?}", ck.bad, ck.issues));
        }
        let shard = |e: &Entry| {
            files.iter().position(|f| f == &e.file).map(|v| v as u32 + 1).ok_or_else(|| format!("{} not scanned", e.file))
        };
        let mut rows = Vec::new();
        for (name, e) in &ck.plain {
            rows.push(Row::new(name, &e.dtype, e.shape.clone(), shard(e)?));
        }
        for (prefix, g) in &ck.groups {
            if g.codebook != gb_exl3::Codebook::Mul1 || g.in_scales != "suh" || g.out_scales != "svh" || g.bias {
                return Err(format!("{prefix}: only bias-free mul1/suh/svh groups are loadable"));
            }
            for part in ["trellis", "suh", "svh", "mul1"] {
                let name = format!("{prefix}.{part}");
                let e = ck.part(&name).ok_or_else(|| format!("{name} missing"))?;
                rows.push(Row::new(name, &e.dtype, e.shape.clone(), shard(e)?));
            }
        }
        let config = HyV4FlashConfig::from_dir(root)?;
        if ck.groups.is_empty() && (config.dfly.enable_logit_correction || config.dfly.has_fuse012()) {
            // Plain BF16 Hy4.1-flash source checkpoint (Engram tables sit in the primary shards).
            let expected = Expected::new(&config)?;
            let primary = match_rows("primary", &expected.primary, rows)?;
            let sidecar = match_rows("Engram sidecar", &expected.sidecar, Vec::new())?;
            return Ok(Self { primary, sidecar });
        }
        let mode = if ck.groups.contains_key("model.dfly_layers.0.self_attn.q_b_proj") {
            super::dfly::DflyMode::Exl3
        } else {
            super::dfly::DflyMode::Plain
        };
        let expected = Expected::new_with_mode(&config, mode)?;
        let primary = match_rows("primary", &expected.primary, rows)?;
        let mut sidecar_rows = Vec::new();
        for (slot, &layer) in [1usize, 11, 21, 31].iter().enumerate() {
            let shard = slot / 2 + 1;
            let path = root.join(format!("engram-0000{shard}-of-00002.safetensors"));
            let (_header, map) = gb_exl3::checkpoint::read_header(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            if map.len() != 4 {
                return Err(format!("{}: expected four tensors", path.display()));
            }
            let base = format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight");
            for (name, dtype, shape) in [
                (base.clone(), "F8_E4M3", vec![config.engram.table_rows[slot], 96]),
                (format!("{base}.scale_bf16"), "BF16", vec![config.engram.table_rows[slot], 1]),
            ] {
                let value = map.get(&name).ok_or_else(|| format!("{}: missing {name}", path.display()))?;
                let got_dtype = value.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
                let got_shape: Vec<usize> = value
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .ok_or("missing Engram shape")?
                    .iter()
                    .map(|v| v.as_u64().map(|v| v as usize).ok_or("bad Engram shape"))
                    .collect::<Result<_, _>>()?;
                let offsets = value.get("data_offsets").and_then(|v| v.as_array()).ok_or("missing Engram offsets")?;
                if got_dtype != dtype || got_shape != shape || offsets.len() != 2 {
                    return Err(format!("{}: bad Engram tensor {name}", path.display()));
                }
                let (a, b) = (offsets[0].as_u64().ok_or("bad Engram offset")?, offsets[1].as_u64().ok_or("bad Engram offset")?);
                if b < a || b - a != shape.iter().product::<usize>() as u64 * elem_bytes(dtype).unwrap() {
                    return Err(format!("{}: bad Engram extent for {name}", path.display()));
                }
                sidecar_rows.push(Row::new(name, dtype, shape, shard as u32));
            }
        }
        let sidecar = match_rows("Engram sidecar", &expected.sidecar, sidecar_rows)?;
        Ok(Self { primary, sidecar })
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    const CONFIG: &str = include_str!("testdata/config.json");

    fn config() -> HyV4FlashConfig {
        HyV4FlashConfig::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap()
    }

    #[test]
    fn plain_dfly_fallback_replaces_thirty_groups_with_thirty_plain_weights() {
        let c = config();
        let expected = Expected::new_with_mode(&c, super::super::dfly::DflyMode::Plain).unwrap();
        assert_eq!(expected.group_count(), EXL3_GROUPS - DFLY_GROUPS);
        assert_eq!(expected.dfly_group_count(), 0);
        assert_eq!(expected.plain_count(), PLAIN_TENSORS + DFLY_GROUPS);
        assert_eq!(expected.primary_len(), PRIMARY_TENSORS - 3 * DFLY_GROUPS);
        let rows = expected.primary_rows(3);
        let inventory =
            PackInventory::from_rows_with_mode(&c, rows, expected.sidecar_rows(), super::super::dfly::DflyMode::Plain).unwrap();
        assert_eq!(inventory.primary.len(), PRIMARY_TENSORS - 3 * DFLY_GROUPS);
    }

    #[test]
    fn hy41_inventory_matches_all_1968_checkpoint_tensor_names_and_shapes() {
        let c = HyV4FlashConfig::from_json(&serde_json::from_str(include_str!("testdata/config_hy41.json")).unwrap()).unwrap();
        let expected = Expected::new(&c).unwrap();
        assert_eq!(expected.primary_len(), 1_968);
        assert_eq!(expected.group_count(), 0);
        assert_eq!(expected.sidecar_len(), 0);
        let manifest = include_str!("testdata/hy41_tensors.tsv");
        let mut checked = 0usize;
        for line in manifest.lines() {
            let cols: Vec<&str> = line.split('\t').collect();
            let [name, dtype, dims] = cols.as_slice() else { panic!("malformed manifest row {line:?}") };
            let x = expected.primary.get(*name).unwrap_or_else(|| panic!("inventory lacks {name}"));
            assert_eq!(x.dtype, *dtype, "{name} dtype");
            let shape: Vec<usize> = dims.split(',').map(|d| d.parse().unwrap()).collect();
            assert_eq!(x.shape, Shape::Exact(shape), "{name} shape");
            checked += 1;
        }
        assert_eq!(checked, 1_968);
        let rows = expected.primary_rows(0);
        let inventory = PackInventory::from_rows(&c, rows, expected.sidecar_rows()).unwrap();
        assert_eq!(inventory.primary.len(), 1_968);
        assert_eq!(inventory.sidecar.len(), 0);
    }

    #[test]
    fn canonical_inventory_has_the_tp1v4_census() {
        let c = config();
        let expected = Expected::new(&c).unwrap();
        assert_eq!(expected.group_count(), 63_253);
        assert_eq!(expected.plain_count(), 1_601);
        assert_eq!(expected.primary_len(), 254_613);
        assert_eq!(expected.sidecar_len(), 8);
        assert_eq!(expected.routed_group_count(), 62_976);
        assert_eq!(expected.dfly_group_count(), 30);
    }

    #[test]
    fn full_primary_and_sidecar_rows_match_and_account_for_payload_bytes() {
        let c = config();
        let expected = Expected::new(&c).unwrap();
        let primary = expected.primary_rows(7);
        let sidecar = expected.sidecar_rows();
        assert_eq!(primary.len(), PRIMARY_TENSORS);
        assert_eq!(sidecar.len(), SIDECAR_TENSORS);
        assert_eq!(sidecar.iter().filter(|r| r.dtype == "F8_E4M3").map(|r| r.bytes).sum::<u64>(), ENGRAM_Q_BYTES);
        assert_eq!(sidecar.iter().filter(|r| r.dtype == "BF16").map(|r| r.bytes).sum::<u64>(), ENGRAM_SCALE_BYTES);
        let inventory = PackInventory::from_rows(&c, primary, sidecar).unwrap();
        assert_eq!(inventory.primary.len(), PRIMARY_TENSORS);
        assert_eq!(inventory.sidecar.len(), SIDECAR_TENSORS);
        assert!(inventory.primary.values().all(|t| t.shard == 7));
        let shards: Vec<u32> = inventory.sidecar.values().map(|t| t.shard).collect();
        assert_eq!(shards.iter().filter(|&&s| s == 1).count(), 4);
        assert_eq!(shards.iter().filter(|&&s| s == 2).count(), 4);
    }

    #[test]
    fn routed_expert_units_are_numeric_and_gate_up_down_atomic() {
        let c = config();
        let expected = Expected::new(&c).unwrap();
        let names: Vec<String> = expected
            .primary_rows(0)
            .into_iter()
            .map(|r| r.name)
            .filter(|n| n.starts_with("model.layers.1.mlp.experts."))
            .take(26)
            .collect();
        let mut want = Vec::new();
        for e in [0, 1] {
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                for part in ["trellis", "suh", "svh", "mul1"] {
                    want.push(format!("model.layers.1.mlp.experts.{e}.{projection}.{part}"));
                }
            }
        }
        want.push("model.layers.1.mlp.experts.2.gate_proj.trellis".into());
        want.push("model.layers.1.mlp.experts.2.gate_proj.suh".into());
        assert_eq!(names, want);
    }
}
