//! The pack layout of a Qwen4-MoE model: every tensor a pack holds, declared once from the model's `config.json`
//! ([`layout`], `crate::pack_layout`). The loader's closed-world check and the quantizer's pack writer
//! (`rexl3-serve --pack-layout --model DIR`) read this one declaration.
//!
//! The names are the checkpoint's, with three rewrites a pack makes:
//!
//! * a quantized linear `<name>.weight` (`[n, k]`) becomes the EXL3 linear `<name>` (`k -> n`);
//! * the fused routed experts (`mlp.experts.gate_up_proj` `[E, 2 i, h]`, `mlp.experts.down_proj` `[E, h, i]`) are written per
//!   expert: `mlp.experts.{e}.gate_proj` (rows `0..i` of expert `e`), `.up_proj` (rows `i..2 i`) and `.down_proj`;
//! * the n-gram table (`ple.ple_embedding.ngram_embedding.shard_{s}.weight`, `[rows, 128]`) becomes packed rows
//!   (`...shard_{s}.trellis`: an fp16 scale and 128 codes of one whole width a row), and its hash parameters move beside it:
//!   `ngram_heads_offsets` -> `ngram_embedding.head_offsets`, `ngram_heads_vocab_sizes` -> `ngram_embedding.head_vocab_sizes`,
//!   `layer_multipliers` -> `ngram_embedding.layer_multipliers`, plus the writer's per-head bias `ngram_embedding.head_bias`
//!   (`[heads, 128]`, zeros when the writer removes none).
//!
//! Stored dtypes follow the twin family's loader (`families::qwen_flash_next::weights`): the embedding, the attention, indexer and
//! n-gram stage norms, and the gated delta net's `A_log`, `dt_bias`, `norm` and `conv1d` stay BF16 (the checkpoint's bits); every
//! other stored tensor is F16 (the hyper-connection mixers, the routers and gates, `in_proj_a`/`in_proj_b`, the n-gram stage's
//! projections and conv). The tower is stored as the checkpoint ships it, or as padded EXL3 linears.

use super::config::{Qwen4MoeConfig, VisionShape};
pub use crate::families::mimo::inventory::{expand_table, Tensors};
use crate::family::Mixer;
use crate::pack_layout::{Dtype, Entry, PackLayout, Rule};

pub const TEXT_PREFIX: &str = "model.language_model";
pub const VISION_PREFIX: &str = "model.visual";
/// The n-gram table and its hash parameters, under the n-gram stage's layer.
pub const NGRAM_PREFIX: &str = "ple.ple_embedding.ngram_embedding";

struct Decl {
    entries: Vec<Entry>,
}

impl Decl {
    fn push(&mut self, role: &'static str, rule: Rule) {
        self.entries.push(Entry { role, rule });
    }
    fn bf16(&mut self, role: &'static str, name: String, shape: &[usize]) {
        self.push(role, Rule::Stored { name, dtype: Dtype::Exactly("BF16"), shape: shape.to_vec() });
    }
    fn f16(&mut self, role: &'static str, name: String, shape: &[usize]) {
        self.push(role, Rule::Stored { name, dtype: Dtype::Half { allow_bf16: false }, shape: shape.to_vec() });
    }
    fn exl3(&mut self, role: &'static str, name: String, k: usize, n: usize) {
        self.push(role, Rule::Exl3 { name, k, n, note: None, source_rows: None });
    }
    fn absent(&mut self, prefix: String, why: &str) {
        self.push("", Rule::Absent { prefix, why: why.into() });
    }

    /// One low-rank hyper-connection mixer: the per-stream norm, the down and up mix weights and, on a layer's two pre-mixes,
    /// the block inject weight (the head's collapse has none).
    fn hyper(&mut self, q: &str, c: &Qwen4MoeConfig, inject: bool) {
        let (t, wide) = (&c.text, c.text.hc_streams * c.text.hidden);
        self.f16("residual", format!("{q}.hc_norm.weight"), &[wide]);
        if inject {
            self.f16("residual", format!("{q}.block_inject_weight.weight"), &[t.hc_streams, wide]);
        }
        self.f16("residual", format!("{q}.input_mix_weight_down.weight"), &[t.hc_lowrank, wide]);
        self.f16("residual", format!("{q}.input_mix_weight_up.weight"), &[wide, t.hc_lowrank]);
    }

    /// A decoder layer (the trunk's, or the MTP head's): mixer, MoE and its two hyper-connection pre-mixes.
    fn layer(&mut self, p: &str, mixer: Mixer, role: Option<&'static str>, c: &Qwen4MoeConfig) -> Result<(), String> {
        let t = &c.text;
        let h = t.hidden;
        let r = |own: &'static str| role.unwrap_or(own);
        match mixer {
            Mixer::Gqa => {
                let (q, kv, ix) = (t.heads * t.head_dim, t.kv_heads * t.head_dim, t.indexer_head_dim);
                // queries and their per-head output gate in one linear (interleaved per head: q | gate)
                self.exl3(r("attention"), format!("{p}.self_attn.q_proj"), h, 2 * q);
                self.exl3(r("attention"), format!("{p}.self_attn.k_proj"), h, kv);
                self.exl3(r("attention"), format!("{p}.self_attn.v_proj"), h, kv);
                self.exl3(r("attention"), format!("{p}.self_attn.o_proj"), q, h);
                self.bf16("norm", format!("{p}.self_attn.q_norm.weight"), &[t.head_dim]);
                self.bf16("norm", format!("{p}.self_attn.k_norm.weight"), &[t.head_dim]);
                let n = (t.indexer_heads + t.indexer_kv_heads) * ix;
                self.exl3(r("attention"), format!("{p}.self_attn.indexer.index_qk_proj"), h, n);
                self.bf16("norm", format!("{p}.self_attn.indexer.q_layernorm.weight"), &[ix]);
                self.bf16("norm", format!("{p}.self_attn.indexer.k_layernorm.weight"), &[ix]);
                self.absent(format!("{p}.linear_attn."), "the layer is full attention");
            }
            Mixer::Gdn => {
                let (z, ch, vh) = (t.lin_value_heads * t.lin_value_dim, t.conv_channels(), t.lin_value_heads);
                self.exl3(r("attention"), format!("{p}.linear_attn.in_proj_qkv"), h, ch);
                self.exl3(r("attention"), format!("{p}.linear_attn.in_proj_z"), h, z);
                self.exl3(r("attention"), format!("{p}.linear_attn.out_proj"), z, h);
                self.f16("attention", format!("{p}.linear_attn.in_proj_a.weight"), &[vh, h]);
                self.f16("attention", format!("{p}.linear_attn.in_proj_b.weight"), &[vh, h]);
                self.bf16("attention", format!("{p}.linear_attn.A_log"), &[vh]);
                self.bf16("attention", format!("{p}.linear_attn.dt_bias"), &[vh]);
                self.bf16("attention", format!("{p}.linear_attn.conv1d.weight"), &[ch, 1, t.lin_conv_kernel]);
                self.bf16("norm", format!("{p}.linear_attn.norm.weight"), &[t.lin_value_dim]);
                self.absent(format!("{p}.self_attn."), "the layer is a gated delta net");
            }
            other => return Err(format!("{p}: mixer {other:?} is not part of Qwen4-MoE")),
        }
        let (i, si) = (t.moe_intermediate, t.shared_intermediate);
        self.f16("router", format!("{p}.mlp.gate.weight"), &[t.experts, h]);
        for e in 0..t.experts {
            self.exl3(r("expert"), format!("{p}.mlp.experts.{e}.gate_proj"), h, i);
            self.exl3(r("expert"), format!("{p}.mlp.experts.{e}.up_proj"), h, i);
            self.exl3(r("expert"), format!("{p}.mlp.experts.{e}.down_proj"), i, h);
        }
        self.absent(format!("{p}.mlp.experts.{}.", t.experts), "the config has fewer experts");
        self.exl3(r("shared_expert"), format!("{p}.mlp.shared_expert.gate_proj"), h, si);
        self.exl3(r("shared_expert"), format!("{p}.mlp.shared_expert.up_proj"), h, si);
        self.exl3(r("shared_expert"), format!("{p}.mlp.shared_expert.down_proj"), si, h);
        self.f16("router", format!("{p}.mlp.shared_expert_gate.weight"), &[1, h]);
        self.hyper(&format!("{p}.attn_hyper_connection"), c, true);
        self.hyper(&format!("{p}.mlp_hyper_connection"), c, true);
        Ok(())
    }

    /// The n-gram stage of layer `p`: its projections, norms and conv, and the table with its hash parameters.
    fn ple(&mut self, p: &str, c: &Qwen4MoeConfig) {
        let t = &c.text;
        let (h, wide, heads) = (t.hidden, t.hc_streams * t.hidden, c.ngram_heads());
        self.f16("ngram", format!("{p}.ple.key_proj.weight"), &[wide, t.ple_embed_dim]);
        self.f16("ngram", format!("{p}.ple.value_proj.weight"), &[h, t.ple_embed_dim]);
        self.f16("ngram", format!("{p}.ple.conv1d.weight"), &[wide, 1, t.ple_conv_kernel]);
        for n in ["norm_key", "norm_query", "norm_conv"] {
            self.bf16("norm", format!("{p}.ple.{n}.weight"), &[wide]);
        }
        let g = format!("{p}.{NGRAM_PREFIX}");
        self.f16("ngram", format!("{g}.head_bias"), &[heads, c.ngram_row_dim()]);
        for (n, len) in [("head_offsets", heads), ("head_vocab_sizes", heads), ("layer_multipliers", t.ngram_size)] {
            self.push("ngram", Rule::Stored { name: format!("{g}.{n}"), dtype: Dtype::Exactly("I64"), shape: vec![len] });
        }
        self.push(
            "ngram",
            Rule::PackedRows {
                prefix: format!("{g}.shard_"),
                shards: c.ngram_shards,
                rows: c.ngram_rows() / c.ngram_shards,
                row_dim: c.ngram_row_dim(),
            },
        );
    }

    /// The tower and its merger, under the checkpoint's names: norms, biases, the patch embedding and the position table stored as
    /// they are, every linear stored or as a padded EXL3 linear.
    fn vision(&mut self, v: &VisionShape) {
        let (t, vh, vi) = (VISION_PREFIX, v.hidden, v.intermediate);
        let stored = |d: &mut Self, name: String, shape: &[usize]| {
            d.push("vision", Rule::Stored { name, dtype: Dtype::Bf16OrF16, shape: shape.to_vec() });
        };
        let linear = |d: &mut Self, name: String, k: usize, n: usize| d.push("vision", Rule::PaddedExl3OrStored { name, k, n });
        let patch = [vh, v.in_channels, v.temporal_patch_size, v.patch_size, v.patch_size];
        stored(self, format!("{t}.patch_embed.proj.weight"), &patch);
        stored(self, format!("{t}.patch_embed.proj.bias"), &[vh]);
        stored(self, format!("{t}.pos_embed.weight"), &[v.position_rows, vh]);
        for b in 0..v.depth {
            let p = format!("{t}.blocks.{b}");
            for n in ["norm1", "norm2"] {
                stored(self, format!("{p}.{n}.weight"), &[vh]);
                stored(self, format!("{p}.{n}.bias"), &[vh]);
            }
            linear(self, format!("{p}.attn.qkv"), vh, 3 * vh);
            linear(self, format!("{p}.attn.proj"), vh, vh);
            linear(self, format!("{p}.mlp.linear_fc1"), vh, vi);
            linear(self, format!("{p}.mlp.linear_fc2"), vi, vh);
        }
        self.absent(format!("{t}.blocks.{}.", v.depth), "the config has fewer tower blocks");
        let merged = vh * v.merge_size * v.merge_size;
        stored(self, format!("{t}.merger.norm.weight"), &[vh]);
        stored(self, format!("{t}.merger.norm.bias"), &[vh]);
        linear(self, format!("{t}.merger.linear_fc1"), merged, merged);
        linear(self, format!("{t}.merger.linear_fc2"), merged, v.out_hidden);
    }
}

/// The layout of a pack of the model `cfg` describes (a config that passed `check_shapes`).
pub fn layout(c: &Qwen4MoeConfig) -> Result<PackLayout, String> {
    let (t, lm) = (&c.text, TEXT_PREFIX);
    let (h, wide) = (t.hidden, t.hc_streams * t.hidden);
    let mut d = Decl { entries: Vec::new() };
    d.bf16("embed", format!("{lm}.embed_tokens.weight"), &[t.vocab, h]);
    d.exl3("head", "lm_head".into(), h, t.vocab);
    d.hyper(&format!("{lm}.hyper_connection_mixer"), c, false);
    let ple_layer = t.ple_layer_ids.first().map(|&i| i - 1);
    for (i, spec) in t.layer_specs().iter().enumerate() {
        let p = format!("{lm}.layers.{i}");
        d.layer(&p, spec.mixer, None, c)?;
        if Some(i) == ple_layer {
            d.ple(&p, c);
        } else {
            d.absent(format!("{p}.ple."), "the config puts the n-gram stage on another layer");
        }
    }
    d.absent(format!("{lm}.layers.{}.", t.layers), "the config has fewer layers");
    // the MTP head: every quantized linear takes the `mtp` role
    for (j, spec) in t.mtp_specs().iter().enumerate() {
        d.layer(&format!("mtp.layers.{j}"), spec.mixer, Some("mtp"), c)?;
    }
    if t.mtp_layers > 0 {
        d.exl3("mtp", "mtp.fc_embedding".into(), h, h);
        d.exl3("mtp", "mtp.fc_hidden".into(), h, h);
        d.bf16("norm", "mtp.pre_fc_norm_embedding.weight".into(), &[h]);
        d.f16("norm", "mtp.pre_fc_norm_hidden.weight".into(), &[wide]);
        d.hyper("mtp.hyper_connection_mixer", c, false);
        d.absent(format!("mtp.layers.{}.", t.mtp_layers), "the config has fewer MTP layers");
    } else {
        d.absent("mtp.".into(), "the config has no MTP layer");
    }
    match &c.vision {
        Some(v) => d.vision(v),
        None => d.absent(format!("{VISION_PREFIX}."), "the config has no vision tower"),
    }
    Ok(PackLayout { family: "qwen4_moe", recipe: "Qwen4-MoE", entries: d.entries, stray_exempt: vec![], stray_summary: true })
}

/// The pack name (or names) a checkpoint tensor is written under, and whether it becomes an EXL3 linear (`k -> n`), for the
/// rewrites in this module's header. `None`: a tensor the layout has no place for.
#[cfg(test)]
fn pack_names(name: &str, shape: &[usize], lay: &PackLayout) -> Option<Vec<String>> {
    let rule = |n: &str| {
        lay.entries.iter().find(|e| match &e.rule {
            Rule::Exl3 { name, .. } | Rule::Stored { name, .. } | Rule::PaddedExl3OrStored { name, .. } => name == n,
            _ => false,
        })
    };
    if let Some(base) = name.strip_suffix(".experts.gate_up_proj") {
        return Some((0..shape[0]).flat_map(|e| ["gate_proj", "up_proj"].map(|s| format!("{base}.experts.{e}.{s}"))).collect());
    }
    if let Some(base) = name.strip_suffix(".experts.down_proj") {
        return Some((0..shape[0]).map(|e| format!("{base}.experts.{e}.down_proj")).collect());
    }
    if let Some((base, rest)) = name.split_once(".ple.ple_embedding.") {
        let g = format!("{base}.{NGRAM_PREFIX}");
        return Some(vec![match rest {
            "ngram_heads_offsets" => format!("{g}.head_offsets"),
            "ngram_heads_vocab_sizes" => format!("{g}.head_vocab_sizes"),
            "layer_multipliers" => format!("{g}.layer_multipliers"),
            shard => format!("{g}.{}.trellis", shard.strip_prefix("ngram_embedding.")?.strip_suffix(".weight")?),
        }]);
    }
    if rule(name).is_some() {
        return Some(vec![name.to_string()]);
    }
    // a linear: `<base>.weight` of the EXL3 linear `<base>`, or the weight and bias a tower linear is stored as
    let base = name.strip_suffix(".weight").or_else(|| name.strip_suffix(".bias"))?;
    match &rule(base)?.rule {
        Rule::Exl3 { .. } if name.ends_with(".weight") => Some(vec![base.to_string()]),
        Rule::PaddedExl3OrStored { .. } => Some(vec![name.to_string()]),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{real, QWEN4_CONFIG};
    use super::*;
    use serde_json::Value;
    use std::collections::BTreeSet;

    /// The checkpoint's tensors (`tools/gen_minicpmv4_7_inventory.py checkpoint` over its safetensors headers).
    const SOURCE: &str = include_str!("../../../../../testdata/qwen4_moe/source_tensors.tsv");

    #[test]
    fn the_layout_counts_by_hand() {
        let lay = layout(&real()).unwrap();
        let (exl3, stored) = lay.counts();
        // a layer: 256 experts x 3 + the shared expert's 3 = 771, plus 3 (GDN) or 5 (attention with its indexer) mixer linears;
        // 30 GDN + 10 attention layers, the MTP layer (attention) with its two input projections, and the head
        assert_eq!(exl3, 30 * (771 + 3) + 10 * (771 + 5) + (771 + 5 + 2) + 1);
        // stored, a layer: router 2, two pre-mixes of 4, then GDN 6 or attention 4
        let (gdn, att) = (2 + 8 + 6, 2 + 8 + 4);
        // the n-gram stage: 3 projections, 3 norms, 4 hash tensors and 128 table shards
        let ple = 3 + 3 + 4 + 128;
        // the tower: 3 + 27 blocks x (4 norm tensors + 4 linears of 2) + the merger's norm (2) and two linears of 2
        let tower = 3 + 27 * (4 + 8) + 2 + 4;
        // top: the embedding and the head mixer's 3; the MTP head: its layer, 2 norms and its mixer's 3
        assert_eq!(stored, 1 + 3 + 30 * gdn + 10 * att + ple + (att + 2 + 3) + tower);
        assert_eq!(lay.family, "qwen4_moe");
    }

    /// The layout and the loader are two declarations of one pack: every text tensor of a pack written to the layout binds once in the
    /// engine's weight map (`qwen_flash_next::weights::WeightMap`, which this family's engine loads through), with the dtypes the map
    /// expects, and the map asks for nothing the layout does not hold. The tower's tensors are the layout's alone (no tower is loaded).
    #[test]
    fn a_pack_written_to_the_layout_binds_in_the_engines_weight_map() {
        use crate::families::qwen_flash_next::weights::{Kind, WeightMap};
        let cfg = real();
        let lay = layout(&cfg).unwrap();
        for bits in [4, 5, 6] {
            let t = lay.tensors_at(bits);
            let text: Tensors =
                t.iter().filter(|(k, _)| !k.starts_with(VISION_PREFIX)).map(|(k, v)| (k.clone(), v.clone())).collect();
            let map = match WeightMap::bind(&cfg.text, &text) {
                Ok(m) => m,
                Err(e) => panic!("{bits} bits: {} errors, first {:#?}", e.len(), &e[..e.len().min(12)]),
            };
            assert_eq!(map.slots.len(), text.len(), "{bits} bits: every text tensor of the layout is a slot of the loader");
            // the table's shards and hash tensors stay on the host; 30,981 linears + the MTP layer's and the head are EXL3 groups
            let sidecar = map.slots.values().filter(|s| s.kind == Kind::Sidecar).count();
            assert_eq!(sidecar, 128 + 4);
            assert_eq!(map.groups.len(), lay.counts().0);
            assert!(map.groups.contains_key("lm_head") && map.groups.contains_key("mtp.fc_hidden"));
            // the whole pack, tower included, binds to the same text slots: the tower's tensors are not the text loader's to refuse
            let whole = match WeightMap::bind(&cfg.text, &t) {
                Ok(m) => m,
                Err(e) => panic!("{bits} bits, with the tower: {} errors, first {:#?}", e.len(), &e[..e.len().min(6)]),
            };
            assert_eq!(whole.slots.len(), map.slots.len());
        }
        // without the MTP head (a config with no MTP layer) the map asks for none of it
        let mut v: Value = serde_json::from_str(QWEN4_CONFIG).unwrap();
        v["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(0);
        let no_mtp = Qwen4MoeConfig::from_json(&v).unwrap();
        let t = layout(&no_mtp).unwrap().tensors_at(4);
        let text: Tensors = t.into_iter().filter(|(k, _)| !k.starts_with(VISION_PREFIX)).collect();
        assert!(text.keys().all(|k| !k.starts_with("mtp.")));
        WeightMap::bind(&no_mtp.text, &text).unwrap_or_else(|e| panic!("{:#?}", &e[..e.len().min(8)]));
        // a probe pack of the body alone (no MTP head, none of the n-gram stage's tensors) binds with the stage skipped
        // (`FlashNextConfig::bringup_skip_ngram`); the stage's tensors without the stage are refused like any stray tensor
        let no_table: Tensors =
            text.iter().filter(|(k, _)| !k.contains(NGRAM_PREFIX)).map(|(k, v)| (k.clone(), v.clone())).collect();
        assert!(WeightMap::bind(&no_mtp.text, &no_table).is_err(), "the table is required while the config has the stage");
        let mut skipped = no_mtp.text.clone();
        skipped.ple_layer_ids.clear();
        let e = WeightMap::bind(&skipped, &no_table).unwrap_err();
        assert!(e.iter().all(|m| m.contains(".ple.")), "{e:#?}");
        let body: Tensors = no_table.into_iter().filter(|(k, _)| !k.contains(".ple.")).collect();
        let map = WeightMap::bind(&skipped, &body).unwrap_or_else(|e| panic!("{:#?}", &e[..e.len().min(8)]));
        assert_eq!(map.slots.len(), body.len());
    }

    #[test]
    fn a_pack_written_to_the_layout_passes_and_an_edited_one_is_refused_by_name() {
        let lay = layout(&real()).unwrap();
        for bits in [4, 5, 6] {
            let t = lay.tensors_at(bits);
            let (errors, claimed) = lay.check(&t);
            assert!(errors.is_empty(), "{bits} bits: {:#?}", &errors[..errors.len().min(8)]);
            assert_eq!(claimed.len(), t.len(), "every tensor is a slot");
            // the table: 128 shards of 1,250,028 rows of 1 + 128 x bits / 16 words
            let shard = &t["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.trellis"];
            assert_eq!(shard, &("I16".to_string(), vec![1_250_028, 1 + 8 * bits]));
        }
        let base = lay.tensors_at(4);
        let refused = |edit: &dyn Fn(&mut Tensors), needle: &str| {
            let mut t = base.clone();
            edit(&mut t);
            let (errors, _) = lay.check(&t);
            assert!(errors.iter().any(|e| e.contains(needle)), "{needle}: {:?}", &errors[..errors.len().min(5)]);
        };
        let lm = "model.language_model";
        // a table shard missing, a shard at another width, one too many
        let shard = |s: usize| format!("{lm}.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.trellis");
        refused(&|t| drop(t.remove(&shard(5))), "shard_5.trellis: missing");
        refused(&|t| t.get_mut(&shard(9)).unwrap().1[1] = 1 + 8 * 5, "shard_9.trellis: rows of 41 words");
        refused(&|t| drop(t.insert(shard(128), ("I16".into(), vec![1_250_028, 33]))), "shard_128.trellis: present");
        refused(&|t| t.get_mut(&shard(0)).unwrap().1[0] = 1_250_000, "shard_0.trellis: shape [1250000, 33]");
        // a row of 160 codes (the Flash-Next table) at 5 bits is no whole width of 128 codes
        refused(&|t| t.get_mut(&shard(0)).unwrap().1[1] = 1 + 160 * 5 / 16, "shard_0.trellis: shape [1250028, 51]");
        // the attention of another geometry, a hyper-connection rank of another model, an expert too many
        refused(
            &|t| t.get_mut(&format!("{lm}.layers.3.self_attn.q_proj.trellis")).unwrap().1[1] = 768,
            "layers.3.self_attn.q_proj",
        );
        refused(
            &|t| t.get_mut(&format!("{lm}.layers.0.attn_hyper_connection.input_mix_weight_down.weight")).unwrap().1[0] = 320,
            "layers.0.attn_hyper_connection.input_mix_weight_down.weight: shape [320, 8192]",
        );
        refused(
            &|t| drop(t.insert(format!("{lm}.layers.7.mlp.experts.256.up_proj.suh"), ("F16".into(), vec![2048]))),
            "fewer experts",
        );
        // a stored tensor in the wrong dtype, the n-gram stage on another layer, a stray tensor, the MTP head missing
        refused(
            &|t| t.get_mut(&format!("{lm}.layers.0.mlp.gate.weight")).unwrap().0 = "BF16".into(),
            "mlp.gate.weight: dtype BF16",
        );
        refused(
            &|t| drop(t.insert(format!("{lm}.layers.2.ple.key_proj.weight"), ("F16".into(), vec![8192, 2048]))),
            "another layer",
        );
        refused(
            &|t| drop(t.insert(format!("{lm}.norm.weight"), ("BF16".into(), vec![2048]))),
            "not part of the Qwen4-MoE recipe",
        );
        refused(&|t| drop(t.remove("mtp.fc_hidden.trellis")), "mtp.fc_hidden: missing EXL3 linear");
    }

    /// Every tensor of the checkpoint has its place in the layout under the rewrites of the module header, with the checkpoint's
    /// own shape, and the layout holds nothing else but the table's per-head bias.
    #[test]
    fn the_layout_is_the_checkpoint_under_the_documented_rewrites() {
        let (c, source) = (real(), expand_table(SOURCE).unwrap());
        assert_eq!(source.len(), 1466);
        let lay = layout(&c).unwrap();
        let pack = lay.tensors_at(4);
        let mut covered = BTreeSet::new();
        for (name, (dtype, shape)) in &source {
            let names = pack_names(name, shape, &lay).unwrap_or_else(|| panic!("{name}: the layout has no place for it"));
            for n in &names {
                assert!(covered.insert(n.clone()), "{n} is written twice");
            }
            let first = &names[0];
            if name.contains(".experts.") && shape.len() == 3 {
                // fused experts: [E, 2 i, h] and [E, h, i] against the per-expert linears
                let tr = &pack[&format!("{first}.trellis")].1;
                let (k, n) = if name.ends_with("gate_up_proj") { (shape[2], shape[1] / 2) } else { (shape[2], shape[1]) };
                assert_eq!((shape[0], tr[0] * 16, tr[1] * 16), (c.text.experts, k, n), "{name}");
            } else if let Some((_, tr)) = pack.get(&format!("{first}.trellis")).filter(|_| !first.contains("shard_")) {
                assert_eq!((dtype.as_str(), shape[1], shape[0]), ("BF16", tr[0] * 16, tr[1] * 16), "{name}");
            } else if first.contains("shard_") {
                assert_eq!((shape.as_slice(), pack[first].1[0]), ([1_250_028, 128].as_slice(), 1_250_028), "{name}");
            } else {
                // stored as it is: the name with its suffix, the checkpoint's shape
                let stored = if pack.contains_key(first) { first.clone() } else { name.clone() };
                assert_eq!(&pack[&stored].1, shape, "{name}");
            }
        }
        // what the layout declares beyond the checkpoint: the table's per-head bias, and nothing else
        let declared: BTreeSet<String> = lay
            .entries
            .iter()
            .flat_map(|e| match &e.rule {
                Rule::Exl3 { name, .. } | Rule::Stored { name, .. } => vec![name.clone()],
                Rule::PaddedExl3OrStored { name, .. } => vec![format!("{name}.weight"), format!("{name}.bias")],
                Rule::PackedRows { prefix, shards, .. } => (0..*shards).map(|i| format!("{prefix}{i}.trellis")).collect(),
                _ => vec![],
            })
            .collect();
        let extra: Vec<&String> = declared.difference(&covered).collect();
        assert_eq!(extra, vec!["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_bias"]);
        assert!(covered.is_subset(&declared));
    }

    /// The source checkpoint's own spelling of the stored table (what a published Qwen4 pack's `ngram_embedding.safetensors` holds): BF16
    /// shards `shard_<i>.weight`, the hash parameters under the source names beside the stage, and no `head_bias` (an implicit zero). The
    /// quantized pack's other text tensors bind with it in the engine's weight map, and the table reads as stored rows of the checkpoint.
    #[test]
    fn the_source_spelled_stored_table_binds_in_the_engines_weight_map() {
        use crate::families::qwen_flash_next::inventory::NGRAM_STORED_BITS;
        use crate::families::qwen_flash_next::weights::{Kind, WeightMap};
        let cfg = real();
        let lay = layout(&cfg).unwrap();
        let mut text: Tensors = lay.tensors_at(4).into_iter().filter(|(k, _)| !k.starts_with(VISION_PREFIX)).collect();
        let stage = "model.language_model.layers.1.ple.ple_embedding";
        text.retain(|k, _| !k.contains(&format!("{NGRAM_PREFIX}.")));
        for (name, len) in [("ngram_heads_offsets", 16), ("ngram_heads_vocab_sizes", 16), ("layer_multipliers", 3)] {
            text.insert(format!("{stage}.{name}"), ("I64".into(), vec![len]));
        }
        for i in 0..128 {
            text.insert(format!("{stage}.ngram_embedding.shard_{i}.weight"), ("BF16".into(), vec![1_250_028, 128]));
        }
        let map = WeightMap::bind(&cfg.text, &text)
            .unwrap_or_else(|e| panic!("{} errors, first {:#?}", e.len(), &e[..e.len().min(12)]));
        assert_eq!(map.slots.len(), text.len(), "every text tensor of the source spelling is a slot of the loader");
        assert_eq!(map.slots[&format!("{stage}.ngram_heads_offsets")].kind, Kind::Sidecar);
        assert!(!text.contains_key(&format!("{stage}.ngram_embedding.head_bias")), "the source checkpoint has no bias to bind");
        assert_eq!(crate::families::qwen_flash_next::inventory::ngram_table(&cfg.text, &text), Some((128, NGRAM_STORED_BITS)));
        // the bias, when a writer does store one, is read as the table's `head_bias` and checked for its shape
        text.insert(format!("{stage}.ngram_embedding.head_bias"), ("F16".into(), vec![16, 127]));
        let e = WeightMap::bind(&cfg.text, &text).unwrap_err();
        assert!(e.iter().any(|m| m.contains("head_bias: shape [16, 127]")), "{e:?}");
    }

    #[test]
    fn the_exported_document_names_the_table_and_is_stable() {
        let lay = layout(&real()).unwrap();
        let doc = lay.to_json();
        assert_eq!((doc["schema"].as_str(), doc["family"].as_str()), (Some("rexl3.pack-layout.v1"), Some("qwen4_moe")));
        let table = doc["tensors"].as_array().unwrap().iter().find(|t| t["kind"] == "packed_rows").unwrap();
        assert_eq!(
            (table["shards"].as_u64(), table["rows"].as_u64(), table["row_dim"].as_u64(), table["role"].as_str()),
            (Some(128), Some(1_250_028), Some(128), Some("ngram"))
        );
        // one head in the `head` role at the vocabulary's own width (a multiple of 128: nothing is padded)
        let head = doc["tensors"].as_array().unwrap().iter().find(|t| t["role"] == "head").unwrap();
        assert_eq!((head["k"].as_u64(), head["n"].as_u64()), (Some(2048), Some(248_320)));
        assert_eq!(lay.sha256(), layout(&real()).unwrap().sha256());
        // a text-only config declares no tower and refuses its tensors
        let mut text_only = real();
        text_only.vision = None;
        let lay = layout(&text_only).unwrap();
        let mut t = lay.tensors_at(4);
        t.insert("model.visual.pos_embed.weight".into(), ("BF16".into(), vec![2304, 1152]));
        assert!(lay.check(&t).0.iter().any(|e| e.contains("no vision tower")));
    }
}
