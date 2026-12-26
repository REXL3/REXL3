//! The pack layout of a MiniCPM5-MoE model: every tensor a pack holds, declared once from the model's `config.json`
//! ([`layout`], `crate::pack_layout`). The loader's closed-world check and the quantizer's pack writer
//! (`rexl3-serve --pack-layout --model DIR`) read this one declaration.
//!
//! The names are the checkpoint's, with the quantized linears written as EXL3 groups: `<name>.weight` (`[n, k]`) becomes
//! `<name>` (`k -> n`). The checkpoint's query projection keeps the name `self_attn.q_proj`; transformers renames it to
//! `q_gate_proj` while loading because each head's 256 rows are a 128-wide query followed by its 128-wide output gate,
//! but the pack layout stays with the checkpoint name. MiniCPM5 has no q/k RMSNorms, no linear-attention layers, no MTP
//! head and no vision tower, and the absence rules below say so before the closed-world check names anything else stray.
//!
//! Layer 0 is the dense SwiGLU MLP. Layers 1-27 hold 160 routed experts of three projections each, the plural-named
//! ungated shared expert (`mlp.shared_experts.*`, not `shared_expert.*`), and the fp32 router: `mlp.gate.weight`
//! accepts F32 or the source checkpoint's BF16 (widened losslessly to F32 on load) while `mlp.gate.e_score_correction_bias`
//! is stored F32, never halved.

use super::config::MiniCpm5MoeConfig;
use crate::pack_layout::{Dtype, Entry, PackLayout, Rule, Tensors};
use std::collections::BTreeSet;

/// The declaration of a layout, in the order the check reports in.
struct Decl {
    entries: Vec<Entry>,
}

impl Decl {
    fn push(&mut self, role: &'static str, rule: Rule) {
        self.entries.push(Entry { role, rule });
    }

    fn stored(&mut self, role: &'static str, name: String, dtype: Dtype, shape: &[usize]) {
        self.push(role, Rule::Stored { name, dtype, shape: shape.to_vec() });
    }

    fn bf16(&mut self, role: &'static str, name: String, shape: &[usize]) {
        self.stored(role, name, Dtype::Exactly("BF16"), shape);
    }

    fn f32(&mut self, role: &'static str, name: String, shape: &[usize]) {
        self.stored(role, name, Dtype::Exactly("F32"), shape);
    }

    fn f32_or_bf16(&mut self, role: &'static str, name: String, shape: &[usize]) {
        self.stored(role, name, Dtype::F32OrBf16, shape);
    }

    /// An EXL3 linear `k -> n` (see [`crate::pack_layout`]: trellis, input and output scales, the `mul1` marker).
    fn exl3(&mut self, role: &'static str, name: String, k: usize, n: usize) {
        self.push(role, Rule::Exl3 { name, k, n, note: None, source_rows: None });
    }

    /// A linear `k -> n` in either form: the checkpoint's BF16 `<name>.weight` (`[n, k]`) or an EXL3 group (the DSpark
    /// draft is the bf16 checkpoint today; a quantized draft pack would hold the groups).
    fn linear(&mut self, role: &'static str, name: String, k: usize, n: usize) {
        self.push(role, Rule::Exl3OrStored { name, k, n });
    }

    /// Nothing may exist under `prefix`.
    fn absent(&mut self, prefix: String, why: &str) {
        self.push("", Rule::Absent { prefix, why: why.into() });
    }

    /// The gated grouped-query attention of one layer. The query projection carries query and gate rows interleaved per
    /// head (`q_gate_rows`); there are deliberately no q/k norm tensors in this architecture.
    fn attention(&mut self, p: &str, c: &MiniCpm5MoeConfig) {
        let (h, q, kv) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        self.exl3("attention", format!("{p}.self_attn.q_proj"), h, c.q_gate_rows());
        self.exl3("attention", format!("{p}.self_attn.k_proj"), h, kv);
        self.exl3("attention", format!("{p}.self_attn.v_proj"), h, kv);
        self.exl3("attention", format!("{p}.self_attn.o_proj"), q, h);
        self.absent(format!("{p}.self_attn.q_norm."), "MiniCPM5-MoE attention has no q norm");
        self.absent(format!("{p}.self_attn.k_norm."), "MiniCPM5-MoE attention has no k norm");
        self.absent(format!("{p}.linear_attn."), "the layer is full attention");
    }

    /// Layer 0's dense SwiGLU MLP.
    fn dense_mlp(&mut self, p: &str, c: &MiniCpm5MoeConfig) {
        let (h, i) = (c.hidden, c.dense_intermediate);
        self.exl3("mlp", format!("{p}.mlp.gate_proj"), h, i);
        self.exl3("mlp", format!("{p}.mlp.up_proj"), h, i);
        self.exl3("mlp", format!("{p}.mlp.down_proj"), i, h);
        self.absent(format!("{p}.mlp.experts."), "layer 0 is the dense MLP");
        self.absent(format!("{p}.mlp.shared_experts."), "layer 0 is the dense MLP");
        self.absent(format!("{p}.mlp.gate."), "layer 0 is the dense MLP");
    }

    /// A routed MoE layer: the fp32 sigmoid router (`mlp.gate.weight` in F32 or source BF16 widened on load, bias F32),
    /// 160 routed experts, and the one ungated shared expert.
    fn moe(&mut self, p: &str, c: &MiniCpm5MoeConfig) {
        let (h, i, si) = (c.hidden, c.moe_intermediate, c.shared_intermediate());
        self.f32_or_bf16("router", format!("{p}.mlp.gate.weight"), &[c.experts, h]);
        self.f32("router", format!("{p}.mlp.gate.e_score_correction_bias"), &[c.experts]);
        for e in 0..c.experts {
            self.exl3("expert", format!("{p}.mlp.experts.{e}.gate_proj"), h, i);
            self.exl3("expert", format!("{p}.mlp.experts.{e}.up_proj"), h, i);
            self.exl3("expert", format!("{p}.mlp.experts.{e}.down_proj"), i, h);
        }
        self.absent(format!("{p}.mlp.experts.{}.", c.experts), "the config has fewer experts");
        self.exl3("shared_expert", format!("{p}.mlp.shared_experts.gate_proj"), h, si);
        self.exl3("shared_expert", format!("{p}.mlp.shared_experts.up_proj"), h, si);
        self.exl3("shared_expert", format!("{p}.mlp.shared_experts.down_proj"), si, h);
        self.absent(format!("{p}.mlp.shared_expert_gate."), "the shared expert is ungated");
    }
}

/// The layout of a MiniCPM5-MoE pack with the config `cfg` (one that passed `check_geometry`): the one declaration the
/// closed-world check, the weight map and the quantizer's pack writer (`rexl3-serve --pack-layout`) read.
pub fn layout(cfg: &MiniCpm5MoeConfig) -> PackLayout {
    let mut d = Decl { entries: Vec::new() };
    let h = cfg.hidden;
    d.bf16("embed", "model.embed_tokens.weight".into(), &[cfg.vocab, h]);
    d.bf16("norm", "model.norm.weight".into(), &[h]);
    // the vocabulary is already a multiple of 128, so the head needs neither padding nor a source_rows note
    d.exl3("head", "lm_head".into(), h, cfg.vocab);
    for l in 0..cfg.layers {
        let p = format!("model.layers.{l}");
        d.bf16("norm", format!("{p}.input_layernorm.weight"), &[h]);
        d.bf16("norm", format!("{p}.post_attention_layernorm.weight"), &[h]);
        d.attention(&p, cfg);
        if l < cfg.first_k_dense {
            d.dense_mlp(&p, cfg);
        } else {
            d.moe(&p, cfg);
        }
    }
    d.absent(format!("model.layers.{}.", cfg.layers), "the config has fewer layers");
    d.absent("mtp.".into(), "this checkpoint ships no MTP head");
    d.absent("model.vision_tower.".into(), "MiniCPM5-15B-A2.5B is text-only");
    d.absent("model.visual.".into(), "MiniCPM5-15B-A2.5B is text-only");
    PackLayout { family: "minicpm5_moe", recipe: "MiniCPM5-MoE", entries: d.entries, stray_exempt: vec![], stray_summary: true }
}

/// The layout of the MiniCPM5 DSpark draft with config `cfg` (M7): the bf16 checkpoint `Qwen3DSparkModel` ships today, or the
/// EXL3 groups of a quantized draft pack. The draft shares the target's embedding and LM head and holds neither, which the absence
/// rules say before the closed-world check names them stray. The names are the checkpoint's flat `layers.N.` hierarchy (no `model.`
/// prefix: `dspark.rs` reads the same names).
pub fn draft_layout(cfg: &super::dspark::DSparkConfig) -> PackLayout {
    let mut d = Decl { entries: Vec::new() };
    let h = cfg.hidden;
    let (q, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
    let fc_in = cfg.target_layer_ids.len() * h;
    d.linear("mlp", "fc".into(), fc_in, h);
    d.bf16("norm", "hidden_norm.weight".into(), &[h]);
    d.bf16("norm", "norm.weight".into(), &[h]);
    for i in 0..cfg.layers {
        let p = format!("layers.{i}");
        d.bf16("norm", format!("{p}.input_layernorm.weight"), &[h]);
        d.bf16("norm", format!("{p}.post_attention_layernorm.weight"), &[h]);
        d.linear("attention", format!("{p}.self_attn.q_proj"), h, q);
        d.linear("attention", format!("{p}.self_attn.k_proj"), h, kv);
        d.linear("attention", format!("{p}.self_attn.v_proj"), h, kv);
        d.linear("attention", format!("{p}.self_attn.o_proj"), q, h);
        d.bf16("norm", format!("{p}.self_attn.q_norm.weight"), &[cfg.head_dim]);
        d.bf16("norm", format!("{p}.self_attn.k_norm.weight"), &[cfg.head_dim]);
        d.linear("mlp", format!("{p}.mlp.gate_proj"), h, cfg.intermediate);
        d.linear("mlp", format!("{p}.mlp.up_proj"), h, cfg.intermediate);
        d.linear("mlp", format!("{p}.mlp.down_proj"), cfg.intermediate, h);
    }
    d.absent(format!("layers.{}.", cfg.layers), "the config has fewer layers");
    // the Markov transition tables: `w1` embeds the previous token (target vocabulary), `w2` projects into the draft vocabulary
    d.bf16("head", "markov_head.markov_w1.weight".into(), &[cfg.vocab, cfg.markov_rank]);
    d.bf16("head", "markov_head.markov_w2.weight".into(), &[cfg.draft_vocab, cfg.markov_rank]);
    if cfg.enable_confidence_head {
        d.bf16("head", "confidence_head.proj.weight".into(), &[1, h + cfg.markov_rank]);
        d.bf16("head", "confidence_head.proj.bias".into(), &[1]);
    } else {
        d.absent("confidence_head.".into(), "the config disables the confidence head");
    }
    for shared in ["embed_tokens", "lm_head"] {
        d.absent(format!("{shared}."), "the draft shares the target's embedding and head and ships neither");
    }
    PackLayout { family: "minicpm5_moe", recipe: "DSpark draft", entries: d.entries, stray_exempt: vec![], stray_summary: false }
}

/// What a DSpark draft holding `tensors` lacks, holds in the wrong shape, or holds beyond the recipe of `cfg` ([`draft_layout`]).
/// Empty when they agree.
pub fn check_draft(cfg: &super::dspark::DSparkConfig, tensors: &Tensors) -> Vec<String> {
    draft_layout(cfg).check(tensors).0
}

/// What a pack holding `tensors` lacks, holds in the wrong shape or dtype, or holds beyond the recipe of `cfg`. Empty when
/// they agree. Every error names the tensor.
pub fn check(cfg: &MiniCpm5MoeConfig, tensors: &Tensors) -> Vec<String> {
    check_with_claims(cfg, tensors).0
}

/// [`check`] and the names the recipe claimed (every tensor of every EXL3 linear and every stored tensor), which is what
/// the weight map binds one by one: a claimed name that exists is a slot, and no other name is.
pub fn check_with_claims(cfg: &MiniCpm5MoeConfig, tensors: &Tensors) -> (Vec<String>, BTreeSet<String>) {
    layout(cfg).check(tensors)
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{real, source_config, MINICPM5_CONFIG};
    use super::*;
    use crate::pack_layout::{for_model, EXL3_BITS};
    use serde_json::Value;

    fn dir_with(name: &str, cfg: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-minicpm5-layout-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        dir
    }

    fn refused(base: &Tensors, edit: &dyn Fn(&mut Tensors), needle: &str) {
        let cfg = real();
        let mut t = base.clone();
        edit(&mut t);
        let errors = check(&cfg, &t);
        assert!(errors.iter().any(|e| e.contains(needle)), "{needle}: first errors {:?}", &errors[..errors.len().min(8)]);
    }

    #[test]
    fn the_layout_counts_by_hand() {
        let lay = layout(&real());
        assert_eq!(lay.counts(), (13_157, 112));
        assert_eq!(lay.tensors_at(4).len(), 52_740);
        assert_eq!(lay.family, "minicpm5_moe");
        // by hand: lm_head 1, attention 28 x 4, layer 0 dense 3, MoE layers 27 x (160 x 3 + 3)
        assert_eq!(1 + 28 * 4 + 3 + 27 * (160 * 3 + 3), 13_157);
        // embed and final norm 2, layer norms 28 x 2, router weight and bias 27 x 2
        assert_eq!(2 + 28 * 2 + 27 * 2, 112);
    }

    #[test]
    fn a_pack_written_to_the_layout_passes_at_every_whole_width() {
        let cfg = real();
        let lay = layout(&cfg);
        for bits in EXL3_BITS {
            let t = lay.tensors_at(bits);
            let (errors, claimed) = lay.check(&t);
            assert!(errors.is_empty(), "{bits} bits: first errors {:?}", &errors[..errors.len().min(8)]);
            assert_eq!(claimed.len(), t.len(), "{bits} bits: every tensor is a slot");
            assert_eq!(check(&cfg, &t), Vec::<String>::new());
            let (_, claims2) = check_with_claims(&cfg, &t);
            assert_eq!(claims2, claimed);
        }
        for bits in [0, 9] {
            let errors = check(&cfg, &lay.tensors_at(bits));
            assert!(errors.iter().any(|e| e.contains(".trellis: shape")), "{bits} bits: {:?}", &errors[..5]);
        }
    }

    #[test]
    fn an_edited_pack_is_refused_by_name() {
        let lay = layout(&real());
        let base = lay.tensors_at(4);
        // a missing stored tensor and a missing EXL3 linear are both named
        refused(&base, &|t| drop(t.remove("model.norm.weight")), "model.norm.weight: missing");
        refused(
            &base,
            &|t| drop(t.remove("model.layers.3.self_attn.q_proj.trellis")),
            "model.layers.3.self_attn.q_proj: missing EXL3 linear",
        );
        // a trellis of another geometry names its shape and the shape the recipe needs
        refused(
            &base,
            &|t| t.get_mut("model.layers.1.mlp.experts.0.gate_proj.trellis").unwrap().1[1] = 64,
            "model.layers.1.mlp.experts.0.gate_proj.trellis: shape [128, 64, 64]",
        );
        // the router weight accepts F32 or source BF16 (widened on load), never F16; the correction bias stays strict F32
        refused(
            &base,
            &|t| t.get_mut("model.layers.1.mlp.gate.weight").unwrap().0 = "F16".into(),
            "model.layers.1.mlp.gate.weight: dtype F16, the recipe needs F32 or BF16",
        );
        refused(
            &base,
            &|t| t.get_mut("model.layers.8.mlp.gate.e_score_correction_bias").unwrap().0 = "BF16".into(),
            "model.layers.8.mlp.gate.e_score_correction_bias: dtype BF16, the recipe needs F32",
        );
        // the architecture has no q/k norms, no linear attention, no MTP head and no expert 160
        refused(
            &base,
            &|t| drop(t.insert("model.layers.0.self_attn.q_norm.weight".into(), ("BF16".into(), vec![128]))),
            "model.layers.0.self_attn.q_norm.weight: present",
        );
        refused(
            &base,
            &|t| drop(t.insert("model.layers.0.self_attn.k_norm.weight".into(), ("BF16".into(), vec![128]))),
            "model.layers.0.self_attn.k_norm.weight: present",
        );
        refused(
            &base,
            &|t| drop(t.insert("model.layers.4.linear_attn.in_proj.weight".into(), ("BF16".into(), vec![2048, 2048]))),
            "model.layers.4.linear_attn.in_proj.weight: present",
        );
        refused(&base, &|t| drop(t.insert("mtp.x".into(), ("BF16".into(), vec![1]))), "mtp.x: present");
        refused(
            &base,
            &|t| drop(t.insert("model.layers.1.mlp.experts.160.gate_proj.trellis".into(), ("I16".into(), vec![128, 32, 64]))),
            "model.layers.1.mlp.experts.160.gate_proj.trellis: present",
        );
        refused(
            &base,
            &|t| drop(t.insert("model.layers.2.mlp.shared_expert_gate.weight".into(), ("F32".into(), vec![1, 2048]))),
            "model.layers.2.mlp.shared_expert_gate.weight: present",
        );
        refused(
            &base,
            &|t| drop(t.insert("model.layers.28.input_layernorm.weight".into(), ("BF16".into(), vec![2048]))),
            "model.layers.28.input_layernorm.weight: present",
        );
        // transformers renames q_proj on load; a pack written under the renamed key is not the checkpoint layout
        refused(
            &base,
            &|t| drop(t.insert("model.layers.0.self_attn.q_gate_proj.trellis".into(), ("I16".into(), vec![128, 512, 64]))),
            "model.layers.0.self_attn.q_gate_proj.trellis: not part of the MiniCPM5-MoE recipe",
        );
        // layer 0 is dense: MoE tensors there are refused even though layers 1-27 hold real ones
        refused(
            &base,
            &|t| drop(t.insert("model.layers.0.mlp.experts.0.gate_proj.trellis".into(), ("I16".into(), vec![128, 32, 64]))),
            "model.layers.0.mlp.experts.0.gate_proj.trellis: present",
        );
    }

    #[test]
    fn bf16_and_f32_router_weights_are_accepted_while_other_dtypes_are_refused() {
        let cfg = real();
        let lay = layout(&cfg);
        let f32_pack = lay.tensors_at(4);
        let (errs, claimed) = lay.check(&f32_pack);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(claimed.len(), f32_pack.len());

        // A pack that keeps openbmb's source BF16 for every routed layer's mlp.gate.weight passes.
        let mut bf16_pack = f32_pack.clone();
        for layer in cfg.first_k_dense..cfg.layers {
            bf16_pack.get_mut(&format!("model.layers.{layer}.mlp.gate.weight")).unwrap().0 = "BF16".into();
        }
        let (errs, bf16_claimed) = lay.check(&bf16_pack);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(bf16_claimed, claimed);

        // Invalid dtypes on mlp.gate.weight and BF16 on e_score_correction_bias are still refused.
        for bad in ["F16", "I8", "I16"] {
            refused(
                &bf16_pack,
                &|t| t.get_mut("model.layers.1.mlp.gate.weight").unwrap().0 = bad.into(),
                &format!("model.layers.1.mlp.gate.weight: dtype {bad}, the recipe needs F32 or BF16"),
            );
        }
        refused(
            &bf16_pack,
            &|t| t.get_mut("model.layers.1.mlp.gate.e_score_correction_bias").unwrap().0 = "BF16".into(),
            "model.layers.1.mlp.gate.e_score_correction_bias: dtype BF16, the recipe needs F32",
        );
    }

    #[test]
    fn the_export_reads_source_and_pack_configs_and_refuses_bad_geometry() {
        let pack_dir = dir_with("pack", MINICPM5_CONFIG);
        let pack = for_model(&pack_dir).unwrap();
        std::fs::remove_dir_all(&pack_dir).unwrap();

        let src_dir = dir_with("source", &source_config().to_string());
        let source = for_model(&src_dir).unwrap();
        std::fs::remove_dir_all(&src_dir).unwrap();
        assert_eq!(source, pack, "the quantizer writes the layout of the source checkpoint before it is a pack");
        assert_eq!(source.sha256(), pack.sha256());

        let mut bad: Value = serde_json::from_str(MINICPM5_CONFIG).unwrap();
        bad["num_key_value_heads"] = serde_json::json!(4);
        let bad_dir = dir_with("bad", &bad.to_string());
        let e = for_model(&bad_dir).err().unwrap();
        std::fs::remove_dir_all(&bad_dir).unwrap();
        assert!(e.contains("num_key_value_heads 4"), "{e}");
    }

    #[test]
    fn declaring_the_layout_does_not_move_the_capability_identity() {
        let before = crate::capabilities::family("minicpm5_moe").unwrap().sha256();
        let lay = layout(&real());
        assert_eq!(lay.counts(), (13_157, 112));
        let after = crate::capabilities::family("minicpm5_moe").unwrap().sha256();
        assert_eq!(before, after);
        assert!(after.starts_with("sha256:") && after.len() == 7 + 64);
    }
}
