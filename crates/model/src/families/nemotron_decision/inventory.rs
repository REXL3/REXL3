//! The pack layout of a Nemotron Decision model: every tensor an EXL3 pack holds, declared once from `config.json`
//! ([`layout`], `crate::pack_layout`). The loader's closed-world check and the quantizer's pack writer
//! (`rexl3-serve --pack-layout --model DIR`) read this one declaration.
//!
//! The names are the checkpoint's. Every projection the trunk reads (`self_attn.{q,k,v,o}_proj`,
//! `mlp.{gate,up,down}_proj` of every layer) and the untied `lm_head` are EXL3 linears in a pack; the embedding and the
//! RMSNorm gains stay BF16 tensors as the checkpoint ships them. The ModelOpt source checkpoint's `weight_scale`,
//! `weight_scale_2` and `input_scale` tensors are not carried: they belong to the source encoding. The activation
//! quantization they describe is training metadata and is written into `quantization_config.decision_activation` by
//! the pack writer (`gb-quant::pack_model`).

use super::config::NemotronDecisionConfig;
use crate::pack_layout::{Dtype, Entry, PackLayout, Rule};

fn stored(entries: &mut Vec<Entry>, role: &'static str, name: String, shape: &[usize]) {
    entries.push(Entry { role, rule: Rule::Stored { name, dtype: Dtype::Exactly("BF16"), shape: shape.to_vec() } });
}

fn exl3(entries: &mut Vec<Entry>, role: &'static str, name: String, k: usize, n: usize) {
    entries.push(Entry { role, rule: Rule::Exl3 { name, k, n, note: None, source_rows: None } });
}

/// The layout of a pack of the model `cfg` describes (a config that passed `check_shapes`).
pub fn layout(cfg: &NemotronDecisionConfig) -> PackLayout {
    let mut entries = Vec::new();
    let (h, inter, vocab) = (cfg.hidden, cfg.intermediate, cfg.vocab);
    let (q, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
    stored(&mut entries, "embed", "model.embed_tokens.weight".into(), &[vocab, h]);
    stored(&mut entries, "norm", "model.norm.weight".into(), &[h]);
    exl3(&mut entries, "head", "lm_head".into(), h, vocab);
    for layer in 0..cfg.layers {
        let p = format!("model.layers.{layer}");
        stored(&mut entries, "norm", format!("{p}.input_layernorm.weight"), &[h]);
        stored(&mut entries, "norm", format!("{p}.post_attention_layernorm.weight"), &[h]);
        exl3(&mut entries, "attention", format!("{p}.self_attn.q_proj"), h, q);
        exl3(&mut entries, "attention", format!("{p}.self_attn.k_proj"), h, kv);
        exl3(&mut entries, "attention", format!("{p}.self_attn.v_proj"), h, kv);
        exl3(&mut entries, "attention", format!("{p}.self_attn.o_proj"), q, h);
        exl3(&mut entries, "mlp", format!("{p}.mlp.gate_proj"), h, inter);
        exl3(&mut entries, "mlp", format!("{p}.mlp.up_proj"), h, inter);
        exl3(&mut entries, "mlp", format!("{p}.mlp.down_proj"), inter, h);
    }
    entries.push(Entry {
        role: "",
        rule: Rule::Absent { prefix: format!("model.layers.{}.", cfg.layers), why: "the config has fewer layers".into() },
    });
    PackLayout { family: "nemotron_decision", recipe: "Nemotron Decision", entries, stray_exempt: vec![], stray_summary: true }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::reference_config;
    use super::*;

    #[test]
    fn the_layout_counts_by_hand() {
        let lay = layout(&reference_config());
        let (exl3, stored) = lay.counts();
        assert_eq!((exl3, stored), (1 + 34 * 7, 2 + 34 * 2));
        assert_eq!(lay.family, "nemotron_decision");
    }

    #[test]
    fn a_pack_written_to_the_layout_passes_and_an_edited_one_is_refused_by_name() {
        let lay = layout(&reference_config());
        let tensors = lay.tensors_at(4);
        let (errors, claimed) = lay.check(&tensors);
        assert!(errors.is_empty(), "{errors:#?}");
        assert_eq!(claimed.len(), tensors.len());
        assert!(claimed.contains("model.layers.0.self_attn.q_proj.trellis"));
        assert!(claimed.contains("lm_head.svh"));

        let mut edited = tensors.clone();
        edited.remove("model.layers.0.self_attn.q_proj.suh");
        let (errors, _) = lay.check(&edited);
        assert!(errors.iter().any(|e| e.contains("model.layers.0.self_attn.q_proj")), "{errors:#?}");

        let mut edited = tensors;
        edited.insert("model.layers.0.self_attn.q_proj.weight".into(), ("BF16".into(), vec![4096, 4096]));
        let (errors, _) = lay.check(&edited);
        assert!(errors.iter().any(|e| e.contains("not part of the Nemotron Decision recipe")), "{errors:#?}");
    }
}
