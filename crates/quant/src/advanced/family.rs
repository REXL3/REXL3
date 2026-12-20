//! What the advanced stages need to know about a model family, behind one interface ([`FamilyAdapter`]):
//!
//! - the groups a scan substitutes (`L{L}.routed_experts`, `L{L}.linears`, `head`), the names the KL attribution tool
//!   (`tools/quant_attribution`) uses;
//! - per recipe group and layer, the input statistic its encode needs and the capture step that records it
//!   ([`StatNeed`]), for the statistic inventory and the encode refusal;
//! - the config keys that change the model's arithmetic, for the pin-drift check;
//! - the read schedule: what a decoded token reads, for pricing a plan at the serving operating point.
//!
//! [`HyV4Flash`] is the first family; [`Tiny`] is a synthetic family for tests. A new family implements the trait and is
//! added to [`adapter_for`].

use crate::hy_v4_flash::roles::{Attention, Geometry};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeSet;

/// A group a scan configuration can substitute.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ScanGroup {
    pub name: String,
    pub kind: String,
    pub layer: Option<usize>,
}

/// Which capture step records a statistic.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "state", content = "how", rename_all = "snake_case")]
pub enum Provider {
    /// a capture step that exists: the command and switches that record it
    Step(String),
    /// no capture step records it yet: what is planned instead
    NotYet(String),
}

/// One statistic an encode of a recipe needs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct StatNeed {
    /// the recipe group (`routed_experts`, `attention_large`, ...)
    pub group: String,
    pub layer: Option<usize>,
    /// which tensors of the group read it
    pub readers: String,
    /// the statistic's name in a capture folder
    pub statistic: String,
    /// its width
    pub k: usize,
    pub provider: Provider,
}

/// The recipe settings that decide which statistics an encode needs.
#[derive(Clone, Debug, Default)]
pub struct RecipeNeeds {
    /// the recipe groups the recipe quantizes
    pub quantized: BTreeSet<String>,
    /// routed gate/up from each expert's own rows instead of the layer-wide input
    pub per_expert_gate_up: bool,
    /// the attention projections the current recipe keeps (q_a, kv_a, kv_b, layer 0's attention)
    pub attention_other: bool,
}

/// What one decoded token reads, for pricing.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Schedule {
    pub layers: usize,
    pub moe_layers: usize,
    pub experts: usize,
    pub experts_per_token: usize,
}

/// How a config key is classed by the pin-drift check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyClass {
    /// changes the forward's arithmetic: statistics captured under the old value do not hold
    Numerics,
    /// changes generation or the rows' rendering (stop tokens, template ids), not the forward
    Generation,
    /// bookkeeping only
    Bookkeeping,
    /// not listed for this family: treated as numerics until classed
    Unclassified,
}

pub trait FamilyAdapter {
    fn family(&self) -> &str;
    /// the recipe groups this family's recipes name
    fn recipe_groups(&self) -> &[&str];
    fn scan_groups(&self) -> Vec<ScanGroup>;
    fn stat_needs(&self, needs: &RecipeNeeds) -> Vec<StatNeed>;
    fn schedule(&self) -> Schedule;
    /// the class of a (dotted) config key
    fn key_class(&self, key: &str) -> KeyClass;
}

/// Keys every family treats alike.
fn common_class(key: &str) -> Option<KeyClass> {
    let leaf = key.rsplit('.').next().unwrap_or(key);
    const BOOK: &[&str] = &[
        "transformers_version",
        "_name_or_path",
        "use_cache",
        "auto_map",
        "processor_class",
        "output_router_logits",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
        "_commit_hash",
        "model_type_version",
    ];
    if BOOK.contains(&leaf) {
        return Some(KeyClass::Bookkeeping);
    }
    if leaf.ends_with("_token_id") || leaf.ends_with("_token_ids") || leaf == "chat_template" {
        return Some(KeyClass::Generation);
    }
    None
}

/// Hy4 flash (`hy_v4_flash`).
pub struct HyV4Flash {
    pub g: Geometry,
    pub experts_per_token: usize,
}

impl HyV4Flash {
    pub fn from_config(config: &Value) -> Result<HyV4Flash, String> {
        let g = Geometry::from_config(config)?;
        let t = config.get("text_config").unwrap_or(config);
        let experts_per_token =
            t.get("num_experts_per_tok")
                .and_then(Value::as_u64)
                .ok_or("config.json: `text_config.num_experts_per_tok` is missing or not a number")? as usize;
        Ok(HyV4Flash { g, experts_per_token })
    }
}

const FIRST: &str = "`hy4-capture` (the MoE pass)";
const SECOND_ATTN: &str = "`hy4-capture --resumable --no-moe` (the second pass: attention, layers >= 1)";
const SECOND_DENSE: &str =
    "`hy4-capture --resumable --no-moe --dense-and-head` (the second pass: layer 0's dense MLP and the head)";

impl FamilyAdapter for HyV4Flash {
    fn family(&self) -> &str {
        "hy_v4_flash"
    }

    fn recipe_groups(&self) -> &[&str] {
        &[
            "routed_experts",
            "shared_expert",
            "latent_projections",
            "attention_large",
            "attention_other",
            "dense_mlp",
            "head",
            "drafter",
        ]
    }

    fn scan_groups(&self) -> Vec<ScanGroup> {
        let mut out = Vec::new();
        for l in 0..self.g.layers() {
            if self.g.moe[l] {
                out.push(ScanGroup { name: format!("L{l}.routed_experts"), kind: "routed_experts".into(), layer: Some(l) });
            }
            out.push(ScanGroup { name: format!("L{l}.linears"), kind: "linears".into(), layer: Some(l) });
        }
        out.push(ScanGroup { name: "head".into(), kind: "head".into(), layer: None });
        out
    }

    fn stat_needs(&self, n: &RecipeNeeds) -> Vec<StatNeed> {
        let g = &self.g;
        let q = |grp: &str| n.quantized.contains(grp);
        let mut out = Vec::new();
        let mut need = |group: &str, layer: Option<usize>, readers: &str, statistic: String, k: usize, provider: Provider| {
            out.push(StatNeed { group: group.into(), layer, readers: readers.into(), statistic, k, provider })
        };
        let step = |s: &str| Provider::Step(s.into());
        for l in 0..g.layers() {
            let at = Some(l);
            if g.moe[l] {
                // the routed experts are always quantized
                if n.per_expert_gate_up {
                    for e in 0..g.experts {
                        need("routed_experts", at, &format!("expert {e} gate_proj, up_proj"), format!("expert_in.{e}"), g.latent,
                            Provider::NotYet("no capture step records each expert's own gate/up input yet (planned: a per-expert gate/up statistic in the MoE pass)".into()));
                    }
                } else {
                    need("routed_experts", at, "every expert's gate_proj, up_proj", "latent_in".into(), g.latent, step(FIRST));
                }
                for e in 0..g.experts {
                    need(
                        "routed_experts",
                        at,
                        &format!("expert {e} down_proj"),
                        format!("expert_act.{e}"),
                        g.expert_inter,
                        step(FIRST),
                    );
                }
                if q("shared_expert") {
                    need("shared_expert", at, "shared gate_proj, up_proj", "full".into(), g.hidden, step(FIRST));
                    need("shared_expert", at, "shared down_proj", "shared_act".into(), g.expert_inter, step(FIRST));
                }
                if q("latent_projections") {
                    need("latent_projections", at, "routed_expert_down_proj", "full".into(), g.hidden, step(FIRST));
                    need("latent_projections", at, "routed_expert_up_proj", "latent_out".into(), g.latent, step(FIRST));
                }
            } else if q("dense_mlp") {
                need("dense_mlp", at, "gate_proj, up_proj", "dense.hidden".into(), g.hidden, step(SECOND_DENSE));
                need("dense_mlp", at, "down_proj", "dense.act".into(), g.dense_mlp, step(SECOND_DENSE));
            }
            let (heads, _, _, v) = match g.attention[l] {
                Attention::Sparse => g.sparse_heads,
                Attention::Sliding => g.sliding_heads,
            };
            if q("attention_large") && l >= 1 {
                need("attention_large", at, "linear_gate", "attn.hidden".into(), g.hidden, step(SECOND_ATTN));
                need("attention_large", at, "q_b_proj", "attn.q_latent".into(), g.q_rank, step(SECOND_ATTN));
                need("attention_large", at, "o_proj", "attn.heads_out".into(), heads * v, step(SECOND_ATTN));
            }
            if n.attention_other {
                if l >= 1 {
                    need(
                        "attention_other",
                        at,
                        "q_a_proj, kv_a_proj_with_mqa",
                        "attn.hidden".into(),
                        g.hidden,
                        Provider::NotYet(
                            "the statistic is recorded (second pass) but the recipe has no route from it to q_a/kv_a yet".into(),
                        ),
                    );
                }
                need(
                    "attention_other",
                    at,
                    "kv_b_proj",
                    "attn.kv_latent".into(),
                    g.kv_rank,
                    Provider::NotYet("no capture step records the kv latent yet (planned in the capture's next version)".into()),
                );
                if l == 0 {
                    need(
                        "attention_other",
                        at,
                        "layer 0 attention",
                        "attn.hidden".into(),
                        g.hidden,
                        Provider::NotYet("the capture records attention from layer 1 only".into()),
                    );
                }
            }
        }
        if q("head") {
            need("head", None, "lm_head", "head.hidden".into(), g.hidden, step(SECOND_DENSE));
        }
        if q("drafter") {
            for d in 0..g.drafter_layers {
                need(
                    "drafter",
                    None,
                    &format!("built-in drafter layer {d}"),
                    format!("dfly.{d}.*"),
                    g.hidden,
                    Provider::NotYet("no capture step records the built-in drafter's linear inputs yet".into()),
                );
            }
        }
        out
    }

    fn schedule(&self) -> Schedule {
        Schedule {
            layers: self.g.layers(),
            moe_layers: self.g.moe.iter().filter(|m| **m).count(),
            experts: self.g.experts,
            experts_per_token: self.experts_per_token,
        }
    }

    fn key_class(&self, key: &str) -> KeyClass {
        if let Some(c) = common_class(key) {
            return c;
        }
        let leaf = key.rsplit('.').next().unwrap_or(key);
        const GEN: &[&str] = &["speculative_config", "dfly_block_size", "num_speculative_tokens", "draft_sample_method"];
        const BOOK: &[&str] = &["quantization_config", "quant_method"];
        const NUM: &[&str] = &[
            "engram_fp8_embedding",
            "routed_scaling_factor",
            "rms_norm_eps",
            "rope_theta",
            "rope_scaling",
            "norm_topk_prob",
            "moe_router_use_sigmoid",
            "moe_router_enable_expert_bias",
            "sliding_window",
            "index_topk",
            "qk_norm",
            "sandwich_norm",
            "dsa_skip_attn_post_norm",
            "engram_seed",
            "engram_embed_random_seed",
            "engram_isolate_fffd_namespace",
            "engram_layer_ids",
            "num_experts_per_tok",
            "topk_group",
            "hidden_act",
            "dtype",
            "torch_dtype",
            "hc_mult",
            "mlp_layer_types",
            "layer_types",
            "indexer_types",
        ];
        if key.starts_with("speculative_config") || GEN.contains(&leaf) {
            KeyClass::Generation
        } else if key.starts_with("quantization_config") || BOOK.contains(&leaf) {
            KeyClass::Bookkeeping
        } else if NUM.contains(&leaf)
            || leaf.starts_with("compressed_indexer_")
            || leaf.ends_with("_size")
            || leaf.ends_with("_dim")
            || leaf.ends_with("_heads")
            || leaf.ends_with("_experts")
            || leaf.ends_with("_rank")
            || leaf.starts_with("num_")
        {
            KeyClass::Numerics
        } else {
            KeyClass::Unclassified
        }
    }
}

/// MiniCPM5-MoE (`minicpm5_moe`): one dense layer, then routed MoE layers whose capture records each expert's own
/// pre-router input (`.input`) and post-activation (`.mid`) statistic.
pub struct MiniCpm5Moe {
    pub layers: usize,
    pub first_k_dense: usize,
    pub experts: usize,
    pub experts_per_token: usize,
    pub hidden: usize,
    pub dense_intermediate: usize,
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    pub attention_out: usize,
}

impl MiniCpm5Moe {
    pub fn from_config(config: &Value) -> Result<MiniCpm5Moe, String> {
        let u = |k: &str| -> Result<usize, String> {
            config
                .get(k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: `{k}` is missing or not a number"))
        };
        let (layers, hidden, heads) = (u("num_hidden_layers")?, u("hidden_size")?, u("num_attention_heads")?);
        let head_dim = config.get("head_dim").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(hidden / heads.max(1));
        let moe_intermediate = u("moe_intermediate_size")?;
        let n_shared = config.get("n_shared_experts").and_then(Value::as_u64).unwrap_or(1) as usize;
        Ok(MiniCpm5Moe {
            layers,
            first_k_dense: u("first_k_dense_replace")?,
            experts: u("n_routed_experts")?,
            experts_per_token: u("num_experts_per_tok")?,
            hidden,
            dense_intermediate: u("intermediate_size")?,
            moe_intermediate,
            shared_intermediate: n_shared * moe_intermediate,
            attention_out: heads * head_dim,
        })
    }

    fn moe(&self, l: usize) -> bool {
        l >= self.first_k_dense
    }
}

const MINICPM5_CAPTURE: &str = "`capture.py` (the MiniCPM5 layerwise MoE capture)";

impl FamilyAdapter for MiniCpm5Moe {
    fn family(&self) -> &str {
        "minicpm5_moe"
    }

    fn recipe_groups(&self) -> &[&str] {
        &["routed_experts", "shared_expert", "mlp", "attention", "head"]
    }

    fn scan_groups(&self) -> Vec<ScanGroup> {
        let mut out = Vec::new();
        for l in 0..self.layers {
            if self.moe(l) {
                out.push(ScanGroup { name: format!("L{l}.routed_experts"), kind: "routed_experts".into(), layer: Some(l) });
            }
            out.push(ScanGroup { name: format!("L{l}.linears"), kind: "linears".into(), layer: Some(l) });
        }
        out.push(ScanGroup { name: "head".into(), kind: "head".into(), layer: None });
        out
    }

    fn stat_needs(&self, n: &RecipeNeeds) -> Vec<StatNeed> {
        let q = |grp: &str| n.quantized.contains(grp);
        let mut out = Vec::new();
        let mut need = |group: &str, layer: Option<usize>, readers: &str, statistic: String, k: usize| {
            out.push(StatNeed {
                group: group.into(),
                layer,
                readers: readers.into(),
                statistic,
                k,
                provider: Provider::Step(MINICPM5_CAPTURE.into()),
            })
        };
        for l in 0..self.layers {
            let at = Some(l);
            let p = format!("model.layers.{l}");
            if self.moe(l) {
                // the routed experts are always quantized; each has its own input and activation statistic
                for e in 0..self.experts {
                    need(
                        "routed_experts",
                        at,
                        &format!("expert {e} gate_proj, up_proj"),
                        format!("{p}.mlp.experts.{e}.input"),
                        self.hidden,
                    );
                    need(
                        "routed_experts",
                        at,
                        &format!("expert {e} down_proj"),
                        format!("{p}.mlp.experts.{e}.mid"),
                        self.moe_intermediate,
                    );
                }
                if q("shared_expert") {
                    need("shared_expert", at, "shared gate_proj, up_proj", format!("{p}.mlp.input"), self.hidden);
                    need("shared_expert", at, "shared down_proj", format!("{p}.mlp.shared_mid"), self.shared_intermediate);
                }
            } else if q("mlp") {
                need("mlp", at, "gate_proj, up_proj", format!("{p}.mlp.mlp_in"), self.hidden);
                need("mlp", at, "down_proj", format!("{p}.mlp.mlp_mid"), self.dense_intermediate);
            }
            if q("attention") {
                need("attention", at, "q_proj, k_proj, v_proj", format!("{p}.self_attn.attn_in"), self.hidden);
                need("attention", at, "o_proj", format!("{p}.self_attn.attn_o"), self.attention_out);
            }
        }
        if q("head") {
            need("head", None, "lm_head", "head.hidden".into(), self.hidden);
        }
        out
    }

    fn schedule(&self) -> Schedule {
        Schedule {
            layers: self.layers,
            moe_layers: (0..self.layers).filter(|l| self.moe(*l)).count(),
            experts: self.experts,
            experts_per_token: self.experts_per_token,
        }
    }

    fn key_class(&self, key: &str) -> KeyClass {
        if let Some(c) = common_class(key) {
            return c;
        }
        let leaf = key.rsplit('.').next().unwrap_or(key);
        const NUM: &[&str] = &[
            "hidden_act",
            "rms_norm_eps",
            "rope_theta",
            "rope_scaling",
            "routed_scaling_factor",
            "use_gated_attention",
            "tie_word_embeddings",
            "torch_dtype",
            "dtype",
        ];
        if NUM.contains(&leaf)
            || leaf.starts_with("num_")
            || leaf.starts_with("n_")
            || leaf.ends_with("_size")
            || leaf.ends_with("_dim")
            || leaf.ends_with("_heads")
            || leaf.ends_with("_experts")
            || leaf.starts_with("first_k_dense")
        {
            KeyClass::Numerics
        } else {
            KeyClass::Unclassified
        }
    }
}

/// A synthetic family for tests: `layers` MoE layers of `experts` experts, top-`top` routing, `k`-wide inputs.
pub struct Tiny {
    pub layers: usize,
    pub experts: usize,
    pub top: usize,
    pub k: usize,
}

impl FamilyAdapter for Tiny {
    fn family(&self) -> &str {
        "tiny"
    }
    fn recipe_groups(&self) -> &[&str] {
        &["routed_experts", "linears"]
    }
    fn scan_groups(&self) -> Vec<ScanGroup> {
        let mut v = Vec::new();
        for l in 0..self.layers {
            v.push(ScanGroup { name: format!("L{l}.linears"), kind: "linears".into(), layer: Some(l) });
            v.push(ScanGroup { name: format!("L{l}.routed_experts"), kind: "routed_experts".into(), layer: Some(l) });
        }
        v
    }
    fn stat_needs(&self, n: &RecipeNeeds) -> Vec<StatNeed> {
        let mut v = Vec::new();
        for l in 0..self.layers {
            v.push(StatNeed {
                group: "routed_experts".into(),
                layer: Some(l),
                readers: "experts".into(),
                statistic: "latent_in".into(),
                k: self.k,
                provider: Provider::Step("tiny capture".into()),
            });
            if n.quantized.contains("linears") {
                v.push(StatNeed {
                    group: "linears".into(),
                    layer: Some(l),
                    readers: "A".into(),
                    statistic: "attn.hidden".into(),
                    k: self.k,
                    provider: Provider::Step("tiny capture --attention".into()),
                });
            }
        }
        v
    }
    fn schedule(&self) -> Schedule {
        Schedule { layers: self.layers, moe_layers: self.layers, experts: self.experts, experts_per_token: self.top }
    }
    fn key_class(&self, key: &str) -> KeyClass {
        common_class(key).unwrap_or(if key.ends_with("eps") { KeyClass::Numerics } else { KeyClass::Unclassified })
    }
}

/// The adapter for a model folder's `config.json` (or a config file).
pub fn adapter_for(config: &Value) -> Result<Box<dyn FamilyAdapter>, String> {
    let mt = config.get("model_type").and_then(Value::as_str).unwrap_or("");
    let arch = config["architectures"][0].as_str().unwrap_or("");
    if mt == "hy_v4_flash" || arch == "HYV4FlashForConditionalGeneration" {
        return Ok(Box::new(HyV4Flash::from_config(config)?));
    }
    if mt == "minicpm5_moe" || matches!(arch, "MiniCPM5MoEForCausalLM" | "MiniCPM5MoeForCausalLM") {
        return Ok(Box::new(MiniCpm5Moe::from_config(config)?));
    }
    Err(format!(
        "model_type `{mt}` (architecture `{arch}`): the advanced stages have no adapter for this family yet; families with one: hy_v4_flash, minicpm5_moe"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flash() -> HyV4Flash {
        let c: Value = serde_json::from_str(include_str!("../../testdata/hy_v4_flash/config_excerpt.json")).unwrap();
        let mut c = c;
        c["text_config"]["num_experts_per_tok"] = 16.into();
        HyV4Flash::from_config(&c).unwrap()
    }

    #[test]
    fn hy4_flash_groups_schedule_and_needs_follow_the_config() {
        let f = flash();
        let g = f.scan_groups();
        assert_eq!(g.iter().filter(|x| x.kind == "routed_experts").count(), 41);
        assert_eq!(g.iter().filter(|x| x.kind == "linears").count(), 42);
        assert_eq!(f.schedule(), Schedule { layers: 42, moe_layers: 41, experts: 512, experts_per_token: 16 });
        let base = f.stat_needs(&RecipeNeeds::default());
        // per MoE layer: one gate/up statistic and 512 down statistics
        assert_eq!(base.len(), 41 * 513);
        let all = RecipeNeeds {
            quantized: ["shared_expert", "latent_projections", "attention_large", "dense_mlp", "head"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            ..Default::default()
        };
        let n = f.stat_needs(&all);
        assert!(n.iter().any(|s| s.statistic == "head.hidden" && s.k == 3072));
        let o = n.iter().find(|s| s.statistic == "attn.heads_out" && s.layer == Some(2)).unwrap();
        assert!(o.k == 8192 || o.k == 16384);
        assert!(n.iter().any(|s| s.statistic == "dense.act" && s.k == 13824 && s.layer == Some(0)));
        let pe = f.stat_needs(&RecipeNeeds { per_expert_gate_up: true, ..Default::default() });
        assert!(pe.iter().any(|s| s.statistic == "expert_in.7" && matches!(s.provider, Provider::NotYet(_))));
    }

    #[test]
    fn config_keys_are_classed() {
        let f = flash();
        assert_eq!(f.key_class("text_config.engram_fp8_embedding"), KeyClass::Numerics);
        assert_eq!(f.key_class("dfly_block_size"), KeyClass::Generation);
        assert_eq!(f.key_class("text_config.eos_token_id"), KeyClass::Generation);
        assert_eq!(f.key_class("transformers_version"), KeyClass::Bookkeeping);
        assert_eq!(f.key_class("text_config.some_new_switch"), KeyClass::Unclassified);
        assert!(adapter_for(&serde_json::json!({"model_type": "llama"})).err().unwrap().contains("no adapter"));
    }
}
