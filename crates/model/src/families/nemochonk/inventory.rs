//! The NemoChonk pack layout (`tensor_inventory_nemochonk`): every tensor a pack of one model holds, declared once from its
//! `params.json` ([`layout`]), and the closed-world check of a pack directory against it ([`check_dir`]).
//!
//! The names are the source checkpoint's (`mistralai/NemoChonk-Nano-95B-A7B-Preview` and `mistralai/NemoChonk-Flash-422B-A24B-Preview`, consolidated form), with one rewrite: a
//! quantized linear `<name>.weight` (`[n, k]`, with its `.qscale_weight` or `.weight_scale` when the source is block-scaled)
//! becomes the EXL3 linear `<name>` (`k -> n`). What is quantized and what is stored as the source has it is the quantizer's
//! NemoChonk rule (ARCHITECTURE.md section 12, the pack writer's `rexl3.pack-layout.v1` document):
//!
//! * EXL3: the routed experts' `w1` and `w2`, the Gated DeltaProduct projections `wq`, `wk`, `wv`, `wo_gate`, `wo`, the sparse
//!   attention's `wq`, `wk`, `wv`, `wo`, the shared experts, the dense feed-forwards, the latent `routed_expert_down_proj` and
//!   `routed_expert_up_proj`, `mtp_linear` and the head `output`;
//! * stored: the embedding, every norm (the indexer's LayerNorms with their biases), the residual connection scalars and the final
//!   readout, the router (`gate` BF16, `router_biases` F32), the Gated DeltaProduct's decay, beta, convolution and output-norm
//!   weights, and the indexer's `wq_b` (BF16 with its F32 block scales), `wk` and `weights_proj`.
//!
//! The roles are the pack writer's (`gdp_proj`, `dsa_proj`, `expert`, `latent_proj`, `shared_expert`, `mlp`, `head`, `mtp` for
//! the drafter's quantized linears; `gdp_small`, `indexer`, `router`, `norm`, `connection`, `final_norm`, `embedding` for stored
//! tensors), so the exported tensor list is the writer's (`the_truncated_layout_is_the_pack_writers` pins it).
//!
//! A truncated pack (`config.json` `rexl3_truncated`, [`super::config`]) declares only its blocks; every later sublayer, the
//! drafter and (when the marker says so) the tower are absent rules, so a pack with more than it says is refused by name. The
//! vision tower, when a pack has it, is claimed as a whole here, so a text-only boot does not depend on it; [`check_vision`] checks
//! its tensors one by one when the tower is loaded.

use super::config::{FfnKind, MixerKind, NemoChonkConfig, VOCAB};
use crate::pack_layout::{Dtype, Entry, PackLayout, Rule};
use std::collections::BTreeMap;
use std::path::Path;

/// The pack writer's recipe line, as its layout document states it.
pub const RECIPE: &str = "nemochonk EXL3: routed experts, GDP, sparse attention, shared and dense feed-forwards, latent projections, mtp_linear and head as EXL3; everything else as stored";

/// Inputs per block scale of the source's block-scaled BF16 linears (`params.json` `quantization.block_size_in`; one row per
/// block, `block_size_out` 1): the indexer's `wq_b.qscale_weight` is `[outputs, dim / 32]`. A checkpoint without the block has no
/// such tensor.
pub const SOURCE_SCALE_BLOCK: usize = 32;

/// The vision tower's and its adapter's tensor prefixes in the source checkpoint.
pub const VISION_PREFIXES: [&str; 4] = ["vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter."];

/// The tensors of a pack directory: name -> (dtype, shape), from every `*.safetensors` file's header.
pub type Tensors = BTreeMap<String, (String, Vec<usize>)>;

/// The 276 tensors of the vision tower, the patch merger and the adapter to a text model of width `dim`, all BF16: name and shape.
pub fn vision_tensors(dim: usize) -> Vec<(String, Vec<usize>)> {
    let (w, inter) = (gb_cuda::pixtral_vision::HIDDEN, gb_cuda::pixtral_vision::INTER);
    let mut v = vec![
        ("vision_encoder.patch_conv.weight".to_string(), vec![w, 3, 14, 14]),
        ("vision_encoder.ln_pre.weight".to_string(), vec![w]),
    ];
    for l in 0..super::vision::LAYERS {
        for (name, shape) in [
            ("attention.wq", vec![w, w]),
            ("attention.wk", vec![w, w]),
            ("attention.wv", vec![w, w]),
            ("attention.wo", vec![w, w]),
            ("feed_forward.w1", vec![inter, w]),
            ("feed_forward.w2", vec![w, inter]),
            ("feed_forward.w3", vec![inter, w]),
            ("attention_norm", vec![w]),
            ("ffn_norm", vec![w]),
        ] {
            v.push((format!("vision_encoder.transformer.layers.{l}.{name}.weight"), shape));
        }
    }
    v.extend([
        ("pre_mm_projector_norm.weight".to_string(), vec![w]),
        ("patch_merger.merging_layer.weight".to_string(), vec![w, 4 * w]),
        ("vision_language_adapter.w_in.weight".to_string(), vec![dim, w]),
        ("vision_language_adapter.w_out.weight".to_string(), vec![dim, dim]),
    ]);
    v
}

/// The tower's tensors of a scanned pack against [`vision_tensors`]: each present, BF16 and of its shape, and nothing else under
/// [`VISION_PREFIXES`]. A refusal names the first [`FINDINGS_NAMED`] findings.
pub fn check_vision(ck: &gb_exl3::checkpoint::Checkpoint, dim: usize) -> Result<(), String> {
    let want: BTreeMap<String, Vec<usize>> = vision_tensors(dim).into_iter().collect();
    let mut errors = Vec::new();
    for (name, shape) in &want {
        match ck.plain.get(name) {
            None => errors.push(format!("{name} is missing")),
            Some(e) if e.dtype != "BF16" || e.shape != *shape => {
                errors.push(format!("{name} is {} {:?}, not BF16 {shape:?}", e.dtype, e.shape))
            }
            Some(_) => {}
        }
    }
    let ours = |n: &&String| VISION_PREFIXES.iter().any(|p| n.starts_with(p));
    let extra = ck.plain.keys().chain(ck.groups.keys()).chain(ck.bad.keys()).filter(ours).filter(|n| !want.contains_key(*n));
    errors.extend(extra.map(|n| format!("{n} is not a tensor of the tower")));
    if errors.is_empty() {
        return Ok(());
    }
    let more = errors.len().saturating_sub(FINDINGS_NAMED);
    errors.truncate(FINDINGS_NAMED);
    Err(format!("{}{}", errors.join("; "), if more > 0 { format!("; ... and {more} more findings") } else { String::new() }))
}

struct Decl(Vec<Entry>);

impl Decl {
    fn exl3(&mut self, role: &'static str, name: String, k: usize, n: usize) {
        self.0.push(Entry { role, rule: Rule::Exl3 { name, k, n, note: None, source_rows: None } });
    }
    fn stored(&mut self, role: &'static str, name: String, dtype: &'static str, shape: &[usize]) {
        self.0.push(Entry { role, rule: Rule::Stored { name, dtype: Dtype::Exactly(dtype), shape: shape.to_vec() } });
    }
    fn bf16(&mut self, role: &'static str, name: String, shape: &[usize]) {
        self.stored(role, name, "BF16", shape);
    }
    fn absent(&mut self, prefix: String, why: &str) {
        self.0.push(Entry { role: "", rule: Rule::Absent { prefix, why: why.into() } });
    }

    /// A residual connection's three scalars per stream (`reader.read_logit`, `writer.write_logit`,
    /// `writer.discount.retention_logit`).
    fn connection(&mut self, at: &str) {
        for n in ["reader.read_logit", "writer.discount.retention_logit", "writer.write_logit"] {
            self.bf16("connection", format!("{at}.{n}"), &[super::config::STREAMS]);
        }
    }

    /// One sparse-attention layer under `l` (`layers.<i>` or `mtp_layers.0`); `proj` is the role of its quantized linears.
    fn dsa(&mut self, l: &str, c: &NemoChonkConfig, d: &super::config::DsaShape, proj: &'static str) {
        let dim = c.geom.dim;
        let (q, kv) = (d.heads * d.head_dim, d.kv_heads * d.head_dim);
        self.exl3(proj, format!("{l}.attention.wq"), dim, q);
        self.exl3(proj, format!("{l}.attention.wk"), dim, kv);
        self.exl3(proj, format!("{l}.attention.wv"), dim, kv);
        self.exl3(proj, format!("{l}.attention.wo"), q, dim);
        let iq = d.index_heads * d.index_dim;
        let i = format!("{l}.attention.indexer");
        self.bf16("indexer", format!("{i}.wq_b.weight"), &[iq, dim]);
        if c.fp8_linears {
            self.stored("indexer", format!("{i}.wq_b.qscale_weight"), "F32", &[iq, dim / SOURCE_SCALE_BLOCK]);
        }
        self.bf16("indexer", format!("{i}.wk.weight"), &[d.index_dim, dim]);
        self.bf16("indexer", format!("{i}.weights_proj.weight"), &[d.index_heads, dim]);
        for (n, w) in [("k_norm", d.index_dim), ("q_input_norm", dim)] {
            self.bf16("indexer", format!("{i}.{n}.weight"), &[w]);
            self.bf16("indexer", format!("{i}.{n}.bias"), &[w]);
        }
    }

    /// The latent mixture of experts under `l` (the mixer's sublayer, where the source keeps it); `mtp` names the drafter's
    /// quantized linears `mtp` as the writer does.
    fn moe(&mut self, l: &str, c: &NemoChonkConfig, mtp: bool) {
        let (m, dim) = (&c.moe, c.geom.dim);
        let (expert, latent, shared) = if mtp { ("mtp", "mtp", "mtp") } else { ("expert", "latent_proj", "shared_expert") };
        for e in 0..m.experts {
            self.exl3(expert, format!("{l}.experts.{e}.w1"), m.latent, m.hidden);
            self.exl3(expert, format!("{l}.experts.{e}.w2"), m.hidden, m.latent);
        }
        self.bf16("router", format!("{l}.gate.weight"), &[m.experts, dim]);
        self.stored("router", format!("{l}.router_biases"), "F32", &[m.experts]);
        self.exl3(latent, format!("{l}.routed_expert_down_proj"), dim, m.latent);
        self.exl3(latent, format!("{l}.routed_expert_up_proj"), m.latent, dim);
        self.bf16("norm", format!("{l}.routed_expert_norm.weight"), &[m.latent]);
        self.exl3(shared, format!("{l}.shared_experts.w1"), dim, m.hidden);
        self.exl3(shared, format!("{l}.shared_experts.w2"), m.hidden, dim);
        // the drafter's block has the routed experts' own read only in a model with that shortcut
        if !mtp || c.mtp.is_some_and(|m| m.shortcut) {
            self.bf16("norm", format!("{l}.shortcut_moe_pre_norm.weight"), &[dim]);
        }
        self.bf16("norm", format!("{l}.ffn_norm.weight"), &[dim]);
    }
}

/// The pack layout of the model `cfg` describes (a truncated trunk declares only its own blocks).
pub fn layout(cfg: &NemoChonkConfig) -> PackLayout {
    let mut d = Decl(Vec::new());
    let (g, dim) = (&cfg.gdp, cfg.geom.dim);
    for b in &cfg.blocks {
        let l = format!("layers.{}", b.mixer_sublayer);
        d.connection(&format!("{l}.attention_connection"));
        d.bf16("norm", format!("{l}.attention_norm.weight"), &[dim]);
        match b.mixer {
            MixerKind::Gdp => {
                let (q, k, v, o) = (
                    g.heads * g.key_dim,
                    g.heads * g.updates * g.key_dim,
                    g.heads * g.updates * g.value_dim,
                    g.heads * g.value_dim,
                );
                for (n, out) in [("wq", q), ("wk", k), ("wv", v), ("wo_gate", o)] {
                    d.exl3("gdp_proj", format!("{l}.attention.{n}"), dim, out);
                }
                d.exl3("gdp_proj", format!("{l}.attention.wo"), o, dim);
                d.bf16("gdp_small", format!("{l}.attention.w_decay.weight"), &[g.heads, dim]);
                d.bf16("gdp_small", format!("{l}.attention.w_beta.weight"), &[g.heads * g.updates, dim]);
                for (n, ch) in [("q", q), ("k", k), ("v", v)] {
                    d.bf16("gdp_small", format!("{l}.attention.{n}_conv1d.weight"), &[ch, g.conv_taps]);
                }
                d.bf16("gdp_small", format!("{l}.attention.o_norm.weight"), &[o]);
                d.bf16("gdp_small", format!("{l}.attention.decay.A_log"), &[g.heads]);
                d.bf16("gdp_small", format!("{l}.attention.decay.dt_bias"), &[g.heads]);
            }
            MixerKind::Dsa => d.dsa(&l, cfg, &cfg.dsa, "dsa_proj"),
        }
        match b.ffn {
            None => {}
            Some((FfnKind::Dense, f)) => {
                let f = format!("layers.{f}");
                d.exl3("mlp", format!("{f}.ffn.ffn.w1"), dim, cfg.dense_hidden);
                d.exl3("mlp", format!("{f}.ffn.ffn.w2"), cfg.dense_hidden, dim);
                d.connection(&format!("{f}.ffn_connection"));
                d.bf16("norm", format!("{f}.ffn_norm.weight"), &[dim]);
            }
            Some((FfnKind::LatentMoe, _)) => {
                d.moe(&l, cfg, false);
                d.connection(&format!("{l}.ffn_connection"));
                d.bf16("connection", format!("{l}.shortcut_moe_reader.read_logit"), &[super::config::STREAMS]);
            }
        }
    }
    if let Some(from) = cfg.truncated_from {
        for s in cfg.sublayers()..from {
            d.absent(format!("layers.{s}."), "the pack is truncated (`rexl3_truncated`): this sublayer is past its cut");
        }
    }
    match &cfg.mtp {
        Some(m) => {
            d.dsa("mtp_layers.0", cfg, &m.dsa, "mtp");
            d.moe("mtp_layers.0", cfg, true);
            d.bf16("norm", "mtp_layers.0.attention_norm.weight".into(), &[dim]);
            d.exl3("mtp", "mtp_linear".into(), 2 * dim, dim);
            for n in ["mtp_norm", "mtp_norm_e", "mtp_norm_h"] {
                d.bf16("norm", format!("{n}.weight"), &[dim]);
            }
        }
        None => d.absent("mtp_".into(), "the pack has no MTP block (`rexl3_truncated` says `mtp: false`)"),
    }
    d.bf16("final_norm", "norm.weight".into(), &[dim]);
    d.bf16("final_norm", "wide_residual_readout.read_logit".into(), &[super::config::STREAMS]);
    d.bf16("embedding", "tok_embeddings.weight".into(), &[VOCAB, dim]);
    d.exl3("head", "output".into(), dim, VOCAB);
    match &cfg.vision {
        Some(_) => {
            for p in VISION_PREFIXES {
                d.0.push(Entry { role: "", rule: Rule::ClaimPrefix { prefix: p.into() } });
            }
        }
        None => {
            for p in VISION_PREFIXES {
                d.absent(p.into(), "the pack has no vision tower (`rexl3_truncated` says `vision: false`)");
            }
        }
    }
    PackLayout { family: "nemochonk", recipe: RECIPE, entries: d.0, stray_exempt: Vec::new(), stray_summary: true }
}

/// The tensors of every `*.safetensors` file in `dir` (headers only).
pub fn read_tensors(dir: &Path) -> Result<Tensors, String> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors") && p.is_file())
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!("{}: no *.safetensors", dir.display()));
    }
    let mut out = Tensors::new();
    for f in files {
        let (_, header) = gb_exl3::checkpoint::read_header(&f).map_err(|e| format!("{}: {e}", f.display()))?;
        for (name, v) in header {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v.get("dtype").and_then(|x| x.as_str()).ok_or_else(|| format!("{}: {name}: no dtype", f.display()))?;
            let shape = v
                .get("shape")
                .and_then(|x| x.as_array())
                .ok_or_else(|| format!("{}: {name}: no shape", f.display()))?
                .iter()
                .map(|x| {
                    x.as_u64().map(|u| u as usize).ok_or_else(|| format!("{}: {name}: a shape entry is not a count", f.display()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            if out.insert(name.clone(), (dtype.to_string(), shape)).is_some() {
                return Err(format!("{name}: in more than one shard"));
            }
        }
    }
    Ok(out)
}

/// Findings a refusal names; the rest are counted (a pack missing a whole part would otherwise list some 60,000 names).
pub const FINDINGS_NAMED: usize = 12;

/// The closed-world check of the pack in `dir` against [`layout`]: every declared tensor present with its kind, dtype and shape,
/// nothing outside the recipe, nothing under an absent prefix. A refusal names the first [`FINDINGS_NAMED`] findings and counts
/// the rest.
pub fn check_dir(dir: &Path, cfg: &NemoChonkConfig) -> Result<(), String> {
    let tensors = read_tensors(dir)?;
    let (errors, _) = layout(cfg).check(&tensors);
    if errors.is_empty() {
        return Ok(());
    }
    let mut named = errors.iter().take(FINDINGS_NAMED).cloned().collect::<Vec<_>>().join("; ");
    if errors.len() > FINDINGS_NAMED {
        named.push_str(&format!("; ... and {} more findings", errors.len() - FINDINGS_NAMED));
    }
    Err(format!("{}: the pack does not match the NemoChonk layout ({} findings): {named}", dir.display(), errors.len()))
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{flash, real};
    use super::super::config::Truncation;
    use super::*;
    use sha2::{Digest, Sha256};

    fn trunc7() -> NemoChonkConfig {
        real().cut(&Truncation { sublayers: 7, mtp: false, vision: false }).unwrap()
    }

    /// `sha256` of the tensor list sorted by name, each entry's keys sorted, compact.
    fn tensors_sha(l: &PackLayout) -> (usize, String) {
        let doc = l.to_json();
        let mut t = doc["tensors"].as_array().unwrap().clone();
        t.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
        (t.len(), format!("{:x}", Sha256::digest(serde_json::to_string(&t).unwrap().as_bytes())))
    }

    #[test]
    fn the_truncated_layout_is_the_pack_writers() {
        // The pack writer's `rexl3.pack-layout.v1` document of the seven-sublayer bring-up pack (its own sha256
        // d60cfd6f...; 1,120 tensors): the tensor list, sorted by name, hashes to this.
        let l = layout(&trunc7());
        assert_eq!(tensors_sha(&l), (1120, "1bd7ccc9f1aa789a70eedb46cff38148565fccafeefbe8b91480e7486732aa22".into()));
        assert_eq!(l.recipe, RECIPE);
    }

    #[test]
    fn the_whole_model_declares_every_quantized_linear() {
        let l = layout(&real());
        let (exl3, _) = l.counts();
        // routed experts 28 x 512 x 2, GDP 32 x 5, attention 8 x 4, dense 4 x 2, shared and latent 28 x 2 each, the head, and
        // the drafter's experts, attention, shared, latent and mtp_linear
        assert_eq!(exl3, 28 * 1024 + 160 + 32 + 8 + 56 + 56 + 1 + (1024 + 4 + 2 + 2 + 1));
        // a pack written at any depth passes the closed-world check; the tower is claimed, not checked
        for bits in [2, 4, 8] {
            let mut t = l.tensors_at(bits);
            t.insert("vision_encoder.ln_pre.weight".into(), ("BF16".into(), vec![2048]));
            assert_eq!(l.check(&t).0, Vec::<String>::new(), "{bits}");
        }
    }

    #[test]
    fn the_tower_is_checked_tensor_by_tensor() {
        use gb_exl3::checkpoint::{Checkpoint, Entry};
        let entry = |shape: Vec<usize>| Entry { file: String::new(), dtype: "BF16".into(), shape, offsets: (0, 0) };
        let good = |dim: usize| {
            let mut ck = Checkpoint::default();
            for (name, shape) in vision_tensors(dim) {
                ck.plain.insert(name, entry(shape));
            }
            ck
        };
        for dim in [3072, 5632] {
            let ck = good(dim);
            assert_eq!(ck.plain.len(), 276);
            check_vision(&ck, dim).unwrap();
        }
        // Nano's adapter in a pack of Flash's width, a missing tensor, another dtype, one tensor too many
        let e = check_vision(&good(3072), 5632).unwrap_err();
        assert!(e.contains("vision_language_adapter.w_in.weight") && e.contains("vision_language_adapter.w_out.weight"), "{e}");
        let mut ck = good(3072);
        ck.plain.remove("vision_encoder.transformer.layers.29.ffn_norm.weight");
        ck.plain.get_mut("patch_merger.merging_layer.weight").unwrap().dtype = "F16".into();
        ck.plain.insert("vision_encoder.ln_post.weight".into(), entry(vec![2048]));
        let e = check_vision(&ck, 3072).unwrap_err();
        for name in
            ["layers.29.ffn_norm.weight is missing", "merging_layer.weight is F16", "ln_post.weight is not a tensor of the tower"]
        {
            assert!(e.contains(name), "{name}: {e}");
        }
    }

    #[test]
    fn a_truncated_pack_refuses_what_it_says_it_left_out() {
        let l = layout(&trunc7());
        let good = l.tensors_at(4);
        assert!(l.check(&good).0.is_empty());
        for (name, why) in [
            ("layers.7.attention.wq.trellis", "past its cut"),
            ("mtp_linear.trellis", "no MTP block"),
            ("mtp_norm.weight", "no MTP block"),
            ("vision_encoder.ln_pre.weight", "no vision tower"),
        ] {
            let mut t = good.clone();
            t.insert(name.into(), ("BF16".into(), vec![3072]));
            let e = l.check(&t).0.join("; ");
            assert!(e.contains(name) && e.contains(why), "{name}: {e}");
        }
        // a missing tensor and a wrong dtype are named
        let mut t = good.clone();
        t.remove("layers.5.router_biases");
        t.insert("layers.5.gate.weight".into(), ("F16".into(), vec![512, 3072]));
        let e = l.check(&t).0.join("; ");
        assert!(e.contains("layers.5.router_biases") && e.contains("layers.5.gate.weight"), "{e}");
    }

    #[test]
    fn flash_s_layouts_are_the_pack_writers() {
        // the pack writer's `rexl3.pack-layout.v1` documents of the checkpoint (39,544 tensors, 274 of them the vision tower's,
        // which this layout claims by prefix) and of its nine-sublayer bring-up cut, hashed as above
        let whole = layout(&flash());
        let mut doc = tensors_sha(&whole);
        assert_eq!(doc, (39268, "f16f4bef28449772cfcc2509fde5b952ef634c1244b3263b8c683538806cc3de".into()));
        doc = tensors_sha(&layout(&flash().cut(&Truncation { sublayers: 9, mtp: false, vision: false }).unwrap()));
        assert_eq!(doc, (2173, "4d9defdc86ea10b43bf061d1c50ff549d0e74f39bb2077da063c8d803ea27ab0".into()));
        // routed experts 36 x 512 x 2, GDP 40 x 5, attention 12 x 4, dense 4 x 2, shared and latent 36 x 2 each, the head, and the
        // drafter's
        assert_eq!(whole.counts().0, 36 * 1024 + 200 + 48 + 8 + 72 + 72 + 1 + (1024 + 4 + 2 + 2 + 1));
        // what only a checkpoint with FP8 linears, or with the drafter's shortcut, has
        let t = whole.tensors_at(2);
        assert!(!t.keys().any(|n| n.ends_with("qscale_weight")));
        assert!(!t.contains_key("mtp_layers.0.shortcut_moe_pre_norm.weight"));
        assert!(t.contains_key("layers.5.shortcut_moe_pre_norm.weight"));
    }

    /// A written pack of any cut, when `NEMOCHONK_PACK` names its directory (headers only).
    #[test]
    fn a_written_pack_passes_when_present() {
        let Some(dir) = std::env::var_os("NEMOCHONK_PACK") else {
            eprintln!("NEMOCHONK_PACK is not set: not run");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        check_dir(&dir, &cfg).unwrap();
        eprintln!("{}: {} sublayers of dim {}", dir.display(), cfg.sublayers(), cfg.geom.dim);
    }

    /// The seven-sublayer bring-up pack the quantizer wrote, when `NEMOCHONK_TRUNC7_PACK` names its directory (headers only).
    #[test]
    fn the_written_bring_up_pack_passes_when_present() {
        let Some(dir) = std::env::var_os("NEMOCHONK_TRUNC7_PACK") else {
            eprintln!("NEMOCHONK_TRUNC7_PACK is not set: not run");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        assert_eq!((cfg.sublayers(), cfg.mtp, cfg.vision), (7, None, None));
        check_dir(&dir, &cfg).unwrap();
    }
}
