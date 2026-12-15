//! Qwen4-35B-A3B configuration (`Qwen4MoeForConditionalGeneration`, model type `qwen4_moe`): the text section is the
//! Flash-Next recipe and is read by its parser ([`FlashNextConfig`], the same keys); this module adds what that parser does not
//! read (the n-gram table's sizing and the vision tower) and the shape check of this model's geometry.
//!
//! The model, as far as the engine is concerned: 40 decoder layers of gated delta net (30) and grouped-query attention with a QSA
//! indexer (10, every fourth), a 256-expert top-8 MoE with a shared expert on every layer, four low-rank hyper-connection streams
//! of 2,048, a hashed n-gram embedding stage before one layer, one MTP layer and a 27-block vision tower.

use crate::families::qwen_flash_next::config::{FlashNextConfig, Member};
use serde_json::Value;

/// The vision tower's shapes (`vision_config`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionShape {
    pub depth: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    pub merge_size: usize,
    pub position_rows: usize,
    pub out_hidden: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4MoeConfig {
    /// The text model: the keys and their meaning are Flash-Next's.
    pub text: FlashNextConfig,
    /// Rows of every n-gram head are the primes that follow this base.
    pub ngram_vocab_base: usize,
    /// The table's row count is padded up to a multiple of this.
    pub ngram_rows_multiple: usize,
    /// Tensors the table is split into.
    pub ngram_shards: usize,
    /// Rotary pairs of the temporal, height and width sections of an image row's position.
    pub mrope_section: Vec<usize>,
    pub vision: Option<VisionShape>,
    pub image_token_id: Option<u32>,
}

impl Qwen4MoeConfig {
    /// Every shape is read from the config; a missing key is an error naming it.
    pub fn from_json(root: &Value) -> Result<Self, String> {
        // a config read as this family is checked at this family's sizes, whatever its `model_type` says
        let text = FlashNextConfig { member: Member::Qwen4Moe, ..FlashNextConfig::from_json(root)? };
        let t = root.get("text_config").unwrap_or(root);
        let u = |s: &Value, section: &str, k: &str| -> Result<usize, String> {
            s.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: {section}.{k} is missing or not an integer"))
        };
        let mrope_section = t
            .get("rope_parameters")
            .and_then(|r| r.get("mrope_section"))
            .and_then(|v| v.as_array())
            .ok_or("config.json: rope_parameters.mrope_section is missing")?
            .iter()
            .map(|x| x.as_u64().map(|v| v as usize).ok_or_else(|| "config.json: mrope_section holds a non-integer".to_string()))
            .collect::<Result<_, _>>()?;
        let vision = match root.get("vision_config").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => {
                let g = |k: &str| u(v, "vision_config", k);
                Some(VisionShape {
                    depth: g("depth")?,
                    hidden: g("hidden_size")?,
                    heads: g("num_heads")?,
                    intermediate: g("intermediate_size")?,
                    patch_size: g("patch_size")?,
                    temporal_patch_size: g("temporal_patch_size")?,
                    in_channels: g("in_channels")?,
                    merge_size: g("spatial_merge_size")?,
                    position_rows: g("num_position_embeddings")?,
                    out_hidden: g("out_hidden_size")?,
                })
            }
        };
        Ok(Self {
            text,
            ngram_vocab_base: u(t, "text_config", "ngram_vocab_size_base")?,
            ngram_rows_multiple: u(t, "text_config", "make_ngram_vocab_size_divisible_by")?,
            ngram_shards: u(t, "text_config", "split_ngram_parts")?,
            mrope_section,
            vision,
            image_token_id: root.get("image_token_id").and_then(|v| v.as_u64()).map(|v| v as u32),
        })
    }

    /// Hash heads of the n-gram stage (8 for the bigram and 8 for the trigram).
    pub fn ngram_heads(&self) -> usize {
        (self.text.ngram_size - 1) * self.text.heads_per_ngram
    }

    /// Width of one n-gram table row (one head's share of the stage's embedding).
    pub fn ngram_row_dim(&self) -> usize {
        self.text.ple_embed_dim / self.ngram_heads().max(1)
    }

    /// Rows of each hash head: the first `ngram_heads` primes at or above the base, in order (the model's one n-gram stage is
    /// the first, so its heads take the first primes). This is the checkpoint's `ngram_heads_vocab_sizes`.
    pub fn ngram_head_rows(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.ngram_heads());
        let mut p = self.ngram_vocab_base.saturating_sub(1);
        for _ in 0..self.ngram_heads() {
            p += 1;
            while !is_prime(p) {
                p += 1;
            }
            out.push(p);
        }
        out
    }

    /// Rows of the whole table: the heads' rows, padded up to the configured multiple.
    pub fn ngram_rows(&self) -> usize {
        let m = self.ngram_rows_multiple.max(1);
        self.ngram_head_rows().iter().sum::<usize>().div_ceil(m) * m
    }

    /// The geometry the kernels are built or planned for. Anything else is refused by name before a weight is read: a pack with
    /// another shape would load and then compute a different function.
    pub fn check_shapes(&self) -> Result<(), String> {
        let c = &self.text;
        let mut bad = c.shape_problems();
        let mut want = |name: &str, got: usize, exp: usize| {
            if got != exp {
                bad.push(format!("{name} {got} (the kernels implement {exp})"));
            }
        };
        want("mrope_section (pairs)", self.mrope_section.iter().sum(), c.rotary_dim / 2);
        if let Some(v) = &self.vision {
            want("vision depth", v.depth, 27);
            want("vision hidden_size", v.hidden, 1152);
            want("vision num_heads", v.heads, 16);
            want("vision intermediate_size", v.intermediate, 4304);
            want("vision patch_size", v.patch_size, 16);
            want("vision temporal_patch_size", v.temporal_patch_size, 2);
            want("vision in_channels", v.in_channels, 3);
            want("vision spatial_merge_size", v.merge_size, 2);
            want("vision num_position_embeddings", v.position_rows, 2304);
            want("vision out_hidden_size", v.out_hidden, c.hidden);
        }
        if self.ngram_shards == 0 || self.ngram_rows() % self.ngram_shards.max(1) != 0 {
            bad.push(format!("split_ngram_parts {} does not divide the table's {} rows", self.ngram_shards, self.ngram_rows()));
        }
        if bad.is_empty() {
            Ok(())
        } else {
            Err(format!("Qwen4-MoE pack not supported: {}", bad.join("; ")))
        }
    }
}

fn is_prime(v: usize) -> bool {
    if v < 4 {
        return v >= 2;
    }
    if v % 2 == 0 {
        return false;
    }
    let mut d = 3;
    while d * d <= v {
        if v % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::family::{Ffn, Mixer, Residual};

    /// The checkpoint's `config.json` (Qwen/Qwen4-35B-A3B, revision c06f0c19) as a pack carries it: with a `quantization_config`.
    pub const QWEN4_CONFIG: &str = include_str!("../../../../../testdata/qwen4_moe/config.json");

    /// The checkpoint's own config: no `quantization_config`.
    pub fn source_config() -> Value {
        let mut v: Value = serde_json::from_str(QWEN4_CONFIG).unwrap();
        v.as_object_mut().unwrap().remove("quantization_config");
        v
    }

    pub fn real() -> Qwen4MoeConfig {
        Qwen4MoeConfig::from_json(&serde_json::from_str(QWEN4_CONFIG).unwrap()).unwrap()
    }

    #[test]
    fn the_real_config_parses_to_the_shapes_the_kernels_implement() {
        let q = real();
        let c = &q.text;
        assert_eq!((c.hidden, c.layers, c.vocab), (2048, 40, 248_320));
        assert_eq!((c.full_layers(), c.linear_layers()), (10, 30));
        assert_eq!((c.heads, c.kv_heads, c.head_dim, c.rotary_dim), (16, 2, 256, 64));
        assert_eq!((c.rope_theta, c.max_position_embeddings), (1e7, 1_048_576));
        assert_eq!((c.lin_key_heads, c.lin_value_heads, c.conv_channels()), (16, 32, 8192));
        assert_eq!((c.experts, c.experts_per_tok, c.moe_intermediate, c.shared_intermediate), (256, 8, 512, 512));
        assert_eq!((c.hc_streams, c.hc_lowrank), (4, 256));
        assert_eq!((c.indexer_heads, c.indexer_head_dim, c.indexer_budget, c.indexer_compress_ratio), (4, 128, 2048, 4));
        assert_eq!((c.ple_layer_ids.clone(), c.ngram_size, c.heads_per_ngram, c.ple_embed_dim), (vec![2], 3, 8, 2048));
        assert_eq!((c.eos_token_id, c.mtp_layers, c.quant_method.as_str()), (248_044, 1, "exl3"));
        assert_eq!(Qwen4MoeConfig::from_json(&source_config()).unwrap().text.quant_method, "none");
        assert_eq!((q.mrope_section.clone(), q.image_token_id), (vec![11, 11, 10], Some(248_056)));
        let v = q.vision.clone().unwrap();
        assert_eq!((v.depth, v.hidden, v.intermediate, v.out_hidden, v.position_rows), (27, 1152, 4304, 2048, 2304));
        q.check_shapes().unwrap();
        // every fourth layer is full attention
        for (i, s) in c.layer_specs().iter().enumerate() {
            assert_eq!(s.mixer, if i % 4 == 3 { Mixer::Gqa } else { Mixer::Gdn }, "layer {i}");
            assert_eq!((s.ffn, s.residual), (Ffn::Moe, Residual::Mhc { streams: 4 }));
        }
        assert_eq!(c.mtp_specs().len(), 1);
    }

    #[test]
    fn the_ngram_table_is_sized_as_the_checkpoint_ships_it() {
        let q = real();
        assert_eq!((q.ngram_heads(), q.ngram_row_dim(), q.ngram_shards), (16, 128, 128));
        let rows = q.ngram_head_rows();
        // the first primes from 10,000,000 on; the checkpoint's `ngram_heads_vocab_sizes` holds the same sixteen
        assert_eq!((rows[0], rows[1], rows[15]), (10_000_019, 10_000_079, 10_000_339));
        assert!(rows.windows(2).all(|w| w[0] < w[1]));
        // 128 shards of 1,250,028 rows (the published shard shape), 160,003,584 rows in all
        assert_eq!(q.ngram_rows(), 160_003_584);
        assert_eq!(q.ngram_rows() / q.ngram_shards, 1_250_028);
    }

    #[test]
    fn a_shape_the_kernels_do_not_implement_is_refused_by_name() {
        for (section, key, val, word) in [
            ("text_config", "num_key_value_heads", serde_json::json!(4), "num_key_value_heads 4"),
            ("text_config", "hidden_size", serde_json::json!(2560), "hidden_size 2560"),
            ("text_config", "vocab_size", serde_json::json!(248_144), "vocab_size 248144"),
            ("text_config", "hc_lowrank", serde_json::json!(320), "hc_lowrank 320"),
            ("text_config", "indexer_budget", serde_json::json!(4096), "indexer_budget 4096"),
            ("text_config", "split_ngram_parts", serde_json::json!(100), "split_ngram_parts 100"),
            ("vision_config", "out_hidden_size", serde_json::json!(5120), "vision out_hidden_size 5120"),
        ] {
            let mut v: Value = serde_json::from_str(QWEN4_CONFIG).unwrap();
            v[section][key] = val;
            let e = Qwen4MoeConfig::from_json(&v).unwrap().check_shapes().unwrap_err();
            assert!(e.contains(word), "{key}: {e}");
        }
        // the Flash-Next geometry is that family's, not this one's
        let fnx: Value = serde_json::from_str(include_str!("../../../../../testdata/qwen_flash_next/config.json")).unwrap();
        let e = Qwen4MoeConfig::from_json(&fnx).unwrap().check_shapes().unwrap_err();
        assert!(e.contains("hidden_size 2560") && e.contains("num_attention_heads 24") && e.contains("hc_lowrank 320"), "{e}");
    }

    #[test]
    fn a_missing_key_is_an_error_naming_it() {
        for (section, key) in
            [("text_config", "ngram_vocab_size_base"), ("text_config", "hc_lowrank"), ("vision_config", "depth")]
        {
            let mut v: Value = serde_json::from_str(QWEN4_CONFIG).unwrap();
            v[section].as_object_mut().unwrap().remove(key);
            let e = Qwen4MoeConfig::from_json(&v).unwrap_err();
            assert!(e.contains(key), "{key}: {e}");
        }
    }
}
