//! `--kv-dtype` per model family.
//!
//! The flag names the KV cache's format, and each family implements its own formats: DeepSeek-V4.1 a 4-bit plane (`q4`) or
//! fp16, Nemotron 3.5 fp16 or int8. The other families have one cache format ([`FIXED_FORMATS`]): for them the flag has
//! nothing to select, and the one value that names the format they use is accepted as a statement of it. The rule is the
//! same for every family: a value is accepted exactly when the serving family implements it. The flag is read before the
//! pack is, so its value is kept as written and resolved here once the pack's family is known: a value the family does
//! not implement is refused by name with the values it accepts, instead of being accepted for another family and ignored.

use gb_cuda::dsv4_kvq4::KvFmt;
use gb_cuda::nemotron_attn::KvDtype;

/// The registry id of DeepSeek-V4.1 (`gb_model::families::deepseek_v41`).
pub const DEEPSEEK_V41: &str = "deepseek_v41";
/// The registry id of Nemotron 3.5 (`gb_model::families::nemotron_h_omni`).
pub const NEMOTRON: &str = "nemotron_h_omni";
/// The registry id of Muse-Glimmer-1.5 (`gb_model::families::muse_glimmer`).
pub const MUSE_GLIMMER: &str = "muse_glimmer";

/// The formats each family with a choice accepts, as the usage text and the refusals state them.
pub const DEEPSEEK_V41_FORMATS: &str = "q4 (the default) or fp16";
pub const NEMOTRON_FORMATS: &str = "fp16 (the default) or int8";
pub const MUSE_GLIMMER_FORMATS: &str = "bf16 (the default) or q4";

/// The element type of a family's one KV cache format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fixed {
    Fp16,
    Bf16,
}

impl Fixed {
    /// The flag's spelling.
    pub const fn name(self) -> &'static str {
        match self {
            Fixed::Fp16 => "fp16",
            Fixed::Bf16 => "bf16",
        }
    }

    /// `fp16` (also `f16` and `half`, the spellings the two families with a choice take for it) or `bf16`.
    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "fp16" | "f16" | "half" => Some(Fixed::Fp16),
            "bf16" => Some(Fixed::Bf16),
            _ => None,
        }
    }
}

/// The families with one KV cache format: registry id, the name a refusal uses, and the format, with where the engine
/// fixes it. The K and V (or latent) planes are meant: a family's indexer keys and recurrent states are not what the flag
/// names.
///
/// * `glm5_next`: fp16 latent (`families::glm::model`, `LatentCache::new(.., Dtype::F16)`).
/// * `qwen3_5`, `minicpmv4_7`, `qwen_flash_next`, `qwen4_moe`: bf16 K and V (`gb_cuda::attention::PagedKv`, `csrc/attention.cu`).
/// * `bailing_moe_v3`: bf16 latent and rope key (`families::bailing_moe_v3::model`, `MlaGatedCache::new(.., Dtype::BF16)`).
/// * `inkling2_loop`: bf16 K and V pages (`families::inkling2_loop::engine::kv_mode_from`, `KvMode::Bf16`). Its experimental q4
///   cache is not offered through the flag: only `REXL3_KV_DTYPE=q4` selects it, and the boot line says it is unqualified.
pub const FIXED_FORMATS: [(&str, &str, Fixed); 7] = [
    ("glm5_next", "GLM-5.3", Fixed::Fp16),
    ("qwen3_5", "Qwen3.8", Fixed::Bf16),
    ("qwen_flash_next", "Qwen3.8-Flash-Next", Fixed::Bf16),
    ("qwen4_moe", "Qwen4-MoE", Fixed::Bf16),
    ("minicpmv4_7", "MiniCPM-V 4.7", Fixed::Bf16),
    ("bailing_moe_v3", "Ling-3.1", Fixed::Bf16),
    ("inkling2_loop", "Inkling-2-Mini", Fixed::Bf16),
];

/// The part of the usage text that states the formats per family.
pub const USAGE: &str = "--kv-dtype FORMAT (the KV cache's format; a value is accepted when the pack's model family implements it and refused at start otherwise: DeepSeek-V4.1 q4 (the default and the qualified one; a 4-bit compressed plane and indexer keys) or fp16; Nemotron 3.5 fp16 (the default and the qualified one) or int8 (experimental: not qualified, the 1M NIAH, task-level recall and two-node exactness-at-depth checks are pending); Muse-Glimmer-1.5 bf16 (the default) or q4; one format, which the flag may state and cannot change: GLM-5.3 fp16; Qwen3.8, Qwen3.8-Flash-Next, Qwen4-MoE, MiniCPM-V 4.7, Ling-3.1 and Inkling-2-Mini bf16)";

/// What a resolved flag selects: the family's own setting, which the caller exports before anything is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selected {
    /// DeepSeek-V4.1's cache format (`gb_cuda::dsv4_kvq4::KV_FMT_ENV`).
    DeepseekV41(KvFmt),
    /// Nemotron's KV element type (`gb_cuda::nemotron_attn::KV_DTYPE_ENV`).
    Nemotron(KvDtype),
    /// Muse-Glimmer-1.5's KV element type (`gb_model::families::muse_glimmer::engine::KV_DTYPE_ENV`): `"bf16"` or `"q4"`.
    MuseGlimmer(&'static str),
    /// The one format of a family without a choice: nothing to export, and no fingerprint field.
    Fixed(Fixed),
}

impl Selected {
    /// The variable this selection is written to and the value it takes; `None` for a family with one format.
    pub fn export(self) -> Option<(&'static str, &'static str)> {
        match self {
            Selected::DeepseekV41(f) => Some((gb_cuda::dsv4_kvq4::KV_FMT_ENV, f.name())),
            Selected::Nemotron(d) => Some((gb_cuda::nemotron_attn::KV_DTYPE_ENV, d.name())),
            Selected::MuseGlimmer(name) => Some((gb_model::families::muse_glimmer::engine::KV_DTYPE_ENV, name)),
            Selected::Fixed(_) => None,
        }
    }
}

fn every_family() -> String {
    let fixed: Vec<String> = FIXED_FORMATS.iter().map(|(_, name, f)| format!("{name} takes {}", f.name())).collect();
    format!(
        "DeepSeek-V4.1 takes {DEEPSEEK_V41_FORMATS}, Nemotron 3.5 takes {NEMOTRON_FORMATS}, Muse-Glimmer-1.5 takes {MUSE_GLIMMER_FORMATS}, {}",
        fixed.join(", ")
    )
}

/// The check the argument parser can make before the pack is read: the value is a format of at least one family. `fp8` keeps
/// its own refusal, and anything else is refused with every family's formats.
pub fn check_spelling(value: &str) -> Result<(), String> {
    if Fixed::parse(value).is_some() {
        return Ok(());
    }
    match (KvFmt::parse(value), KvDtype::parse(value)) {
        (Ok(_), _) | (_, Ok(_)) => Ok(()),
        (Err(_), Err(e)) if e == gb_cuda::nemotron_attn::FP8_REJECTED => Err(format!("--kv-dtype: {e}")),
        (Err(_), Err(_)) => Err(format!("--kv-dtype {value}: not a KV cache format ({})", every_family())),
    }
}

/// Resolves `--kv-dtype value` for the family `family_id` (a `ModelFamily::id`) serving the pack.
pub fn resolve(family_id: &str, value: &str) -> Result<Selected, String> {
    match family_id {
        DEEPSEEK_V41 => KvFmt::parse(value).map(Selected::DeepseekV41).map_err(|_| {
            format!("--kv-dtype {value}: DeepSeek-V4.1 does not implement it; this model takes --kv-dtype {DEEPSEEK_V41_FORMATS}")
        }),
        NEMOTRON => KvDtype::parse(value).map(Selected::Nemotron).map_err(|e| {
            if e == gb_cuda::nemotron_attn::FP8_REJECTED {
                format!("--kv-dtype: {e}")
            } else {
                format!("--kv-dtype {value}: Nemotron 3.5 does not implement it; this model takes --kv-dtype {NEMOTRON_FORMATS}")
            }
        }),
        MUSE_GLIMMER => match value.trim().to_ascii_lowercase().as_str() {
            "bf16" => Ok(Selected::MuseGlimmer("bf16")),
            "q4" | "int4" => Ok(Selected::MuseGlimmer("q4")),
            "fp8" | "e4m3" | "fp8_e4m3" | "fp8e4m3" => {
                Err(format!("--kv-dtype {value}: muse_glimmer does not implement fp8 KV cache; choose bf16 (the default) or q4"))
            }
            _ => Err(format!(
                "--kv-dtype {value}: Muse-Glimmer-1.5 does not implement it; this model takes --kv-dtype {MUSE_GLIMMER_FORMATS}"
            )),
        },
        other => match FIXED_FORMATS.iter().find(|(id, _, _)| *id == other) {
            Some(&(_, _, format)) if Fixed::parse(value) == Some(format) => Ok(Selected::Fixed(format)),
            Some(&(_, name, format)) => Err(fixed_refusal(value, name, format)),
            None => Err(format!(
                "--kv-dtype {value}: the model family `{other}` states no KV cache format; remove the flag ({})",
                every_family()
            )),
        },
    }
}

fn fixed_refusal(value: &str, name: &str, format: Fixed) -> String {
    let f = format.name();
    format!("--kv-dtype {value}: {name} does not implement it; this model's KV cache is {f} and it takes --kv-dtype {f} only")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_family_takes_its_own_formats_and_refuses_the_other_familys_by_name() {
        assert_eq!(resolve(DEEPSEEK_V41, "q4"), Ok(Selected::DeepseekV41(KvFmt::Q4)));
        assert_eq!(resolve(DEEPSEEK_V41, "fp16"), Ok(Selected::DeepseekV41(KvFmt::F16)));
        assert_eq!(resolve(NEMOTRON, "fp16"), Ok(Selected::Nemotron(KvDtype::F16)));
        assert_eq!(resolve(NEMOTRON, "int8"), Ok(Selected::Nemotron(KvDtype::Int8)));
        // REXL3/REXL3#111: `int8` on DeepSeek-V4.1 was accepted and served the q4 cache
        let e = resolve(DEEPSEEK_V41, "int8").unwrap_err();
        assert_eq!(
            e,
            "--kv-dtype int8: DeepSeek-V4.1 does not implement it; this model takes --kv-dtype q4 (the default) or fp16"
        );
        // and the mirror image: `q4` on Nemotron was accepted and served the fp16 cache
        let e = resolve(NEMOTRON, "q4").unwrap_err();
        assert_eq!(
            e,
            "--kv-dtype q4: Nemotron 3.5 does not implement it; this model takes --kv-dtype fp16 (the default) or int8"
        );
        // bf16 is a format of neither
        assert!(resolve(DEEPSEEK_V41, "bf16").is_err());
        assert!(resolve(NEMOTRON, "bf16").is_err());
    }

    #[test]
    fn fp8_is_refused_for_every_family() {
        for family in [DEEPSEEK_V41, NEMOTRON, "glm5_next", "qwen3_5"] {
            assert!(resolve(family, "fp8").is_err(), "{family}");
        }
        assert!(resolve(NEMOTRON, "fp8").unwrap_err().contains("evaluated and rejected"));
        assert!(check_spelling("fp8").unwrap_err().contains("evaluated and rejected"));
        assert!(check_spelling("e4m3").unwrap_err().contains("evaluated and rejected"));
    }

    #[test]
    fn muse_glimmer_takes_bf16_or_q4_through_the_flag() {
        assert_eq!(resolve(MUSE_GLIMMER, "bf16"), Ok(Selected::MuseGlimmer("bf16")));
        assert_eq!(
            resolve(MUSE_GLIMMER, "bf16").unwrap().export(),
            Some((gb_model::families::muse_glimmer::engine::KV_DTYPE_ENV, "bf16"))
        );
        for v in ["q4", "int4"] {
            assert_eq!(resolve(MUSE_GLIMMER, v), Ok(Selected::MuseGlimmer("q4")));
            assert_eq!(
                resolve(MUSE_GLIMMER, v).unwrap().export(),
                Some((gb_model::families::muse_glimmer::engine::KV_DTYPE_ENV, "q4"))
            );
        }
        for bad in ["fp16", "int8"] {
            assert_eq!(
                resolve(MUSE_GLIMMER, bad).unwrap_err(),
                format!(
                    "--kv-dtype {bad}: Muse-Glimmer-1.5 does not implement it; this model takes --kv-dtype {MUSE_GLIMMER_FORMATS}"
                )
            );
        }
        let e = resolve(MUSE_GLIMMER, "fp8").unwrap_err();
        assert_eq!(e, "--kv-dtype fp8: muse_glimmer does not implement fp8 KV cache; choose bf16 (the default) or q4");
        assert!(!e.contains("evaluated and rejected"), "{e}");
        for spelling in ["e4m3", "fp8_e4m3", "fp8e4m3"] {
            let e = resolve(MUSE_GLIMMER, spelling).unwrap_err();
            assert!(e.contains("bf16") && e.contains("q4") && !e.contains("evaluated and rejected"), "{e}");
        }
    }

    #[test]
    fn a_family_with_one_cache_format_takes_the_value_that_names_it_and_no_other() {
        let table = [
            ("glm5_next", "GLM-5.3", Fixed::Fp16),
            ("qwen3_5", "Qwen3.8", Fixed::Bf16),
            ("qwen_flash_next", "Qwen3.8-Flash-Next", Fixed::Bf16),
            ("qwen4_moe", "Qwen4-MoE", Fixed::Bf16),
            ("minicpmv4_7", "MiniCPM-V 4.7", Fixed::Bf16),
            ("bailing_moe_v3", "Ling-3.1", Fixed::Bf16),
            ("inkling2_loop", "Inkling-2-Mini", Fixed::Bf16),
        ];
        assert_eq!(FIXED_FORMATS, table);
        for (family, name, format) in table {
            let own = format.name();
            assert_eq!(resolve(family, own), Ok(Selected::Fixed(format)), "{family}");
            for value in ["fp16", "bf16", "q4", "int8"].into_iter().filter(|v| *v != own) {
                let e = resolve(family, value).unwrap_err();
                let want = format!(
                    "--kv-dtype {value}: {name} does not implement it; this model's KV cache is {own} and it takes --kv-dtype {own} only"
                );
                assert_eq!(e, want);
            }
        }
        // the spellings of fp16 that the families with a choice take are taken here too
        assert_eq!(resolve("glm5_next", "f16"), Ok(Selected::Fixed(Fixed::Fp16)));
    }

    #[test]
    fn a_family_that_states_no_format_refuses_the_flag() {
        for value in ["fp16", "bf16", "q4", "int8"] {
            let e = resolve("mimo_v2", value).unwrap_err();
            assert!(e.starts_with(&format!("--kv-dtype {value}: the model family `mimo_v2` states no KV cache format")), "{e}");
            assert!(e.contains("DeepSeek-V4.1 takes q4 (the default) or fp16"), "{e}");
            assert!(e.contains("Nemotron 3.5 takes fp16 (the default) or int8"), "{e}");
            assert!(e.contains("GLM-5.3 takes fp16") && e.contains("Ling-3.1 takes bf16"), "{e}");
        }
    }

    #[test]
    fn the_parser_refuses_a_value_no_family_implements() {
        for ok in ["q4", "fp16", "f16", "int8", "i8", "bf16"] {
            assert_eq!(check_spelling(ok), Ok(()), "{ok}");
        }
        let e = check_spelling("fp32").unwrap_err();
        assert!(e.starts_with("--kv-dtype fp32: not a KV cache format"), "{e}");
        assert!(e.contains("DeepSeek-V4.1 takes q4") && e.contains("Nemotron 3.5 takes fp16"), "{e}");
    }

    #[test]
    fn the_usage_text_states_the_formats_of_each_family() {
        assert!(USAGE.contains("DeepSeek-V4.1 q4") && USAGE.contains("or fp16"));
        assert!(USAGE.contains("Nemotron 3.5 fp16") && USAGE.contains("or int8"));
        for (_, name, _) in FIXED_FORMATS {
            assert!(USAGE.contains(name), "{name}");
        }
        assert!(USAGE.contains("GLM-5.3 fp16") && USAGE.contains("Inkling-2-Mini bf16"));
    }
}
