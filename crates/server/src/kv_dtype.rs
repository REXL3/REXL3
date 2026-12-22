//! `--kv-dtype` per model family.
//!
//! The flag names the KV cache's format, and each family implements its own formats: DeepSeek-V4.1 a 4-bit plane (`q4`) or
//! fp16, Nemotron 3.5 fp16 or int8. The other families have one cache format ([`FIXED_FORMATS`]): for them the flag has
//! nothing to select, and the one value that names the format they use is accepted as a statement of it. The rule is the
//! same for every family: a value is accepted exactly when the serving family implements it. The flag is read before the
//! pack is, so its value is kept as written and resolved here once the pack's family is known: a value the family does
//! not implement is refused by name with the values it accepts, instead of being accepted for another family and ignored.
//!
//! The flag's surface is exact: every family that has a choice offers a format whose cache is bit-for-bit the one the
//! release serves, and the experimental lossy caches are reachable only through the family's own environment variable,
//! never through `--kv-dtype` (see [`FIXED_FORMATS`]). That is the owner decision for the Qwen and Inkling lossy caches:
//! the KV cache stays exact for now, bf16 remains the offered format, and a lower-bitrate KV is adopted once proven exact.

use gb_cuda::dsv4_kvq4::KvFmt;
use gb_cuda::nemotron_attn::{KvDtype, FP8_REJECTED};

/// The registry id of DeepSeek-V4.1 (`gb_model::families::deepseek_v41`).
pub const DEEPSEEK_V41: &str = "deepseek_v41";
/// The registry id of Nemotron 3.5 (`gb_model::families::nemotron_h_omni`).
pub const NEMOTRON: &str = "nemotron_h_omni";
/// The registry id of Muse-Glimmer-1.5 (`gb_model::families::muse_glimmer`).
pub const MUSE_GLIMMER: &str = "muse_glimmer";
/// The registry id of Qwen3.8-Flash-Next (`gb_model::families::qwen_flash_next`).
pub const QWEN_FLASH_NEXT: &str = "qwen_flash_next";
/// The registry id of Qwen4-MoE (`gb_model::families::qwen4_moe`, which runs the Flash-Next engine and its KV cache).
pub const QWEN4_MOE: &str = "qwen4_moe";
/// The registry id of Inkling-2-Mini (`gb_model::families::inkling2_loop`).
pub const INKLING2: &str = "inkling2_loop";

/// The formats each family with a choice accepts, as the usage text and the refusals state them.
pub const DEEPSEEK_V41_FORMATS: &str = "q4 (the default) or fp16";
pub const NEMOTRON_FORMATS: &str = "fp16 (the default) or int8";
pub const MUSE_GLIMMER_FORMATS: &str = "bf16 (the default) or q4";

/// The refusal of `fp8` for a family that is not Nemotron 3.5 (whose own wording is
/// [`gb_cuda::nemotron_attn::FP8_REJECTED`] and points at its int8 page). `--kv-dtype` is checked before the pack is
/// read, so the refusal of a format no family serves must not send another family to one family's document.
pub const FP8_REFUSED: &str =
    "fp8 KV was evaluated and rejected; no family in this build serves an fp8 cache (pass the family's own format: fp16 or \
     bf16 where it takes one, int8 where it is offered, q4 only through DeepSeek-V4.1)";

/// Whether `value` asks for fp8 (the four spellings the families refuse).
fn fp8_requested(value: &str) -> bool {
    matches!(value.trim().to_ascii_lowercase().as_str(), "fp8" | "e4m3" | "fp8_e4m3" | "fp8e4m3")
}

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
///
/// `qwen_flash_next` and `qwen4_moe` follow the same rule as `inkling2_loop` (the owner decision on the lossy caches): their
/// release format is bf16 K and V (`gb_cuda::qfn_kv::QfnKvFmt::Bf16`, forwarding to `csrc/attention.cu` unchanged), and the
/// experimental int8 and q4 pages of `gb_cuda::qfn_kv` are not offered through the flag either — only
/// `REXL3_QFN_KV=int8|q4` selects them, for benchmarking and exactness work, and the boot line says they are unqualified.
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
    if fp8_requested(value) {
        return Err(format!("--kv-dtype: {FP8_REFUSED}"));
    }
    match (KvFmt::parse(value), KvDtype::parse(value)) {
        (Ok(_), _) | (_, Ok(_)) => Ok(()),
        (Err(_), Err(e)) if e == FP8_REJECTED => Err(format!("--kv-dtype: {e}")),
        (Err(_), Err(_)) => Err(format!("--kv-dtype {value}: not a KV cache format ({})", every_family())),
    }
}

/// Resolves `--kv-dtype value` for the family `family_id` (a `ModelFamily::id`) serving the pack.
pub fn resolve(family_id: &str, value: &str) -> Result<Selected, String> {
    // `fp8` is refused for every family: Nemotron 3.5 with its own wording (the one its int8 page quotes), every other
    // family with the family-neutral wording, so a non-Nemotron refusal does not point at Nemotron's document
    if fp8_requested(value) {
        return Err(if family_id == NEMOTRON {
            format!("--kv-dtype: {FP8_REJECTED}")
        } else {
            format!("--kv-dtype: {FP8_REFUSED}")
        });
    }
    match family_id {
        DEEPSEEK_V41 => KvFmt::parse(value).map(Selected::DeepseekV41).map_err(|_| {
            format!("--kv-dtype {value}: DeepSeek-V4.1 does not implement it; this model takes --kv-dtype {DEEPSEEK_V41_FORMATS}")
        }),
        NEMOTRON => KvDtype::parse(value).map(Selected::Nemotron).map_err(|e| {
            if e == FP8_REJECTED {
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
        assert_eq!(resolve(DEEPSEEK_V41, "f16"), Ok(Selected::DeepseekV41(KvFmt::F16)));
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
    fn the_qwen_families_take_bf16_through_the_flag_and_keep_int8_and_q4_env_only() {
        // the owner decision: the flag is exact (bf16), and the experimental pages are reachable only from the environment
        for family in [QWEN_FLASH_NEXT, QWEN4_MOE] {
            assert_eq!(resolve(family, "bf16"), Ok(Selected::Fixed(Fixed::Bf16)), "{family}");
            assert_eq!(resolve(family, "bf16").unwrap().export(), None, "{family}");
            for value in ["int8", "q4", "fp16"] {
                let e = resolve(family, value).unwrap_err();
                assert!(e.contains("this model's KV cache is bf16 and it takes --kv-dtype bf16 only"), "{family}/{value}: {e}");
                assert!(!e.contains("Qwen4-35B-A3B"), "the release name is Qwen4-MoE: {e}");
            }
            assert_eq!(
                resolve(family, "int8").unwrap_err(),
                format!(
                    "--kv-dtype int8: {} does not implement it; this model's KV cache is bf16 and it takes --kv-dtype bf16 only",
                    if family == QWEN4_MOE { "Qwen4-MoE" } else { "Qwen3.8-Flash-Next" }
                )
            );
            assert!(resolve(family, "fp8").unwrap_err().contains("evaluated and rejected"), "{family}");
        }
        // the spelling check runs before the pack is read, so it still takes the values some family does implement
        for ok in ["bf16", "fp16", "f16", "half", "int8", "i8", "q4"] {
            assert_eq!(check_spelling(ok), Ok(()), "{ok}");
        }
    }

    #[test]
    fn inkling2_takes_bf16_through_the_flag_and_keeps_q4_env_only() {
        assert_eq!(resolve(INKLING2, "bf16"), Ok(Selected::Fixed(Fixed::Bf16)));
        assert_eq!(resolve(INKLING2, "bf16").unwrap().export(), None);
        for value in ["q4", "int4", "int8", "fp16"] {
            let e = resolve(INKLING2, value).unwrap_err();
            assert_eq!(
                e,
                format!(
                    "--kv-dtype {value}: Inkling-2-Mini does not implement it; this model's KV cache is bf16 and it takes --kv-dtype bf16 only"
                )
            );
        }
        assert!(resolve(INKLING2, "fp8").unwrap_err().contains("evaluated and rejected"));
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
            assert_eq!(resolve(family, own).unwrap().export(), None, "{family}");
            for value in ["fp16", "bf16", "q4", "int8"].into_iter().filter(|v| *v != own) {
                let e = resolve(family, value).unwrap_err();
                let want = format!(
                    "--kv-dtype {value}: {name} does not implement it; this model's KV cache is {own} and it takes --kv-dtype {own} only"
                );
                assert_eq!(e, want);
            }
        }
        // the spelling of fp16 that the families with a choice take is taken here too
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
            assert!(e.contains("Qwen4-MoE takes bf16"), "{e}");
        }
    }

    #[test]
    fn fp8_is_refused_for_every_family() {
        for family in [DEEPSEEK_V41, QWEN_FLASH_NEXT, QWEN4_MOE, INKLING2, "glm5_next", "qwen3_5", "mimo_v2"] {
            let e = resolve(family, "fp8").unwrap_err();
            assert!(e.contains("evaluated and rejected"), "{family}");
            // a non-Nemotron refusal does not point at Nemotron's int8 page
            assert!(!e.contains("NEMOTRON_KV_INT8.md"), "{family}: {e}");
        }
        // Nemotron 3.5 keeps the wording its own page quotes (`REXL3_KV_DTYPE=fp8` is refused with the same words)
        let e = resolve(NEMOTRON, "fp8").unwrap_err();
        assert_eq!(e, format!("--kv-dtype: {FP8_REJECTED}"));
        assert!(e.contains("docs/NEMOTRON_KV_INT8.md"));
        // the pre-pack spelling check is the same for every family, so it names no family's page
        let e = check_spelling("fp8").unwrap_err();
        assert!(e.contains("evaluated and rejected") && !e.contains("NEMOTRON_KV_INT8.md"), "{e}");
        assert_eq!(e, format!("--kv-dtype: {FP8_REFUSED}"));
        assert!(check_spelling("e4m3").unwrap_err().contains("evaluated and rejected"));
    }

    #[test]
    fn the_parser_refuses_a_value_no_family_implements() {
        for ok in ["q4", "fp16", "f16", "half", "int8", "i8", "bf16"] {
            assert_eq!(check_spelling(ok), Ok(()), "{ok}");
        }
        let e = check_spelling("fp32").unwrap_err();
        assert!(e.starts_with("--kv-dtype fp32: not a KV cache format"), "{e}");
        assert!(e.contains("DeepSeek-V4.1 takes q4") && e.contains("Nemotron 3.5 takes fp16"), "{e}");
    }

    #[test]
    fn selections_export_to_their_family_variables() {
        assert_eq!(resolve(DEEPSEEK_V41, "fp16").unwrap().export(), Some((gb_cuda::dsv4_kvq4::KV_FMT_ENV, "f16")));
        assert_eq!(resolve(NEMOTRON, "int8").unwrap().export(), Some((gb_cuda::nemotron_attn::KV_DTYPE_ENV, "int8")));
        for family in [QWEN_FLASH_NEXT, QWEN4_MOE, INKLING2] {
            assert_eq!(resolve(family, "bf16").unwrap().export(), None, "{family}");
        }
    }

    #[test]
    fn the_usage_text_states_the_formats_of_each_family() {
        assert!(USAGE.contains("DeepSeek-V4.1 q4") && USAGE.contains("or fp16"));
        assert!(USAGE.contains("Nemotron 3.5 fp16") && USAGE.contains("or int8"));
        for (_, name, _) in FIXED_FORMATS {
            assert!(USAGE.contains(name), "{name}");
        }
        assert!(USAGE.contains("GLM-5.3 fp16") && USAGE.contains("Inkling-2-Mini bf16"));
        // the flag's surface is exact: no experimental or lossy value is named as a flag choice for the bf16-only families
        assert!(!USAGE.contains("int8 or q4"), "{USAGE}");
        assert!(!USAGE.contains("Qwen4-35B-A3B"), "{USAGE}");
    }
}
