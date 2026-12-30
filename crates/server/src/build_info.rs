//! What this binary is: version, engine commit, compiler, kernels and the CUDA libraries it runs against. Shown by
//! `--version`, logged at start, exported as `rexl3_build_info` and returned to clients as `system_fingerprint`.

use std::sync::OnceLock;

#[derive(Clone, Debug)]
pub struct BuildInfo {
    pub version: &'static str,
    pub commit: &'static str,
    pub cuda: gb_cuda::rt::Versions,
}

impl BuildInfo {
    pub fn get() -> &'static BuildInfo {
        static B: OnceLock<BuildInfo> = OnceLock::new();
        B.get_or_init(|| BuildInfo {
            version: env!("CARGO_PKG_VERSION"),
            commit: env!("REXL3_COMMIT"),
            cuda: gb_cuda::rt::versions(),
        })
    }

    /// `fp_<commit>_<kernel hash>_cb<cuBLAS>`: changes whenever the code, the kernels or the cuBLAS that computes prefill
    /// does, which are the things that can change output bits. A process whose Nemotron prefill settings are not the defaults
    /// (`REXL3_NEMO_PREFILL_CONTRACT`, the boot's effective prefill rows (`--prefill-chunk` at most the contract's cap; under P1
    /// `REXL3_NEMO_PREFILL_ROWS_MAX`), `REXL3_NEMO_PREFILL_ABSENT_FAST`, `REXL3_NEMO_PREFILL_ROUTER_MMA`) carries them as a last `_pf...`
    /// field (`contract::fingerprint_suffix`: since rc2d the default contract is P2 at 4,096 rows, which adds nothing,
    /// `REXL3_NEMO_PREFILL_CONTRACT=p1` adds `_pfp1r512a1` and `--prefill-chunk 1024` adds `_pfp2r1024a1`); a process whose KV cache is
    /// not fp16 (`--kv-dtype int8`, which changes output bits) carries `_kvi8` after it ([`kv_suffix`]); a default process has neither
    /// field.
    ///
    /// A process whose GLM prefill contract is not the default (`REXL3_GLM_PREFILL_CONTRACT=p1`,
    /// the opt-out; P2 has been the default since the owner's w2 decision on 2026-10-19) carries
    /// `_glmpfp1` last (`families::glm::contract::fingerprint_suffix`); a default P2 process has
    /// no such field.
    ///
    /// A process serving DeepSeek-V4.1 whose cache is the q4 plane (`--kv-dtype q4`, `REXL3_DSV41_KV`)
    /// carries `kvq4`; an f16 DSV4.1 process has no such field. One that reads prompts in FP8 (`REXL3_DSV41_FP8_PREFILL=1`) carries
    /// `dsv41pffp8` last (`families::deepseek_v41::model::fingerprint_suffix`); the default, fp16, adds nothing.
    ///
    /// A process serving Qwen3.8-Flash-Next or Qwen4-35B-A3B carries `kvi8` for the int8 pages or `kvq4` for the q4 ones
    /// (`REXL3_QFN_KV=int8|q4`, the experimental override; `--kv-dtype` takes bf16 only) and nothing for bf16; a process serving
    /// Inkling-2-Mini carries `kvq4` for its
    /// experimental q4 cache (`REXL3_KV_DTYPE=q4`) and nothing for bf16. The default format of every family adds no field, so
    /// the fingerprints the shipped bf16 profiles report do not change.
    ///
    /// The KV field names the format of the family that serves ([`kv_field`]): a serving process never carries another
    /// family's setting. A process that serves no pack (`--version`) reports both settings of its environment, as before.
    pub fn fingerprint(&self) -> String {
        let suffix = kv_field(serving_family(), KvFormats::from_env());
        let mut s = Self::compose(
            self.commit,
            &self.cuda,
            gb_model::families::nemotron_h_omni::contract::fingerprint_suffix(),
            suffix.as_deref(),
        );
        if let Some(g) = gb_model::families::glm::contract::fingerprint_suffix() {
            s.push('_');
            s.push_str(&g);
        }
        if let Some(l) = gb_model::families::bailing_moe_v3::contract::fingerprint_suffix() {
            s.push('_');
            s.push_str(&l);
        }
        if matches!(serving_family(), None | Some(crate::kv_dtype::DEEPSEEK_V41)) {
            if let Some(d) = gb_model::families::deepseek_v41::model::fingerprint_suffix() {
                s.push('_');
                s.push_str(&d);
            }
        }
        s
    }

    fn compose(commit: &str, cuda: &gb_cuda::rt::Versions, prefill: Option<String>, kv: Option<&str>) -> String {
        let commit: String = commit.chars().take(12).collect();
        let kernels: String = cuda.kernel_hash.chars().take(8).collect();
        let cublas = cuda.cublas.as_deref().unwrap_or("none").replace('.', "");
        let mut s = format!("fp_{commit}_{kernels}_cb{cublas}");
        for x in [prefill.as_deref(), kv].into_iter().flatten() {
            s.push('_');
            s.push_str(x);
        }
        s
    }

    /// One `name value` pair per line, for `--version`.
    pub fn lines(&self) -> Vec<(&'static str, String)> {
        let c = &self.cuda;
        let or_none = |v: &Option<String>| v.clone().unwrap_or_else(|| "unavailable".into());
        vec![
            ("version", self.version.to_string()),
            ("commit", self.commit.to_string()),
            ("system_fingerprint", self.fingerprint()),
            ("nvcc", c.nvcc.to_string()),
            ("cuda_arch", c.arch.to_string()),
            ("kernel_hash", c.kernel_hash.to_string()),
            ("cudart", or_none(&c.cudart)),
            ("cuda_driver", or_none(&c.driver)),
            ("cublas", or_none(&c.cublas)),
        ]
    }
}

static SERVING_FAMILY: OnceLock<String> = OnceLock::new();

/// Records the family (`ModelFamily::id`) of the pack this process serves, once, before the start line: from then on
/// [`BuildInfo::fingerprint`] names that family's KV format only.
pub fn set_serving_family(id: &str) {
    let _ = SERVING_FAMILY.set(id.to_string());
}

/// The family recorded by [`set_serving_family`]; `None` in a process that serves no pack (`--version`, the mock backend).
pub fn serving_family() -> Option<&'static str> {
    SERVING_FAMILY.get().map(String::as_str)
}

/// The KV cache formats a process's environment selects, one per family that has a choice. The defaults are the shipped ones
/// (fp16 for Nemotron and DeepSeek-V4.1, bf16 for the Qwen families and Inkling-2-Mini), so a default process carries no KV field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvFormats {
    /// Nemotron 3.5's KV element type (`gb_cuda::nemotron_attn::KV_DTYPE_ENV`).
    pub nemotron: gb_cuda::nemotron_attn::KvDtype,
    /// DeepSeek-V4.1's cache is the q4 plane (`gb_cuda::dsv4_kvq4::KV_FMT_ENV`).
    pub dsv41_q4: bool,
    /// Qwen3.8-Flash-Next's and Qwen4-35B-A3B's cache format (`gb_cuda::qfn_kv::KV_FMT_ENV`).
    pub qwen: gb_cuda::qfn_kv::QfnKvFmt,
    /// Inkling-2-Mini's cache is its experimental q4 one (`families::inkling2_loop::engine::KV_DTYPE_ENV`).
    pub inkling_q4: bool,
}

impl KvFormats {
    /// What this process's environment selects: the variables `--kv-dtype` exports, or the ones a profile sets. An unreadable or
    /// unparsable value is the family's default, as it is for the engine, which refuses it by name before a fingerprint is made.
    pub fn from_env() -> KvFormats {
        KvFormats {
            nemotron: gb_cuda::nemotron_attn::configured_kv_dtype().unwrap_or_default(),
            // DSV4.1's cache is selected separately (`--kv-dtype q4`, `REXL3_DSV41_KV`): a q4 process says so
            dsv41_q4: gb_cuda::dsv4_kvq4::configured_fmt(gb_cuda::dsv4_kvq4::KvFmt::F16) == Ok(gb_cuda::dsv4_kvq4::KvFmt::Q4),
            qwen: gb_cuda::qfn_kv::QfnKvFmt::configured().unwrap_or_default(),
            // Inkling's q4 is `REXL3_KV_DTYPE=q4` and nothing else: the family refuses DeepSeek's `REXL3_DSV41_KV=q4` by name
            inkling_q4: inkling_q4_from(std::env::var(gb_model::families::inkling2_loop::engine::KV_DTYPE_ENV).ok().as_deref()),
        }
    }
}

/// Whether `REXL3_KV_DTYPE` names Inkling-2-Mini's q4 cache; anything else (unset, `bf16`, `fp16`, an unknown value) is not q4, and
/// the family's own reader (`kv_mode_from`) refuses what this does not accept.
fn inkling_q4_from(value: Option<&str>) -> bool {
    matches!(value.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("q4" | "int4"))
}

/// The KV field of the fingerprint: the cache format in use, when it is not the family's default.
///
/// * DeepSeek-V4.1 serving: `kvq4` for the q4 plane, nothing for fp16. Nemotron's setting is not this family's and is left out
///   (it used to be fused in: `--kv-dtype int8` reported `kvi8q4` while the q4 cache served, REXL3/REXL3#111).
/// * Nemotron serving: `kvi8` for int8, nothing for fp16.
/// * Qwen3.8-Flash-Next or Qwen4-35B-A3B serving: `kvi8` for the int8 cache, `kvq4` for the q4 one, nothing for bf16 (the
///   default, and what every shipped Qwen profile runs). A lossy cache changes output bits, so a process that serves one must not
///   report the bf16 identity it was measured under.
/// * Inkling-2-Mini serving: `kvq4` for its experimental q4 cache, nothing for bf16.
/// * Any other family serving: nothing; its one cache format is part of the kernels the fingerprint already names.
/// * No pack (`family` is `None`): the environment's settings, the format `--version` has always printed, so a launcher that reads
///   `--version` under a profile's environment sees what it saw before.
pub fn kv_field(family: Option<&str>, kv: KvFormats) -> Option<String> {
    match family {
        Some(crate::kv_dtype::DEEPSEEK_V41) => kv.dsv41_q4.then(|| "kvq4".to_string()),
        Some(crate::kv_dtype::NEMOTRON) => kv_suffix(kv.nemotron).map(str::to_string),
        Some(crate::kv_dtype::QWEN_FLASH_NEXT | crate::kv_dtype::QWEN4_MOE) => qwen_suffix(kv.qwen).map(str::to_string),
        Some(crate::kv_dtype::INKLING2) => kv.inkling_q4.then(|| "kvq4".to_string()),
        Some(_) => None,
        None => {
            // `--version` prints Nemotron's and DeepSeek-V4.1's settings fused, as it always has (`kvi8`, `kvq4`, `kvi8q4`); a Qwen
            // or Inkling setting shows only when neither is set, in the spelling that family reports while serving
            let mut s = String::new();
            if let Some(n) = kv_suffix(kv.nemotron) {
                s.push_str(n);
            }
            if kv.dsv41_q4 {
                if s.is_empty() {
                    s.push_str("kvq4");
                } else {
                    s.push_str("q4");
                }
            }
            if s.is_empty() {
                if let Some(q) = qwen_suffix(kv.qwen) {
                    s.push_str(q);
                } else if kv.inkling_q4 {
                    s.push_str("kvq4");
                }
            }
            (!s.is_empty()).then_some(s)
        }
    }
}

/// The fingerprint field of a Qwen KV cache format: none for bf16 (the default), `kvi8` for int8 and `kvq4` for q4, the spellings
/// Nemotron and DeepSeek-V4.1 already use for the same caches.
pub fn qwen_suffix(fmt: gb_cuda::qfn_kv::QfnKvFmt) -> Option<&'static str> {
    match fmt {
        gb_cuda::qfn_kv::QfnKvFmt::Bf16 => None,
        gb_cuda::qfn_kv::QfnKvFmt::Int8 => Some("kvi8"),
        gb_cuda::qfn_kv::QfnKvFmt::Q4 => Some("kvq4"),
    }
}

/// The fingerprint field of a KV element type: none for fp16 (the default), `kvi8` for int8.
pub fn kv_suffix(kv: gb_cuda::nemotron_attn::KvDtype) -> Option<&'static str> {
    match kv {
        gb_cuda::nemotron_attn::KvDtype::F16 => None,
        gb_cuda::nemotron_attn::KvDtype::Int8 => Some("kvi8"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_names_commit_kernels_and_cublas() {
        let mut b = BuildInfo::get().clone();
        b.commit = "4180196abcdef0123";
        b.cuda.kernel_hash = "0123456789abcdef";
        b.cuda.cublas = Some("13.1.0".into());
        assert_eq!(BuildInfo::compose(b.commit, &b.cuda, None, None), "fp_4180196abcde_01234567_cb1310");
        b.cuda.cublas = None;
        assert!(BuildInfo::compose(b.commit, &b.cuda, None, None).ends_with("_cbnone"));
        // a non-default prefill setting is the last field; since rc2d the default contract is P2 at the shipped 4,096 prefill rows (no
        // field) and P1 is the opt-in; since v0.1.1 the rows are the boot's effective ones
        use gb_model::families::nemotron_h_omni::contract::{suffix_for, PrefillContract};
        assert_eq!(
            BuildInfo::compose(b.commit, &b.cuda, suffix_for(PrefillContract::P2, 4096, true, false), None),
            "fp_4180196abcde_01234567_cbnone"
        );
        assert_eq!(
            BuildInfo::compose(b.commit, &b.cuda, suffix_for(PrefillContract::P2, 1024, true, false), None),
            "fp_4180196abcde_01234567_cbnone_pfp2r1024a1"
        );
        assert_eq!(
            BuildInfo::compose(b.commit, &b.cuda, suffix_for(PrefillContract::P1, 512, true, false), None),
            "fp_4180196abcde_01234567_cbnone_pfp1r512a1"
        );
        assert_eq!(
            BuildInfo::compose(b.commit, &b.cuda, Some("pfp1r256a1".into()), None),
            "fp_4180196abcde_01234567_cbnone_pfp1r256a1"
        );
    }

    #[test]
    fn the_kv_field_names_the_serving_familys_format_only() {
        use gb_cuda::nemotron_attn::KvDtype::{Int8, F16};
        use gb_cuda::qfn_kv::QfnKvFmt::{Bf16 as Qbf16, Int8 as Qi8, Q4 as Qq4};
        let at = |nemotron, dsv41_q4| KvFormats { nemotron, dsv41_q4, ..KvFormats::default() };
        // DeepSeek-V4.1: the shipped profiles (q4) keep `kvq4` whatever Nemotron's setting says; fp16 adds nothing
        assert_eq!(kv_field(Some("deepseek_v41"), at(F16, true)).as_deref(), Some("kvq4"));
        assert_eq!(kv_field(Some("deepseek_v41"), at(Int8, true)).as_deref(), Some("kvq4"), "was kvi8q4 (REXL3/REXL3#111)");
        assert_eq!(kv_field(Some("deepseek_v41"), at(Int8, false)), None);
        assert_eq!(kv_field(Some("deepseek_v41"), at(F16, false)), None);
        // Nemotron: int8 is `kvi8` whatever DeepSeek-V4.1's setting says; fp16 adds nothing
        assert_eq!(kv_field(Some("nemotron_h_omni"), at(Int8, false)).as_deref(), Some("kvi8"));
        assert_eq!(kv_field(Some("nemotron_h_omni"), at(Int8, true)).as_deref(), Some("kvi8"), "was kvi8q4");
        assert_eq!(kv_field(Some("nemotron_h_omni"), at(F16, true)), None, "was kvq4");
        assert_eq!(kv_field(Some("nemotron_h_omni"), at(F16, false)), None);
        // Qwen3.8-Flash-Next and Qwen4-35B-A3B: bf16 adds nothing (every shipped profile), int8 is `kvi8` and q4 `kvq4`
        for family in ["qwen_flash_next", "qwen4_moe"] {
            for (qwen, want) in [(Qbf16, None), (Qi8, Some("kvi8")), (Qq4, Some("kvq4"))] {
                assert_eq!(
                    kv_field(Some(family), KvFormats { qwen, ..KvFormats::default() }).as_deref(),
                    want,
                    "{family} {qwen:?}"
                );
            }
            // and neither DeepSeek-V4.1's nor Nemotron's setting leaks into it
            let k = KvFormats { nemotron: Int8, dsv41_q4: true, qwen: Qq4, inkling_q4: false };
            assert_eq!(kv_field(Some(family), k).as_deref(), Some("kvq4"), "was kvi8q4 (REXL3/REXL3#111)");
        }
        // Inkling-2-Mini: its experimental q4 cache is `kvq4`, bf16 adds nothing
        assert_eq!(
            kv_field(Some("inkling2_loop"), KvFormats { inkling_q4: true, ..KvFormats::default() }).as_deref(),
            Some("kvq4")
        );
        assert_eq!(kv_field(Some("inkling2_loop"), at(Int8, true)), None, "another family's setting is not this one's");
        // a family with one cache format never carries a KV field
        for family in ["glm5_next", "qwen3_5", "bailing_moe_v3", "minicpmv4_7"] {
            for (kv, q4) in [(F16, false), (F16, true), (Int8, false), (Int8, true)] {
                assert_eq!(kv_field(Some(family), at(kv, q4)), None, "{family}");
            }
        }
        // no pack served (`--version`): the environment's settings, unchanged
        assert_eq!(kv_field(None, at(F16, false)), None);
        assert_eq!(kv_field(None, at(F16, true)).as_deref(), Some("kvq4"));
        assert_eq!(kv_field(None, at(Int8, false)).as_deref(), Some("kvi8"));
        assert_eq!(kv_field(None, at(Int8, true)).as_deref(), Some("kvi8q4"));
        // a Qwen or Inkling setting shows in `--version` only when no Nemotron or DeepSeek-V4.1 one is set
        assert_eq!(kv_field(None, KvFormats { qwen: Qq4, ..KvFormats::default() }).as_deref(), Some("kvq4"));
        assert_eq!(kv_field(None, KvFormats { qwen: Qi8, ..KvFormats::default() }).as_deref(), Some("kvi8"));
        assert_eq!(kv_field(None, KvFormats { inkling_q4: true, ..KvFormats::default() }).as_deref(), Some("kvq4"));
        assert_eq!(kv_field(None, KvFormats { qwen: Qi8, inkling_q4: true, ..KvFormats::default() }).as_deref(), Some("kvi8"));
    }

    #[test]
    fn a_non_default_qwen_or_inkling_cache_changes_the_fingerprint_and_the_default_does_not() {
        let mut b = BuildInfo::get().clone();
        b.commit = "4180196abcdef0123";
        b.cuda.kernel_hash = "0123456789abcdef";
        b.cuda.cublas = Some("13.1.0".into());
        use gb_cuda::qfn_kv::QfnKvFmt;
        // bf16 is the default: no field, so every shipped Qwen profile reports the fingerprint it reported before the flag existed
        assert_eq!(qwen_suffix(QfnKvFmt::Bf16), None);
        assert_eq!(BuildInfo::compose(b.commit, &b.cuda, None, qwen_suffix(QfnKvFmt::Bf16)), "fp_4180196abcde_01234567_cb1310");
        // int8 and q4 name themselves, in the same spelling Nemotron's and DeepSeek-V4.1's caches use
        assert_eq!(
            BuildInfo::compose(b.commit, &b.cuda, None, qwen_suffix(QfnKvFmt::Int8)),
            "fp_4180196abcde_01234567_cb1310_kvi8"
        );
        assert_eq!(
            BuildInfo::compose(b.commit, &b.cuda, None, qwen_suffix(QfnKvFmt::Q4)),
            "fp_4180196abcde_01234567_cb1310_kvq4"
        );
        // the KV field stays last, after a prefill field
        assert_eq!(
            BuildInfo::compose(b.commit, &b.cuda, Some("pfp1r512a1".into()), qwen_suffix(QfnKvFmt::Q4)),
            "fp_4180196abcde_01234567_cb1310_pfp1r512a1_kvq4"
        );
        // and the two Qwen families' fingerprints differ across formats while agreeing within one
        for family in ["qwen_flash_next", "qwen4_moe"] {
            let of = |qwen| kv_field(Some(family), KvFormats { qwen, ..KvFormats::default() });
            assert_ne!(of(QfnKvFmt::Bf16), of(QfnKvFmt::Int8), "{family}");
            assert_ne!(of(QfnKvFmt::Bf16), of(QfnKvFmt::Q4), "{family}");
            assert_ne!(of(QfnKvFmt::Int8), of(QfnKvFmt::Q4), "{family}");
            assert_eq!(of(QfnKvFmt::Q4), Some("kvq4".to_string()), "{family}");
        }
        // Inkling's q4 is a distinct identity from its bf16 one
        assert_ne!(kv_field(Some("inkling2_loop"), KvFormats { inkling_q4: true, ..KvFormats::default() }), None);
        // the variable it reads is the family's own, and only `q4` sets it
        use gb_model::families::inkling2_loop::engine::KV_DTYPE_ENV;
        assert_eq!(KV_DTYPE_ENV, "REXL3_KV_DTYPE");
        for (value, want) in
            [(None, false), (Some("bf16"), false), (Some("fp16"), false), (Some("q4"), true), (Some(" INT4 "), true)]
        {
            assert_eq!(inkling_q4_from(value), want, "{value:?}");
        }
    }

    #[test]
    fn an_int8_kv_cache_is_a_last_field_and_fp16_adds_nothing() {
        use gb_cuda::nemotron_attn::KvDtype;
        let mut b = BuildInfo::get().clone();
        b.commit = "4180196abcdef0123";
        b.cuda.kernel_hash = "0123456789abcdef";
        b.cuda.cublas = Some("13.1.0".into());
        // the default (fp16) fingerprint is byte-identical to the format before the field existed
        assert_eq!(kv_suffix(KvDtype::F16), None);
        assert_eq!(BuildInfo::compose(b.commit, &b.cuda, None, kv_suffix(KvDtype::F16)), "fp_4180196abcde_01234567_cb1310");
        assert_eq!(BuildInfo::compose(b.commit, &b.cuda, None, kv_suffix(KvDtype::Int8)), "fp_4180196abcde_01234567_cb1310_kvi8");
        assert_eq!(
            BuildInfo::compose(b.commit, &b.cuda, Some("pfp1r512a1".into()), kv_suffix(KvDtype::Int8)),
            "fp_4180196abcde_01234567_cb1310_pfp1r512a1_kvi8"
        );
    }
}
