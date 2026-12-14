//! Locally validated packs: a pack a user made and validated on their own device is served without `--allow-unvalidated-pack`,
//! and is reported as `local`, never as one this release was qualified on.
//!
//! The validation stage writes a receipt beside the pack, `rexl3-local-validation.json` (schema [`SCHEMA`]). The receipt names
//! the target's fingerprint, the draft's (or none), the family, and the family's capability hash
//! ([`crate::capabilities::Capabilities::sha256`]) at the time of validation, with what was measured. The pack check accepts the pack
//! when every one of those still holds:
//!
//! - the target (and the draft, when one is served) has the fingerprint the receipt names, and a served draft is the receipt's draft;
//! - the family the engine reads from the pack's config is the receipt's;
//! - this engine exports the same capability hash for that family, so what the family accepts and how it runs each role is unchanged
//!   since the validation (an engine update that leaves the family alone keeps the receipt valid);
//! - the receipt records a smoke run that passed.
//!
//! Anything else is refused by name, with every difference, unless the operator passes `--allow-unvalidated-pack`; then the pack is
//! served as unvalidated, as any unlisted pack is. A receipt records a validation; the engine does not re-run it. Release-qualified
//! packs stay on the validated list, and the list is checked first: a listed pack is reported by its name whatever lies beside it.
//!
//! The verdict is the boot fact `pack_validated` = `local (receipt sha256:<hex>)` (the hash of the receipt file's bytes), which
//! `/v1/models` and `/metrics` report; the release qualifiers and the launcher's checks for `final` profiles refuse it.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::Path;

/// The receipt's file name, in the target pack's directory.
pub const RECEIPT_FILE: &str = "rexl3-local-validation.json";
/// The receipt's schema.
pub const SCHEMA: &str = "rexl3.local-validation.v1";
/// How `pack_validated` begins for a locally validated pack.
pub const LOCAL_PREFIX: &str = "local (";

/// A receipt, as read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Receipt {
    pub target_fingerprint: String,
    pub draft_fingerprint: Option<String>,
    pub family: String,
    pub capability_sha256: String,
    pub smoke_passed: bool,
    /// `sha256:<hex>` of the file's bytes.
    pub file_sha256: String,
}

impl Receipt {
    /// Parse a receipt's text; every required field is checked by name.
    pub fn parse(text: &str) -> Result<Receipt, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("{RECEIPT_FILE}: {e}"))?;
        let s = |k: &str| -> Result<String, String> {
            v.get(k)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("{RECEIPT_FILE}: `{k}` is missing or not a string"))
        };
        if s("schema")? != SCHEMA {
            return Err(format!("{RECEIPT_FILE}: schema `{}`, this engine reads `{SCHEMA}`", s("schema")?));
        }
        let draft_fingerprint = match v.get("draft_fingerprint") {
            None | Some(Value::Null) => None,
            Some(Value::String(d)) => Some(d.clone()),
            Some(_) => return Err(format!("{RECEIPT_FILE}: `draft_fingerprint` is not a string or null")),
        };
        let smoke_passed = v
            .get("smoke")
            .and_then(|m| m.get("passed"))
            .and_then(Value::as_bool)
            .ok_or_else(|| format!("{RECEIPT_FILE}: `smoke.passed` is missing or not a boolean"))?;
        Ok(Receipt {
            target_fingerprint: s("target_fingerprint")?,
            draft_fingerprint,
            family: s("family")?,
            capability_sha256: s("capability_sha256")?,
            smoke_passed,
            file_sha256: format!("sha256:{:x}", Sha256::digest(text.as_bytes())),
        })
    }

    /// The receipt's `pack_validated` value.
    pub fn verdict(&self) -> String {
        format!("{LOCAL_PREFIX}receipt {})", self.file_sha256)
    }

    /// Every way this receipt does not cover the pack being served, empty when it covers it. `family` and `capability_sha256` are what
    /// this engine reads from the pack and exports for its family.
    pub fn differences(&self, target: &str, draft: Option<&str>, family: &str, capability_sha256: &str) -> Vec<String> {
        let mut d = Vec::new();
        if self.target_fingerprint != target {
            d.push(format!("the receipt validated target {}, this pack is {target}", self.target_fingerprint));
        }
        if self.draft_fingerprint.as_deref() != draft {
            d.push(format!(
                "the receipt validated draft {}, this boot serves draft {}",
                self.draft_fingerprint.as_deref().unwrap_or("none"),
                draft.unwrap_or("none")
            ));
        }
        if self.family != family {
            d.push(format!("the receipt is for family {}, this pack is family {family}", self.family));
        } else if self.capability_sha256 != capability_sha256 {
            d.push(format!(
                "the receipt was made against capability {} of family {family}, this engine exports {capability_sha256} (what the \
                 family accepts changed since the validation: validate the pack again)",
                self.capability_sha256
            ));
        }
        if !self.smoke_passed {
            d.push("the receipt records a smoke run that did not pass".into());
        }
        d
    }
}

/// The receipt beside a pack: `Ok(None)` when there is none.
pub fn read(dir: &Path) -> Result<Option<Receipt>, String> {
    let path = dir.join(RECEIPT_FILE);
    match std::fs::read_to_string(&path) {
        Ok(text) => Receipt::parse(&text).map(Some).map_err(|e| format!("{}: {e}", dir.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// The local verdict for a pack the validated list does not name: `Ok(None)` without a receipt, `Ok(Some(receipt))` when the receipt
/// covers the pack, `Err` naming every difference (or why the receipt or the family could not be read).
pub fn check(dir: &Path, target: &str, draft: Option<&str>) -> Result<Option<Receipt>, String> {
    let Some(r) = read(dir)? else { return Ok(None) };
    let menu = crate::capabilities::menu_for_pack(dir)?;
    let d = r.differences(target, draft, &menu.family, &menu.sha256());
    if d.is_empty() {
        Ok(Some(r))
    } else {
        Err(format!(
            "the local validation receipt {} does not cover this pack: {}",
            dir.join(RECEIPT_FILE).display(),
            d.join("; ")
        ))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    /// Held by the tests that run a pack check and read the boot facts it records (the facts are one process-wide list).
    pub(crate) static BOOT_FACTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub(crate) fn facts_lock() -> std::sync::MutexGuard<'static, ()> {
        BOOT_FACTS.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn receipt_text(target: &str, draft: Option<&str>, family: &str, cap: &str, smoke: bool) -> String {
        serde_json::to_string_pretty(&json!({
            "schema": SCHEMA,
            "target_fingerprint": target,
            "draft_fingerprint": draft,
            "family": family,
            "capability_sha256": cap,
            "engine": {"version": "0.0.0", "commit": "0000000"},
            "quality": {"kl_vs_reference_top64": {"books": 0.01}},
            "smoke": {"passed": smoke, "requests": 3},
        }))
        .unwrap()
    }

    #[test]
    fn a_receipt_parses_and_names_what_it_is_missing() {
        let r = Receipt::parse(&receipt_text("sha256:t", None, "glm5_next", "sha256:c", true)).unwrap();
        assert_eq!((r.target_fingerprint.as_str(), r.draft_fingerprint.clone(), r.smoke_passed), ("sha256:t", None, true));
        assert!(r.verdict().starts_with(LOCAL_PREFIX) && r.verdict().contains(&r.file_sha256));
        let mut v: Value = serde_json::from_str(&receipt_text("sha256:t", None, "f", "sha256:c", true)).unwrap();
        v.as_object_mut().unwrap().remove("capability_sha256");
        assert!(Receipt::parse(&v.to_string()).unwrap_err().contains("`capability_sha256` is missing"));
        v["capability_sha256"] = json!("sha256:c");
        v["schema"] = json!("other");
        assert!(Receipt::parse(&v.to_string()).unwrap_err().contains("schema `other`"));
        v["schema"] = json!(SCHEMA);
        v["smoke"] = json!({});
        assert!(Receipt::parse(&v.to_string()).unwrap_err().contains("smoke.passed"));
        assert!(Receipt::parse("{").is_err());
    }

    #[test]
    fn every_difference_is_named() {
        let r = Receipt::parse(&receipt_text("sha256:t", Some("sha256:d"), "glm5_next", "sha256:c", true)).unwrap();
        assert!(r.differences("sha256:t", Some("sha256:d"), "glm5_next", "sha256:c").is_empty());
        let d = r.differences("sha256:x", None, "glm5_next", "sha256:y");
        assert_eq!(d.len(), 3, "{d:?}");
        assert!(d[0].contains("validated target sha256:t, this pack is sha256:x"));
        assert!(d[1].contains("validated draft sha256:d, this boot serves draft none"));
        assert!(d[2].contains("this engine exports sha256:y") && d[2].contains("validate the pack again"));
        let d = r.differences("sha256:t", Some("sha256:d"), "qwen3_5", "sha256:c");
        assert_eq!(d, ["the receipt is for family glm5_next, this pack is family qwen3_5"]);
        let failed = Receipt::parse(&receipt_text("sha256:t", None, "f", "sha256:c", false)).unwrap();
        assert_eq!(failed.differences("sha256:t", None, "f", "sha256:c"), ["the receipt records a smoke run that did not pass"]);
    }

    #[test]
    fn no_receipt_is_no_verdict_and_a_broken_one_is_an_error() {
        let dir = std::env::temp_dir().join(format!("rexl3-local-validation-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(check(&dir, "sha256:t", None).unwrap(), None);
        std::fs::write(dir.join(RECEIPT_FILE), "not json").unwrap();
        assert!(check(&dir, "sha256:t", None).unwrap_err().contains(RECEIPT_FILE));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
