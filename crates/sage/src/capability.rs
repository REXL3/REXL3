//! What a target engine family can serve: which widths it decodes for each role, whether this build serves the family at
//! all, how its calibration statistics are captured, and the identity of its menu. An allocation only ever chooses from
//! this menu, so a recipe that validates here loads in the engine.
//!
//! The description is the JSON document the engine prints for a family: `rexl3-serve --capabilities [--family ID]`, schema
//! `rexl3.capabilities.v1` (the engine's `docs/CAPABILITIES.md`). A reader takes what it needs and ignores the rest, so a
//! newer engine document still parses. A document that breaks the contract is refused by name: a missing or other schema,
//! a width the format does not store, a tier or capture route without its reason, a family that is not servable without
//! its `not servable yet:` reason, and a `sha256` that does not match the menu it is printed beside.
//!
//! Refusals on use: [`Capabilities::menu`] and [`Capabilities::widths`] offer nothing for a family this build does not
//! serve, or for a role whose tier is `none`; [`Capabilities::calibration`] refuses a family with no capture route.
//! A served role can still have `generic` widths (a slower path): they are offered, and [`Capabilities::is_fast`] says
//! which of them are not.

use gb_exl3::Bits;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// The schema every capability description carries.
pub const SCHEMA: &str = "rexl3.capabilities.v1";

/// The start of the reason of every family or role that is not served (`docs/CAPABILITIES.md`).
pub const NOT_SERVABLE: &str = "not servable yet: ";

/// A width the format stores, from bits per weight.
pub fn width(bpw: f64) -> Option<Bits> {
    let t = bpw * 2.0;
    if t.fract() != 0.0 || !(2.0..=16.0).contains(&t) {
        return None;
    }
    Bits::from_twice(t as u8)
}

/// How well the engine serves one role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// every listed width runs the family's fast kernels
    Fast,
    /// some widths run a slower path; the fast ones are `fast_widths`
    Generic,
    /// this build does not serve the role; its reason says why
    Unserved,
}

impl Tier {
    pub fn name(self) -> &'static str {
        match self {
            Tier::Fast => "fast",
            Tier::Generic => "generic",
            Tier::Unserved => "none",
        }
    }
}

/// How `rexl3-quant` gets the calibration statistics of a family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// a family teacher in Rust
    Rust,
    /// read-only hooks on the model's reference implementation
    Generic,
    /// no capture in this build
    None,
}

impl Route {
    pub fn name(self) -> &'static str {
        match self {
            Route::Rust => "rust",
            Route::Generic => "generic",
            Route::None => "none",
        }
    }
}

/// What one role of a family accepts.
#[derive(Clone, Debug, PartialEq)]
pub struct RoleMenu {
    /// widths in bits per weight this role's kernels decode, ascending
    pub widths: Vec<f64>,
    /// whether a linear of this role may stay in its stored precision
    pub keep_precision: bool,
    /// how well the role is served
    pub tier: Tier,
    /// for `generic`: the widths that run the fast kernels (empty otherwise)
    pub fast_widths: Vec<f64>,
    /// why the tier is not `fast` (`None` for `fast`)
    pub reason: Option<String>,
}

/// How the family is calibrated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capture {
    pub route: Route,
    /// the family teacher's name, when the route has one
    pub teacher: Option<String>,
    /// why the route is what it is (required for `none`)
    pub reason: Option<String>,
}

/// One family's capability description, validated.
#[derive(Clone, Debug, PartialEq)]
pub struct Capabilities {
    pub family: String,
    /// both dimensions of a quantized linear must be multiples of this
    pub block: usize,
    /// whether this build serves the family; `reason` says why not
    pub servable: bool,
    pub reason: Option<String>,
    pub roles: BTreeMap<String, RoleMenu>,
    pub capture: Capture,
    /// the shape conditions the family's kernels need, as the engine prints them
    pub shape_rules: Vec<Value>,
    /// the menu identity the description carries, verified against its menu by [`Capabilities::parse`]; `None` for a
    /// description that is not an engine export (the Hy4 stand-in)
    pub sha256: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum CapabilityError {
    /// the document is not JSON of the expected shape
    Parse(String),
    /// the description breaks the contract
    Invalid(String),
    /// the description is sound, but this build does not serve what was asked for
    Refused(String),
}

impl std::fmt::Display for CapabilityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CapabilityError::Parse(m) | CapabilityError::Invalid(m) | CapabilityError::Refused(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for CapabilityError {}

#[derive(Deserialize)]
struct RawDoc {
    schema: Option<String>,
    family: String,
    block: usize,
    servable: bool,
    reason: Option<String>,
    roles: BTreeMap<String, RawRole>,
    capture: Option<RawCapture>,
    #[serde(default)]
    shape_rules: Vec<Value>,
    sha256: Option<String>,
}

#[derive(Deserialize)]
struct RawRole {
    widths: Vec<f64>,
    #[serde(default)]
    keep_precision: bool,
    tier: Option<String>,
    #[serde(default)]
    fast_widths: Vec<f64>,
    reason: Option<String>,
}

#[derive(Deserialize)]
struct RawCapture {
    route: Option<String>,
    teacher: Option<String>,
    reason: Option<String>,
}

/// A reason as written: trimmed, and absent when empty.
fn reason_of(s: &Option<String>) -> Option<String> {
    s.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)
}

/// A JSON value with every object's keys sorted, as the engine canonicalises a menu before it hashes it.
fn canonical(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let mut out = Map::new();
            for k in keys {
                out.insert(k.clone(), canonical(&m[k]));
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(canonical).collect()),
        v => v.clone(),
    }
}

impl Capabilities {
    /// Parses and validates one family's description. A malformed document is a parse refusal; a wrong schema or any
    /// contract breach is refused by name.
    pub fn parse(text: &str) -> Result<Capabilities, CapabilityError> {
        let raw: RawDoc =
            serde_json::from_str(text).map_err(|e| CapabilityError::Parse(format!("capability description: {e}")))?;
        match raw.schema.as_deref() {
            Some(SCHEMA) => {}
            Some(other) => {
                return Err(CapabilityError::Invalid(format!("capability description: schema `{other}` is not `{SCHEMA}`")))
            }
            None => return Err(CapabilityError::Invalid(format!("capability description: no `schema` (expected `{SCHEMA}`)"))),
        }
        if raw.block == 0 {
            return Err(CapabilityError::Invalid("capability description: `block` is 0".into()));
        }
        let reason = reason_of(&raw.reason);
        if !raw.servable && !reason.as_deref().is_some_and(|r| r.starts_with(NOT_SERVABLE)) {
            return Err(CapabilityError::Invalid(format!(
                "family `{}` is not servable, so its `reason` must begin `{NOT_SERVABLE}`",
                raw.family
            )));
        }
        let mut roles = BTreeMap::new();
        for (role, r) in &raw.roles {
            let menu = role_menu(&raw.family, role, r)?;
            if menu.widths.is_empty() && !menu.keep_precision {
                return Err(CapabilityError::Invalid(format!(
                    "role `{role}`: no width and no kept precision, so nothing could be served"
                )));
            }
            roles.insert(role.clone(), menu);
        }
        let mut out = Capabilities {
            capture: capture_of(&raw.family, raw.capture.as_ref())?,
            family: raw.family,
            block: raw.block,
            servable: raw.servable,
            reason,
            roles,
            shape_rules: raw.shape_rules,
            sha256: None,
        };
        if let Some(claimed) = raw.sha256 {
            let well_formed = claimed
                .strip_prefix("sha256:")
                .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
            if !well_formed {
                return Err(CapabilityError::Invalid(format!(
                    "capability description: `sha256` `{claimed}` is not `sha256:` and 64 lowercase hex digits"
                )));
            }
            let recomputed = out.identity_sha256();
            if recomputed != claimed {
                return Err(CapabilityError::Invalid(format!(
                    "family `{}`: `sha256` {claimed} does not match the menu it is printed beside (recomputed {recomputed})",
                    out.family
                )));
            }
            out.sha256 = Some(claimed);
        }
        Ok(out)
    }

    /// The menu of `role`. Refused by name when the family is not served by this build, or when the role's tier is
    /// `none`; an unknown role is an invalid request.
    pub fn menu(&self, role: &str) -> Result<&RoleMenu, CapabilityError> {
        let menu = self
            .roles
            .get(role)
            .ok_or_else(|| CapabilityError::Invalid(format!("family `{}` has no role `{role}`", self.family)))?;
        if !self.servable {
            return Err(CapabilityError::Refused(format!(
                "family `{}` is not served by this build, so role `{role}` offers no widths: {}",
                self.family,
                self.reason.as_deref().unwrap_or("no reason given")
            )));
        }
        if menu.tier == Tier::Unserved {
            return Err(CapabilityError::Refused(format!(
                "family `{}` role `{role}` is not served (tier none): {}",
                self.family,
                menu.reason.as_deref().unwrap_or("no reason given")
            )));
        }
        Ok(menu)
    }

    /// The widths of `role`, ascending, or a refusal naming why there are none.
    pub fn widths(&self, role: &str) -> Result<Vec<Bits>, CapabilityError> {
        let menu = self.menu(role)?;
        let mut w: Vec<Bits> = menu.widths.iter().filter_map(|w| width(*w)).collect();
        w.sort();
        w.dedup();
        Ok(w)
    }

    /// Whether `bits` runs the fast kernels for `role`: tier `fast` always does, tier `generic` only for its
    /// `fast_widths`. False for a role that is absent or not served.
    pub fn is_fast(&self, role: &str, bits: f64) -> bool {
        let Some(menu) = self.roles.get(role) else { return false };
        match menu.tier {
            Tier::Fast => true,
            Tier::Generic => width(bits).is_some_and(|w| menu.fast_widths.iter().any(|f| width(*f) == Some(w))),
            Tier::Unserved => false,
        }
    }

    /// The calibration route, or a refusal when this build cannot calibrate the family (route `none`).
    pub fn calibration(&self) -> Result<&Capture, CapabilityError> {
        if self.capture.route == Route::None {
            return Err(CapabilityError::Refused(format!(
                "family `{}` has no calibration route in this build, so no calibrated quantization can run: {}",
                self.family,
                self.capture.reason.as_deref().unwrap_or("no reason given")
            )));
        }
        Ok(&self.capture)
    }

    /// The identity of this menu, `sha256:<hex>`, computed as the engine computes it: over the canonical JSON of the
    /// schema, family, servable flag and reason, block, roles (widths, keep precision, tier, and the reason and fast
    /// widths where they apply) and shape rules. The capture route is not part of it, and neither are a model's memory
    /// and schedule.
    pub fn identity_sha256(&self) -> String {
        let mut roles = Map::new();
        for (name, m) in &self.roles {
            let mut r = json!({"widths": m.widths, "keep_precision": m.keep_precision, "tier": m.tier.name()});
            if let Some(why) = &m.reason {
                r["reason"] = json!(why);
            }
            if !m.fast_widths.is_empty() {
                r["fast_widths"] = json!(m.fast_widths);
            }
            roles.insert(name.clone(), r);
        }
        let identity = canonical(&json!({
            "schema": SCHEMA,
            "family": self.family,
            "servable": self.servable,
            "reason": self.reason,
            "block": self.block,
            "roles": Value::Object(roles),
            "shape_rules": self.shape_rules,
        }));
        let text = serde_json::to_string(&identity).expect("a JSON value serializes");
        format!("sha256:{:x}", Sha256::digest(text.as_bytes()))
    }
}

fn role_menu(family: &str, role: &str, r: &RawRole) -> Result<RoleMenu, CapabilityError> {
    if let Some(w) = r.widths.iter().find(|w| width(**w).is_none()) {
        return Err(CapabilityError::Invalid(format!("role `{role}`: {w} is not a width the format stores")));
    }
    let tier = match r.tier.as_deref() {
        None | Some("fast") => Tier::Fast,
        Some("generic") => Tier::Generic,
        Some("none") => Tier::Unserved,
        Some(other) => {
            return Err(CapabilityError::Invalid(format!("role `{role}`: tier `{other}` is not `fast`, `generic` or `none`")))
        }
    };
    let reason = reason_of(&r.reason);
    if tier != Tier::Fast && reason.is_none() {
        return Err(CapabilityError::Invalid(format!("role `{role}`: tier `{}` needs a `reason`", tier.name())));
    }
    if tier == Tier::Unserved && !reason.as_deref().is_some_and(|x| x.starts_with(NOT_SERVABLE)) {
        return Err(CapabilityError::Invalid(format!(
            "family `{family}` role `{role}`: a tier `none` reason must begin `{NOT_SERVABLE}`"
        )));
    }
    let mut fast_widths = Vec::new();
    match tier {
        Tier::Generic => {
            fast_widths = r.fast_widths.clone();
            fast_widths.sort_by(f64::total_cmp);
            fast_widths.dedup();
            let listed = |f: &f64| r.widths.iter().any(|w| width(*w) == width(*f));
            if fast_widths.is_empty() || !fast_widths.iter().all(listed) {
                return Err(CapabilityError::Invalid(format!(
                    "role `{role}`: tier `generic` needs `fast_widths`, a non-empty subset of its widths"
                )));
            }
        }
        _ if !r.fast_widths.is_empty() => {
            return Err(CapabilityError::Invalid(format!("role `{role}`: `fast_widths` only applies to tier `generic`")))
        }
        _ => {}
    }
    let mut widths = r.widths.clone();
    widths.sort_by(f64::total_cmp);
    Ok(RoleMenu {
        widths,
        keep_precision: r.keep_precision,
        tier,
        fast_widths,
        reason: if tier == Tier::Fast { None } else { reason },
    })
}

fn capture_of(family: &str, c: Option<&RawCapture>) -> Result<Capture, CapabilityError> {
    let Some(c) = c else {
        return Ok(Capture {
            route: Route::None,
            teacher: None,
            reason: Some(format!("the description of `{family}` names no capture route")),
        });
    };
    let route = match c.route.as_deref() {
        Some("rust") => Route::Rust,
        Some("generic") => Route::Generic,
        Some("none") | None => Route::None,
        Some(other) => {
            return Err(CapabilityError::Invalid(format!(
                "family `{family}`: capture route `{other}` is not `rust`, `generic` or `none`"
            )))
        }
    };
    let reason = reason_of(&c.reason);
    if route == Route::None && reason.is_none() {
        return Err(CapabilityError::Invalid(format!("family `{family}`: capture route `none` needs a `reason`")));
    }
    Ok(Capture { route, teacher: reason_of(&c.teacher), reason })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::TOY;

    #[test]
    fn a_description_parses_and_lists_widths_ascending() {
        let c = Capabilities::parse(TOY).unwrap();
        let w: Vec<f64> = c.widths("expert").unwrap().iter().map(|b| b.as_f64()).collect();
        assert_eq!(w, [2.5, 3.0, 4.0]);
        assert!(c.widths("norm").unwrap().is_empty());
        assert_eq!(c.widths("router").unwrap_err().to_string(), "family `toy` has no role `router`");
        assert_eq!(c.capture.route, Route::Rust);
    }

    #[test]
    fn descriptions_that_could_not_be_served_are_refused_by_name() {
        let bad_width = TOY.replace("2.5", "2.25");
        assert!(Capabilities::parse(&bad_width).unwrap_err().to_string().contains("2.25 is not a width"));
        let empty = TOY.replace(r#""norm": {"widths": [], "keep_precision": true}"#, r#""norm": {"widths": []}"#);
        assert!(Capabilities::parse(&empty).unwrap_err().to_string().contains("role `norm`"));
        assert!(matches!(Capabilities::parse("{}"), Err(CapabilityError::Parse(_))));
        assert!(Capabilities::parse(&TOY.replace("128", "0")).unwrap_err().to_string().contains("`block` is 0"));
    }

    #[test]
    fn a_family_that_is_not_servable_offers_no_widths() {
        let text = TOY.replace(r#""servable": true"#, r#""servable": false, "reason": "not servable yet: no engine""#);
        let c = Capabilities::parse(&text).unwrap();
        let err = c.widths("expert").unwrap_err();
        assert!(matches!(err, CapabilityError::Refused(_)));
        assert!(err.to_string().contains("`toy`") && err.to_string().contains("not servable yet"), "{err}");
    }
}
