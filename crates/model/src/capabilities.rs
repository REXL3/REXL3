//! What each family can serve, as one JSON document per family: `rexl3-serve --capabilities [--family ID | --model DIR]`.
//!
//! The quantizer's plan and check stages read this document, so a recipe that validates against it loads in this engine. The
//! format is the capability description of the advanced quantization module (`gb-sage`, `capability.rs`): `family`, `block`, and
//! per role the decodable `widths` (bits per weight) and `keep_precision`. Everything else is additive, so a reader of that format
//! parses this document unchanged:
//!
//! - per role, `tier`: `fast` (every listed width runs the family's fast kernels), `generic` (some widths run a slower path; the fast
//!   ones are `fast_widths`) or `none` (this build does not serve the role), with a `reason` whenever it is not `fast`;
//! - `shape_rules`: conditions on a model's shapes that the family's kernels need, whatever the widths;
//! - `servable` and `reason`: whether this build serves the family at all; `false` says "not servable yet" and why (a family
//!   registered without an engine, or a pack whose architecture no family accepts). A pack of such a family can still be built:
//!   it is marked, never blocked, and serves without re-encoding once the engine supports it;
//! - `capture`: how `rexl3-quant` calibrates the family: `route` `rust` (a family teacher in `crates/quant/src/teacher/`),
//!   `generic` (read-only hooks on the model's reference implementation) or `none`, with `reason`; the teacher, the source formats it
//!   reads, and `multi_node`: how a capture splits across nodes and whether this build has the runner for it;
//! - `memory` and `schedule` (with `--model DIR` only, because they depend on the model's config): the planner's inputs at the
//!   serving defaults, and the layer and expert counts that decide the bytes read per decoded token;
//! - `speed`: measured width-time tables per stage shape. Empty in this build: no family has one measured yet.
//! - `sha256`: [`Capabilities::sha256`], the identity a validation receipt binds to.
//!
//! The widths are the predicates the loaders enforce, not a separate list: every loader takes a trellis whose last dimension is
//! `16 x bits` for a whole width of 1 to 8 bits ([`whole_widths`]); `bailing_moe_v3` alone decodes the half widths too
//! ([`all_widths`], its `k2` decode path). K and N are multiples of [`BLOCK`] for every family (`gb_cuda::exl3_linear::Exl3Weights::k2_of`).
//! The test `the_menus_are_the_loaders_predicates` ties each menu to the predicate that is reachable from this crate. Where a family
//! changes what its loader accepts, its menu changes in the same commit.
//!
//! Roles: `attention` (every token-mixer linear: attention, GDN, KDA, Mamba projections), `mlp` (a dense feed-forward block, and
//! Nemotron's latent projections), `expert` (routed experts), `shared_expert`, `router`, `head` (`lm_head`), `embed`, `norm`,
//! `vision` (the tower) and `mtp` (next-token layers inside the target pack).

use crate::family::{FamilyPlan, Ffn, Registry};
use crate::memory::MemoryOptions;
use gb_exl3::Bits;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::path::Path;

/// The schema name of the document.
pub const SCHEMA: &str = "rexl3.capabilities.v1";
/// Both dimensions of a quantized linear are multiples of this, for every family.
pub const BLOCK: usize = 128;

/// Every whole width the format stores: 1 to 8 bits.
pub fn whole_widths() -> Vec<f64> {
    Bits::ALL_TWICE.iter().filter_map(|&t| Bits::from_twice(t)).filter(|b| b.is_integer()).map(|b| b.as_f64()).collect()
}

/// Every width the format stores, the half widths included.
pub fn all_widths() -> Vec<f64> {
    Bits::ALL_TWICE.iter().filter_map(|&t| Bits::from_twice(t)).map(|b| b.as_f64()).collect()
}

/// How well a role is served.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Fast,
    Generic,
    None,
}

impl Tier {
    pub fn name(self) -> &'static str {
        match self {
            Tier::Fast => "fast",
            Tier::Generic => "generic",
            Tier::None => "none",
        }
    }
}

/// One role of a family.
#[derive(Clone, Debug, PartialEq)]
pub struct RoleMenu {
    /// Widths in bits per weight this role decodes, ascending.
    pub widths: Vec<f64>,
    /// Whether a linear of this role may stay in its stored precision.
    pub keep_precision: bool,
    pub tier: Tier,
    /// Why the tier is not `fast`; `None` for `fast`.
    pub reason: Option<String>,
    /// For `generic`: the widths that do run the fast kernels.
    pub fast_widths: Vec<f64>,
}

impl RoleMenu {
    fn quantized(widths: Vec<f64>) -> Self {
        Self { widths, keep_precision: false, tier: Tier::Fast, reason: None, fast_widths: vec![] }
    }
    fn stored() -> Self {
        Self { widths: vec![], keep_precision: true, tier: Tier::Fast, reason: None, fast_widths: vec![] }
    }
    fn or_stored(mut self) -> Self {
        self.keep_precision = true;
        self
    }
    fn generic(mut self, fast: Vec<f64>, reason: &str) -> Self {
        self.tier = Tier::Generic;
        self.fast_widths = fast;
        self.reason = Some(reason.into());
        self
    }
    fn none(mut self, reason: &str) -> Self {
        self.tier = Tier::None;
        self.reason = Some(reason.into());
        self
    }
}

/// How `rexl3-quant` gets the calibration statistics of a family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureRoute {
    /// A family teacher in Rust (`crates/quant/src/teacher/`).
    Rust,
    /// Read-only hooks on the model's reference implementation.
    Generic,
    /// No capture in this build.
    None,
}

impl CaptureRoute {
    pub fn name(self) -> &'static str {
        match self {
            CaptureRoute::Rust => "rust",
            CaptureRoute::Generic => "generic",
            CaptureRoute::None => "none",
        }
    }
}

/// Whether `rexl3-quant` can calibrate a family itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capture {
    pub route: CaptureRoute,
    /// The teacher's name (`crates/quant/src/teacher/`), `None` without one.
    pub teacher: Option<&'static str>,
    /// Source dtypes the quantizer reads (`crates/quant/src/source.rs`).
    pub source_formats: Vec<&'static str>,
    /// How a capture of this route splits across nodes (`rows`: disjoint calibration rows, merged exactly), `None` when it does not.
    pub multi_node_split: Option<&'static str>,
    /// Whether this build has a runner that drives the split over several nodes.
    pub multi_node_runner: bool,
    /// Why the route is what it is, when it is not `rust`.
    pub reason: Option<&'static str>,
}

impl Capture {
    fn json(&self) -> Value {
        json!({
            "route": self.route.name(),
            "teacher": self.teacher,
            "source_formats": self.source_formats,
            "multi_node": {"split": self.multi_node_split, "runner": self.multi_node_runner},
            "reason": self.reason,
        })
    }
}

/// One family's capability description.
#[derive(Clone, Debug, PartialEq)]
pub struct Capabilities {
    pub family: String,
    /// Whether this build serves the family; `reason` says why not.
    pub servable: bool,
    pub reason: Option<String>,
    pub block: usize,
    pub roles: Vec<(&'static str, RoleMenu)>,
    pub shape_rules: Vec<&'static str>,
    pub capture: Capture,
    /// With a model: the planner's inputs at the serving defaults, or why they could not be computed.
    pub memory: Option<Result<Value, String>>,
    /// With a model: layer and expert counts.
    pub schedule: Option<Value>,
}

/// The source formats the quantizer reads.
const SOURCE_FORMATS: [&str; 3] = ["bf16", "f16", "f32"];

fn no_capture() -> Capture {
    Capture {
        route: CaptureRoute::None,
        teacher: None,
        source_formats: vec![],
        multi_node_split: None,
        multi_node_runner: false,
        reason: Some(
            "no calibration teacher for this family in this build; the generic route (reference-implementation hooks) is planned",
        ),
    }
}

/// The Qwen3.5 teacher: row-sharded captures merge to the bits of one capture (`crates/quant/src/capture.rs`); no multi-node runner on
/// this branch.
fn qwen3_5_capture() -> Capture {
    Capture {
        route: CaptureRoute::Rust,
        teacher: Some("qwen3_5"),
        source_formats: SOURCE_FORMATS.to_vec(),
        multi_node_split: Some("rows"),
        multi_node_runner: false,
        reason: None,
    }
}

/// What a tier `none` reason starts with.
pub const NOT_SERVABLE: &str = "not servable yet: ";

/// The roles of the MiniCPM-V-4.7 loader (which also serves Qwen3.5-MoE packs): whole widths with the `mul1` codebook
/// (`families::minicpmv4_7::weights`, `inventory`), the router, gates, embedding, norms and the tower stored as they are.
fn minicpm_roles(vision: RoleMenu) -> Vec<(&'static str, RoleMenu)> {
    let w = whole_widths;
    vec![
        ("attention", RoleMenu::quantized(w())),
        ("expert", RoleMenu::quantized(w())),
        ("shared_expert", RoleMenu::quantized(w())),
        ("head", RoleMenu::quantized(w())),
        ("router", RoleMenu::stored()),
        ("embed", RoleMenu::stored()),
        ("norm", RoleMenu::stored()),
        ("vision", vision),
    ]
}

const MINICPM_SHAPES: &str =
    "(hidden, moe_intermediate) is one the MoE kernels are built for ((2560, 640), (2048, 512) or (3072, 1024)), \
     and every (K, N) has a decode plan and a pinned prefill GEMM; a boot refuses any other shape by name";

const NEMOCHONK_SHAPES: &str =
    "the published NemoChonk-Nano geometry (hidden 3072, 3 residual streams, 72 sublayers in 40 blocks, a 262,144-token \
     vocabulary, 512 routed experts of one width and codebook per projection); the kernels carry it as constants and \
     params.json is refused by field for any other value";

/// A family's description without a model, by its registry id. `None` for an id no family has.
pub fn family(id: &str) -> Option<Capabilities> {
    let w = whole_widths;
    let base = |family: &'static str, roles: Vec<(&'static str, RoleMenu)>, capture: Capture| Capabilities {
        family: family.to_string(),
        servable: true,
        reason: None,
        block: BLOCK,
        roles,
        shape_rules: vec![],
        capture,
        memory: None,
        schedule: None,
    };
    let c = match id {
        // whole widths only (`weights::refuse_half_width`: the decode window, the GEMV prefill and the pinned prefill run whole widths);
        // the tower is an EXL3 pack of its own, whole widths (`vision.rs`, whole-width prefill path only)
        "qwen3_5" => base(
            "qwen3_5",
            vec![
                ("attention", RoleMenu::quantized(w())),
                ("mlp", RoleMenu::quantized(w())),
                ("head", RoleMenu::quantized(w())),
                ("embed", RoleMenu::stored()),
                ("norm", RoleMenu::stored()),
                ("vision", RoleMenu::quantized(w())),
            ],
            qwen3_5_capture(),
        ),
        "minicpmv4_7" => Capabilities {
            shape_rules: vec![MINICPM_SHAPES],
            ..base("minicpmv4_7", minicpm_roles(RoleMenu::stored()), qwen3_5_capture())
        },
        // whole widths with `mul1` (`qwen_flash_next::inventory`, checked before the bind); the vision tower is built
        // (`vision_flash_next`, the Qwen3.8 encoder of `vision.rs` at the 2560-wide rows): an EXL3 pack of its own at whole
        // widths, as the Qwen3.8 tower is. The role is accurate to this build: the component is in `BUILT_COMPONENTS` and the probe
        // names no unbuilt vision, and a pack that carries no tower still boots and serves text (a request with an image is refused
        // by naming the missing tower), so declaring the role never promises something a boot cannot do.
        "qwen_flash_next" => base(
            "qwen_flash_next",
            vec![
                ("attention", RoleMenu::quantized(w())),
                ("expert", RoleMenu::quantized(w())),
                ("shared_expert", RoleMenu::quantized(w())),
                ("head", RoleMenu::quantized(w())),
                ("mtp", RoleMenu::quantized(w())),
                ("router", RoleMenu::stored()),
                ("embed", RoleMenu::stored()),
                ("norm", RoleMenu::stored()),
                ("vision", RoleMenu::quantized(w())),
            ],
            no_capture(),
        ),
        // whole widths with `mul1`, the n-gram table as packed rows of a whole width or as stored rows (`qwen4_moe::inventory`,
        // checked before the bind); served by the Flash-Next engine at this member's widths; the tower is not built
        "qwen4_moe" => base(
            "qwen4_moe",
            vec![
                ("attention", RoleMenu::quantized(w())),
                ("expert", RoleMenu::quantized(w())),
                ("shared_expert", RoleMenu::quantized(w())),
                ("head", RoleMenu::quantized(w())),
                ("mtp", RoleMenu::quantized(w())),
                ("ngram", RoleMenu::quantized(w())),
                ("router", RoleMenu::stored()),
                ("residual", RoleMenu::stored()),
                ("embed", RoleMenu::stored()),
                ("norm", RoleMenu::stored()),
                ("vision", RoleMenu::quantized(w())),
            ],
            no_capture(),
        ),
        // the inventory check exists (whole widths, per-expert depths may differ); the engine does not
        "mimo_v2" => {
            let none = "not servable yet: this build has no engine for the family (its probe reports the components it needs)";
            Capabilities {
                servable: false,
                reason: Some(none.into()),
                ..base(
                    "mimo_v2",
                    vec![
                        ("attention", RoleMenu::quantized(w()).none(none)),
                        ("mlp", RoleMenu::quantized(w()).none(none)),
                        ("expert", RoleMenu::quantized(w()).none(none)),
                        ("head", RoleMenu::quantized(w()).none(none)),
                        ("router", RoleMenu::stored().none(none)),
                        ("embed", RoleMenu::stored().none(none)),
                        ("norm", RoleMenu::stored().none(none)),
                    ],
                    no_capture(),
                )
            }
        }
        // Nemotron 3.5 Decision 8B loads the published ModelOpt FP8 / NVFP4 (or BF16) checkpoint, and an EXL3 pack of
        // the same family takes a whole width on attention, mlp and head. The family is experimental: its five
        // `REQUIRED` names stay out of `BUILT_COMPONENTS` until a maintainer GB10 gate, so this build reports it
        // unservable and a bring-up boot needs `REXL3_ALLOW_UNGATED_COMPONENTS=1`.
        "nemotron_decision" => {
            let w = whole_widths;
            let roles = vec![
                ("attention", RoleMenu::quantized(w()).or_stored()),
                ("mlp", RoleMenu::quantized(w()).or_stored()),
                ("head", RoleMenu::quantized(w()).or_stored()),
                ("embed", RoleMenu::stored()),
                ("norm", RoleMenu::stored()),
            ];
            let gated = crate::family::missing_components(crate::families::nemotron_decision::REQUIRED);
            let none = format!(
                "{NOT_SERVABLE}{} are written and have not passed a maintainer GB10 gate (REXL3_ALLOW_UNGATED_COMPONENTS=1 runs them for bring-up)",
                gated.join(", ")
            );
            Capabilities {
                servable: false,
                reason: Some(none.clone()),
                ..base(
                    "nemotron_decision",
                    roles.into_iter().map(|(role, menu)| (role, menu.none(&none))).collect(),
                    no_capture(),
                )
            }
        }
        // every group whole widths (`glm::bind` `unsupported`); a tower is BF16 or EXL3 at one whole width (`vision_bits`)
        "glm5_next" => base(
            "glm5_next",
            vec![
                ("attention", RoleMenu::quantized(w())),
                ("mlp", RoleMenu::quantized(w())),
                ("expert", RoleMenu::quantized(w())),
                ("shared_expert", RoleMenu::quantized(w())),
                ("head", RoleMenu::quantized(w())),
                ("mtp", RoleMenu::quantized(w())),
                ("router", RoleMenu::stored()),
                ("embed", RoleMenu::stored()),
                ("norm", RoleMenu::stored()),
                ("vision", RoleMenu::quantized(w()).or_stored()),
            ],
            no_capture(),
        ),
        // whole widths per projection (`nemotron_h_omni::weights::EXL3_WIDTHS`); experts and the shared expert may stay BF16, the latent
        // projections F16, the head BF16; the MoE block's fast kernels take 2 to 8 bits with `mul1` (`gb_cuda::nemotron_moe`), 1 bit runs
        // the generic path
        "nemotron_h_omni" => {
            let fast: Vec<f64> = w().into_iter().filter(|&b| b >= 2.0).collect();
            let moe = "1-bit experts run the generic MoE path; 2 to 8 bits run the fast path";
            base(
                "nemotron_h_omni",
                vec![
                    ("attention", RoleMenu::quantized(w())),
                    ("mlp", RoleMenu::quantized(w()).or_stored()),
                    ("expert", RoleMenu::quantized(w()).or_stored().generic(fast.clone(), moe)),
                    ("shared_expert", RoleMenu::quantized(w()).or_stored().generic(fast, moe)),
                    ("head", RoleMenu::quantized(w()).or_stored()),
                    ("mtp", RoleMenu::quantized(w()).or_stored()),
                    ("router", RoleMenu::stored()),
                    ("embed", RoleMenu::stored()),
                    ("norm", RoleMenu::stored()),
                    ("vision", RoleMenu::stored()),
                ],
                no_capture(),
            )
        }
        // experts whole widths 1 to 8 (`deepseek_v41::bind` `MAX_BITS`); attention, the shared expert and the head EXL3 at a whole width
        // where the pack quantized them, else stored (FP8 with its scales, BF16)
        "deepseek_v41" => base(
            "deepseek_v41",
            vec![
                ("attention", RoleMenu::quantized(w()).or_stored()),
                ("expert", RoleMenu::quantized(w())),
                ("shared_expert", RoleMenu::quantized(w()).or_stored()),
                ("head", RoleMenu::quantized(w()).or_stored()),
                ("mtp", RoleMenu::quantized(w()).or_stored()),
                ("router", RoleMenu::stored()),
                ("embed", RoleMenu::stored()),
                ("norm", RoleMenu::stored()),
                ("vision", RoleMenu::stored()),
            ],
            no_capture(),
        ),
        // any stored width, the half widths included (`bailing_moe_v3::bind` `unsupported` checks scales and bias only; the `k2` decode
        // path); the head whole widths, because the drafter's head is assembled at whole bits (`model.rs`, `from_dims`)
        "bailing_moe_v3" => {
            let a = all_widths;
            base(
                "bailing_moe_v3",
                vec![
                    ("attention", RoleMenu::quantized(a())),
                    ("mlp", RoleMenu::quantized(a())),
                    ("expert", RoleMenu::quantized(a())),
                    ("shared_expert", RoleMenu::quantized(a())),
                    ("head", RoleMenu::quantized(w())),
                    ("mtp", RoleMenu::quantized(a())),
                    ("router", RoleMenu::stored()),
                    ("embed", RoleMenu::stored()),
                    ("norm", RoleMenu::stored()),
                ],
                no_capture(),
            )
        }
        // whole widths. The loader parses a trellis of any `Bits` width (`inkling2_loop::weights`) and the routed experts' kernels
        // dispatch every K2 (`csrc/inkling2_moe.cu`, `IK_K2_CASES`), but the family's batched attention and head passes are proven
        // on whole widths only (the published pack: attention 6 bits, experts 4 and 5, the DSpark sidecar 4), so the menu claims
        // those until a half-width test runs on a device. The tower is BF16 or EXL3 at one whole width (`config.rs`, `vision_bits`);
        // the DSpark sidecar (`mtp.safetensors`) is BF16 or EXL3
        "inkling2_loop" => base(
            "inkling2_loop",
            vec![
                ("attention", RoleMenu::quantized(w())),
                ("expert", RoleMenu::quantized(w())),
                ("head", RoleMenu::quantized(w())),
                ("mtp", RoleMenu::quantized(w()).or_stored()),
                ("router", RoleMenu::stored()),
                ("embed", RoleMenu::stored()),
                ("norm", RoleMenu::stored()),
                ("vision", RoleMenu::quantized(w()).or_stored()),
            ],
            no_capture(),
        ),
        // any stored width, the half widths included: the loader parses a trellis of any `Bits` width
        // (`lfm3::weights::group_in` -> `Bits::from_trellis_last`), and the family's decode/verify kernels dispatch every width;
        // the `attention` role also carries the plain BF16 attention output gate (`self_attn.gate_proj`) and the plain BF16
        // depthwise short-conv taps (`conv.conv`), which `pack_layout` assigns to it: the role is quantized or stored;
        // the vision tower and projector are plain BF16 passthrough (`lfm3::inventory`, `vision.rs`)
        "lfm3" => {
            let a = all_widths;
            base(
                "lfm3",
                vec![
                    ("attention", RoleMenu::quantized(a()).or_stored()),
                    ("mlp", RoleMenu::quantized(a())),
                    ("head", RoleMenu::quantized(a())),
                    ("embed", RoleMenu::stored()),
                    ("norm", RoleMenu::stored()),
                    ("vision", RoleMenu::stored()),
                ],
                no_capture(),
            )
        }
        // whole widths: the routed experts' grouped kernels take integer widths 1 to 8 with one width and codebook per projection
        // (`gb_cuda::nmc_moe`, `nemochonk::weights`), and the other linears are proven on whole widths (the published pack: 5, 6 and
        // 8 bits). Attention covers the Gated DeltaProduct and sparse-attention projections; mlp the dense feed-forwards and the latent
        // projections; residual the stored connection scalars. The kernels carry the one published geometry as constants
        // (`nemochonk::config` refuses any other by field). The tower is stored as it is published.
        // The boot also refuses the family until its components are on `BUILT_COMPONENTS`
        // (`family.rs`), a gate of its own that this description does not restate.
        "nemochonk" => Capabilities {
            shape_rules: vec![NEMOCHONK_SHAPES],
            ..base(
                "nemochonk",
                vec![
                    ("attention", RoleMenu::quantized(w())),
                    ("mlp", RoleMenu::quantized(w())),
                    ("expert", RoleMenu::quantized(w())),
                    ("shared_expert", RoleMenu::quantized(w())),
                    ("head", RoleMenu::quantized(w())),
                    ("mtp", RoleMenu::quantized(w())),
                    ("router", RoleMenu::stored()),
                    ("residual", RoleMenu::stored()),
                    ("embed", RoleMenu::stored()),
                    ("norm", RoleMenu::stored()),
                    ("vision", RoleMenu::stored()),
                ],
                no_capture(),
            )
        },
        _ => return None,
    };
    Some(c)
}

/// Every registered family's description, in registry order.
pub fn all() -> Vec<Capabilities> {
    Registry::global().families().iter().filter_map(|f| family(f.id())).collect()
}

/// The description for a pack: its family's, with the planner inputs and the schedule its config gives. A Qwen3.5-MoE pack
/// (family `qwen3_5`) is served by the MiniCPM-V-4.7 loader, so it gets that loader's roles.
pub fn for_pack(dir: &Path) -> Result<Capabilities, String> {
    let (mut c, plan) = match menu_and_plan(dir)? {
        Some(found) => found,
        None => return menu_for_pack(dir),
    };
    let config: Value = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .ok_or_else(|| format!("{}: config.json is unreadable", dir.display()))?;
    c.schedule = Some(schedule(&plan, &config));
    c.memory = Some(memory(&plan));
    Ok(c)
}

/// The menu that serves a pack, without its memory and schedule: what a validation receipt's capability hash is checked against. A
/// pack whose architecture no family accepts gets [`unservable`].
pub fn menu_for_pack(dir: &Path) -> Result<Capabilities, String> {
    match Registry::global().probe(dir) {
        Err(crate::family::FamilyError::Unsupported(report)) => Ok(unservable(&report)),
        _ => menu_and_plan(dir)?.map(|(c, _)| c).ok_or_else(|| format!("{}: no family", dir.display())),
    }
}

/// The family's menu and its probe; `None` for an architecture no family accepts.
fn menu_and_plan(dir: &Path) -> Result<Option<(Capabilities, FamilyPlan)>, String> {
    let (_, plan) = match Registry::global().probe(dir) {
        Ok(p) => p,
        Err(crate::family::FamilyError::Unsupported(_)) => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", dir.display())),
    };
    let moe = plan.layers.iter().any(|l| matches!(l.ffn, Ffn::Moe | Ffn::LatentMoeRelu2));
    let mut c = family(plan.family).ok_or_else(|| format!("family `{}` has no capability description", plan.family))?;
    if plan.family == "qwen3_5" && moe {
        c.roles = minicpm_roles(RoleMenu::quantized(whole_widths()));
        c.shape_rules = vec![MINICPM_SHAPES];
    }
    Ok(Some((c, plan)))
}

/// A pack whose architecture no family accepts: no roles, no capture in this build, `servable` false with the registry's report (the
/// closest family and the components the config calls for). The family is named by the architecture.
pub fn unservable(report: &crate::family::CapabilityReport) -> Capabilities {
    let name = report.architecture.clone().or_else(|| report.model_type.clone()).unwrap_or_else(|| "unknown".into());
    Capabilities {
        family: name,
        servable: false,
        reason: Some(format!("{NOT_SERVABLE}{report}")),
        block: BLOCK,
        roles: vec![],
        shape_rules: vec![],
        capture: no_capture(),
        memory: None,
        schedule: None,
    }
}

/// The planner's inputs at the serving defaults (`MemoryOptions::serving_defaults`).
fn memory(plan: &FamilyPlan) -> Result<Value, String> {
    let o = MemoryOptions::serving_defaults();
    let p = plan.memory_profile(&o).map_err(|e| e.to_string())?;
    Ok(json!({
        "at": {"window_rows": o.window_rows, "prefill_rows": o.prefill_rows, "max_context": o.max_context},
        "page_tokens": p.shape().page_tokens,
        "kv_page_bytes": p.kv_page_bytes(),
        "kv_bytes_per_token": p.kv_bytes_per_token(),
        "state_bytes_per_slot": p.state_bytes_per_slot(),
        "drafter_state_bytes_per_slot": p.drafter_state_bytes_per_slot(),
        "engine_reserve_bytes": p.engine_reserve_bytes(),
        "vision": p.vision().is_some(),
    }))
}

/// The first of `keys` that a config section holds as a number (the top level, then `text_config`, then `llm_config`).
fn config_count(config: &Value, keys: &[&str]) -> Option<u64> {
    let sections = [Some(config), config.get("text_config"), config.get("llm_config")];
    keys.iter().find_map(|k| sections.iter().flatten().find_map(|s| s.get(*k).and_then(Value::as_u64)))
}

/// What decides the bytes read per decoded token: the layers, those with routed experts, the next-token layers, and the expert counts.
/// Every layer is read once per token in the families this build serves.
fn schedule(plan: &FamilyPlan, config: &Value) -> Value {
    let moe_layers = plan.layers.iter().filter(|l| matches!(l.ffn, Ffn::Moe | Ffn::LatentMoeRelu2)).count();
    let experts = config_count(config, &["num_experts", "n_routed_experts"]);
    let per_token = config_count(config, &["num_experts_per_tok"]);
    let shared = config_count(config, &["n_shared_experts", "num_shared_experts"])
        .or_else(|| config_count(config, &["shared_expert_intermediate_size"]).map(|n| u64::from(n > 0)));
    let routed_fraction = match (experts, per_token) {
        (Some(e), Some(k)) if e > 0 => json!(k as f64 / e as f64),
        _ => Value::Null,
    };
    json!({
        "layers": plan.layers.len(),
        "moe_layers": moe_layers,
        "mtp_layers": plan.mtp_layers.len(),
        "applications_per_layer": 1,
        "routed_experts": experts,
        "experts_per_token": per_token,
        "shared_experts": shared,
        "routed_fraction": routed_fraction,
    })
}

/// A JSON value with every object's keys sorted, so equal descriptions print and hash equally.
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
    fn roles_json(&self) -> Value {
        let mut roles = Map::new();
        for (name, m) in &self.roles {
            let mut r = json!({"widths": m.widths, "keep_precision": m.keep_precision, "tier": m.tier.name()});
            if let Some(why) = &m.reason {
                r["reason"] = json!(why);
            }
            if !m.fast_widths.is_empty() {
                r["fast_widths"] = json!(m.fast_widths);
            }
            roles.insert(name.to_string(), r);
        }
        Value::Object(roles)
    }

    /// The part of the description that decides whether a pack loads and how fast its roles run: schema, family, whether it is
    /// served, block, roles and shape rules. A model's memory and schedule are not in it (they are the model's, not the engine's), and
    /// neither is the capture (how a pack is made does not change how it serves).
    fn identity_json(&self) -> Value {
        canonical(&json!({
            "schema": SCHEMA,
            "family": self.family,
            "servable": self.servable,
            "reason": self.reason,
            "block": self.block,
            "roles": self.roles_json(),
            "shape_rules": self.shape_rules,
        }))
    }

    /// `sha256:<hex>` over the canonical JSON of [`Self::identity_json`]: it changes only when what this engine accepts or how it runs a
    /// role changes, so a validation receipt bound to it survives engine updates that leave the family alone.
    pub fn sha256(&self) -> String {
        let text = serde_json::to_string(&self.identity_json()).expect("a JSON value serializes");
        format!("sha256:{:x}", Sha256::digest(text.as_bytes()))
    }

    /// The whole document.
    pub fn to_json(&self) -> Value {
        let mut v = self.identity_json();
        v["capture"] = self.capture.json();
        v["speed"] = json!([]);
        if let Some(m) = &self.memory {
            v["memory"] = match m {
                Ok(m) => m.clone(),
                Err(e) => json!({"error": e}),
            };
        }
        if let Some(s) = &self.schedule {
            v["schedule"] = s.clone();
        }
        v["sha256"] = json!(self.sha256());
        canonical(&v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rules the advanced module's `Capabilities::parse` applies (`block` non-zero; every role has a width or keeps its precision;
    /// every width is one the format stores), checked on the printed document.
    fn parses_as_the_shared_format(v: &Value) -> Result<(), String> {
        let family = v["family"].as_str().ok_or("no family")?;
        if v["block"].as_u64().unwrap_or(0) == 0 {
            return Err(format!("{family}: `block` is 0"));
        }
        for (role, menu) in v["roles"].as_object().ok_or("no roles")? {
            let widths = menu["widths"].as_array().ok_or(format!("{role}: no widths"))?;
            if widths.is_empty() && !menu["keep_precision"].as_bool().unwrap_or(false) {
                return Err(format!("{family}: role `{role}`: no width and no kept precision"));
            }
            for w in widths {
                let t = w.as_f64().ok_or("width not a number")? * 2.0;
                if t.fract() != 0.0 || Bits::from_twice(t as u8).is_none() {
                    return Err(format!("{family}: role `{role}`: {w} is not a width the format stores"));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn every_registered_family_has_a_description_that_parses_as_the_shared_format() {
        let ids: Vec<&str> = Registry::global().families().iter().map(|f| f.id()).collect();
        let all = all();
        assert_eq!(
            all.iter().map(|c| c.family.as_str()).collect::<Vec<_>>(),
            ids,
            "one description per family, in registry order"
        );
        for c in &all {
            parses_as_the_shared_format(&c.to_json()).unwrap();
            assert_eq!(c.block, BLOCK);
        }
        assert!(family("no_such_family").is_none());
    }

    #[test]
    fn the_shared_format_check_refuses_what_it_should() {
        let mut v = family("qwen3_5").unwrap().to_json();
        v["roles"]["head"]["widths"] = json!([2.25]);
        assert!(parses_as_the_shared_format(&v).unwrap_err().contains("2.25 is not a width"));
        let mut v = family("qwen3_5").unwrap().to_json();
        v["roles"]["norm"]["keep_precision"] = json!(false);
        assert!(parses_as_the_shared_format(&v).unwrap_err().contains("role `norm`"));
    }

    #[test]
    fn the_menus_are_the_loaders_predicates() {
        // the format's widths, and the loaders' whole-width rule: a trellis' last dimension `16 x bits`, 1..=8 bits
        assert_eq!(whole_widths(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(all_widths(), [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let nemotron: Vec<f64> = crate::families::nemotron_h_omni::weights::EXL3_WIDTHS.map(|b| b as f64).collect();
        assert_eq!(nemotron, whole_widths(), "Nemotron's per-projection widths");
        // Qwen's dense loader refuses exactly the half widths
        for &t in &Bits::ALL_TWICE {
            let bits = Bits::from_twice(t).unwrap();
            let g = gb_exl3::checkpoint::Group {
                prefix: "x".into(),
                bits,
                codebook: gb_exl3::Codebook::Mul1,
                k: 128,
                n: 128,
                in_scales: "suh",
                out_scales: "svh",
                bias: false,
                files: vec![],
                bytes: 0,
            };
            let accepted = crate::weights::refuse_half_width("x", &g, "test").is_ok();
            let listed =
                family("qwen3_5").unwrap().roles.iter().all(|(_, m)| m.widths.is_empty() || m.widths.contains(&bits.as_f64()));
            assert_eq!(accepted, listed, "{} bits", bits.as_f64());
        }
        // whole widths everywhere but Ling, which decodes the half widths in every quantized role but the head
        for c in all() {
            for (role, m) in &c.roles {
                if m.widths.is_empty() {
                    continue;
                }
                let want = if (c.family == "bailing_moe_v3" && *role != "head") || c.family == "lfm3" {
                    all_widths()
                } else {
                    whole_widths()
                };
                assert_eq!(m.widths, want, "{} {role}", c.family);
            }
        }
    }

    #[test]
    fn a_tier_that_is_not_fast_says_why() {
        for c in all() {
            for (role, m) in &c.roles {
                assert_eq!(m.reason.is_none(), m.tier == Tier::Fast, "{} {role}", c.family);
                if m.tier == Tier::None {
                    assert!(m.reason.as_deref().unwrap().starts_with(NOT_SERVABLE), "{} {role}", c.family);
                }
                assert!(m.fast_widths.iter().all(|w| m.widths.contains(w)), "{} {role}", c.family);
                assert_eq!(!m.fast_widths.is_empty(), m.tier == Tier::Generic, "{} {role}", c.family);
            }
        }
    }

    #[test]
    fn the_capture_field_names_the_quantizers_teacher() {
        // `rexl3-quant`'s teacher list (crates/quant/src/teacher/config.rs ARCHITECTURES) names the Qwen3.5 and MiniCPM-V-4.7
        // architectures and no other family's
        let teacher = include_str!("../../quant/src/teacher/config.rs");
        for c in all() {
            let family = Registry::global().families().iter().find(|f| f.id() == c.family).unwrap();
            let named = family.architectures().iter().any(|a| teacher.contains(&format!("\"{a}\"")));
            assert_eq!(c.capture.teacher.is_some(), named, "{}", c.family);
            // a teacher is the Rust route; without one the route says why
            assert_eq!(c.capture.route == CaptureRoute::Rust, named, "{}", c.family);
            assert_eq!(c.capture.reason.is_none(), named, "{}", c.family);
            assert!(!c.capture.multi_node_runner, "{}: no multi-node runner on this branch", c.family);
        }
    }

    #[test]
    fn a_family_without_an_engine_and_an_unknown_architecture_are_not_servable_yet() {
        for c in all() {
            assert_eq!(c.servable, !matches!(c.family.as_str(), "mimo_v2" | "nemotron_decision"), "{}", c.family);
            assert_eq!(c.reason.is_none(), c.servable, "{}", c.family);
        }
        assert!(family("mimo_v2").unwrap().reason.unwrap().starts_with(NOT_SERVABLE));
        let d = family("nemotron_decision").unwrap();
        assert!(d.reason.unwrap().starts_with(NOT_SERVABLE));
        assert!(d.roles.iter().all(|(_, menu)| menu.tier == Tier::None));
        // an EXL3 pack of an architecture no family accepts: described, not refused, and marked
        let dir = std::env::temp_dir().join(format!("rexl3-capabilities-unknown-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures":["SomeNewModelForCausalLM"],"model_type":"some_new","quantization_config":{"quant_method":"exl3"}}"#,
        )
        .unwrap();
        let c = for_pack(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(c.family, "SomeNewModelForCausalLM");
        assert!(!c.servable && c.reason.as_deref().unwrap().starts_with(NOT_SERVABLE), "{:?}", c.reason);
        let v = c.to_json();
        assert_eq!((v["servable"].clone(), v["roles"].clone()), (json!(false), json!({})));
        assert_eq!(v["capture"]["route"], "none");
        parses_as_the_shared_format(&v).unwrap();
    }

    #[test]
    fn the_hash_is_stable_and_moves_with_what_a_pack_may_use() {
        let a = family("glm5_next").unwrap();
        assert_eq!(a.sha256(), family("glm5_next").unwrap().sha256());
        assert!(a.sha256().starts_with("sha256:") && a.sha256().len() == 7 + 64);
        let mut b = a.clone();
        b.roles[0].1.widths.pop();
        assert_ne!(a.sha256(), b.sha256(), "a width the engine drops changes the hash");
        let mut c = a.clone();
        c.schedule = Some(json!({"layers": 1}));
        c.memory = Some(Ok(json!({"kv_bytes_per_token": 1})));
        assert_eq!(a.sha256(), c.sha256(), "a model's memory and schedule do not");
        let mut d = a.clone();
        d.capture = qwen3_5_capture();
        assert_eq!(a.sha256(), d.sha256(), "how a pack is made does not");
        let mut e = a.clone();
        e.servable = false;
        assert_ne!(a.sha256(), e.sha256(), "whether the family is served does");
        // every family's hash differs from every other's
        let mut hashes: Vec<String> = all().iter().map(Capabilities::sha256).collect();
        hashes.sort();
        hashes.dedup();
        assert_eq!(hashes.len(), all().len());
    }

    /// A pack folder holding only a testdata config (the probe reads `config.json` alone).
    fn pack(testdata: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-capabilities-{}-{testdata}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata").join(testdata).join("config.json");
        std::fs::copy(src, dir.join("config.json")).unwrap();
        dir
    }

    #[test]
    fn a_pack_gets_its_familys_menu_with_its_memory_and_schedule() {
        for (testdata, fam) in [("qwen38", "qwen3_5"), ("glm53", "glm5_next"), ("minicpmv4_7", "minicpmv4_7")] {
            let dir = pack(testdata);
            let c = for_pack(&dir).unwrap_or_else(|e| panic!("{testdata}: {e}"));
            assert_eq!(c.family, fam);
            assert_eq!(c.sha256(), family(fam).unwrap().sha256(), "{testdata}: the menu is the family's");
            let v = c.to_json();
            let m = &v["memory"];
            match m.get("error") {
                // a family whose scratch is the kernels' workspace sizes has no memory model in a build without them: said, not faked
                Some(e) if !gb_cuda::rt::kernels_built() => assert!(e.as_str().unwrap().contains("scratch"), "{testdata}: {m}"),
                Some(_) => panic!("{testdata}: {m}"),
                None => assert!(
                    m["kv_bytes_per_token"].as_u64().unwrap() > 0 && m["page_tokens"].as_u64().unwrap() > 0,
                    "{testdata}: {m}"
                ),
            }
            assert!(v["schedule"]["layers"].as_u64().unwrap() > 0, "{testdata}");
            std::fs::remove_dir_all(&dir).unwrap();
        }
        // a MoE model: routed experts, a routed fraction
        let dir = pack("glm53");
        let s = for_pack(&dir).unwrap().to_json()["schedule"].clone();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(s["moe_layers"].as_u64().unwrap() > 0 && s["routed_fraction"].as_f64().unwrap() > 0.0, "{s}");
    }

    #[test]
    fn the_document_is_canonical_and_carries_the_additive_fields() {
        let v = family("nemotron_h_omni").unwrap().to_json();
        let text = serde_json::to_string(&v).unwrap();
        assert_eq!(text, serde_json::to_string(&canonical(&v)).unwrap());
        assert_eq!(v["schema"], SCHEMA);
        assert_eq!(v["speed"], json!([]));
        assert_eq!(v["capture"]["route"], "none");
        assert_eq!(v["capture"]["multi_node"], json!({"split": null, "runner": false}));
        let q = family("qwen3_5").unwrap().to_json();
        assert_eq!((q["capture"]["route"].clone(), q["capture"]["multi_node"]["split"].clone()), (json!("rust"), json!("rows")));
        assert_eq!(v["roles"]["expert"]["tier"], "generic");
        assert_eq!(v["roles"]["expert"]["fast_widths"], json!([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));
        assert!(v.get("memory").is_none() && v.get("schedule").is_none(), "no model, no memory or schedule");
        assert_eq!(v["sha256"], family("nemotron_h_omni").unwrap().sha256());
    }
}
