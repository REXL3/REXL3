//! The boot's plan without the boot: the bytes [`engine::build_engine`] holds for a pack at a window, from the pack's headers, the
//! draft's own load and the card's free memory, so a window, an expert rate or a cache size is chosen before an encode or a boot.
//!
//! Every figure is the boot's own arithmetic ([`engine::slot_plan`], [`engine::slot_fit`], [`engine::prefix_shape`],
//! [`Scratch::planned_bytes`], [`hostmem::planning_free_on`], [`serve::floor_bytes_for_device`]) in the order the boot applies it, or
//! is named an estimate below. Nothing of the target's weights is loaded; the draft (under a GiB) is loaded and dropped to measure
//! what its loader holds, since that is the one figure its headers do not give (the arena the loader reserves around the weights).
//! The trellis of an expert at another rate is the one estimate: it scales with the bits (`Weights::at_expert_bits`).

use serde_json::{json, Value};
use std::path::Path;

use super::alloc::{KvMode, Scratch, MAX_ROWS};
use super::dspark::DsparkScratch;
use super::engine::{prefix_margin_from, prefix_shape, slot_fit, slot_plan, slot_room, PrefixAsk, SlotPlan, PREFIX_MARGIN_BYTES};
use super::inventory::{self, ShardRows, TensorRow, UNEMBED};
use super::memory::{activation_reserve_from, ACTIVATION_RESERVE};
use super::weights::Inkling2Weights;
use super::{dflash2, dspark, engine, Inkling2Config, SIDECAR};
use crate::error::ModelError;
use crate::hostmem;
use crate::serve::{floor_bytes_for_device, ServeOptions};

const GIB: f64 = (1u64 << 30) as f64;
const MIB: f64 = (1u64 << 20) as f64;

/// A pack's weights by the class the boot decides on: what `--no-vision`, the draft and an expert rate change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Weights {
    /// The routed experts' trellis: the bytes an expert rate sets (they grow with the bits).
    pub experts_trellis: u64,
    /// The routed experts' `suh`, `svh` and `mul1`: the same at every rate.
    pub experts_scales: u64,
    /// The attention projections and their norms, convolutions and clips.
    pub attention: u64,
    /// The LM head: in the main shards, or in the head sidecar directory a pack keeps it in.
    pub head: u64,
    /// Everything else the trunk holds whatever the rate: the embedding, the norms, the residual mixes.
    pub trunk: u64,
    /// The vision tower (`--no-vision` leaves it on disk).
    pub vision: u64,
    /// The DSpark sidecar (`mtp.safetensors`), loaded only when it is the drafter.
    pub dspark: u64,
}

impl Weights {
    pub fn experts(&self) -> u64 {
        self.experts_trellis + self.experts_scales
    }

    /// What the boot holds with the vision tower and the sidecar loaded or not.
    pub fn resident(&self, vision: bool, dspark: bool) -> u64 {
        self.experts()
            + self.attention
            + self.head
            + self.trunk
            + if vision { self.vision } else { 0 }
            + if dspark { self.dspark } else { 0 }
    }

    /// This pack with its experts' trellis at `bits` instead of the `pack_bits` it was encoded at: an estimate (the trellis is
    /// proportional to the bits; the scales and everything beside the experts are the pack's own).
    pub fn at_expert_bits(&self, pack_bits: f64, bits: f64) -> Weights {
        let mut w = *self;
        if pack_bits > 0.0 && bits > 0.0 {
            w.experts_trellis = (self.experts_trellis as f64 * bits / pack_bits).round() as u64;
        }
        w
    }

    /// The bits the pack's routed experts were encoded at, read from the first expert trellis' inner width (`16 * twice`).
    pub fn expert_bits(main: &[ShardRows]) -> Option<f64> {
        main.iter()
            .flat_map(|s| s.tensors.iter())
            .find(|t| is_expert(&t.name) && t.name.ends_with(".trellis"))
            .and_then(|t| t.shape.get(2))
            .map(|inner| *inner as f64 / 32.0)
    }
}

fn is_expert(name: &str) -> bool {
    name.contains(".mlp.experts.")
}

/// The pack's bytes by class from its headers: the main shards, the head sidecar directory's shards when the pack keeps the head
/// apart, and the DSpark sidecar when it has one.
pub fn by_class(main: &[ShardRows], head: &[ShardRows], sidecar: Option<&ShardRows>) -> Weights {
    let mut w = Weights::default();
    let mut add = |t: &TensorRow, w: &mut Weights| {
        let n = t.name.as_str();
        let b = t.bytes();
        if is_expert(n) {
            if n.ends_with(".trellis") {
                w.experts_trellis += b;
            } else {
                w.experts_scales += b;
            }
        } else if n.starts_with("model.visual.") {
            w.vision += b;
        } else if n.starts_with(UNEMBED) {
            w.head += b;
        } else if n.contains(".attn.") {
            w.attention += b;
        } else {
            w.trunk += b;
        }
    };
    for t in main.iter().flat_map(|s| s.tensors.iter()) {
        add(t, &mut w);
    }
    for t in head.iter().flat_map(|s| s.tensors.iter()) {
        add(t, &mut w);
    }
    if let Some(s) = sidecar {
        w.dspark += s.tensors.iter().map(TensorRow::bytes).sum::<u64>();
    }
    w
}

/// What the boot is asked, with the figures a plan knows before it: the pack's bytes by class replaced by the one number the boot
/// measures after the load (`weights`), and the card's free memory measured now instead of after the load.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BootPlanInput<'a> {
    pub cfg: &'a Inkling2Config,
    pub slots: usize,
    pub prefill_chunk: usize,
    pub window_rows: usize,
    pub kv_mode: KvMode,
    pub has_dspark: bool,
    pub drafting: bool,
    /// The target's bytes on the device at this rate.
    pub weights: u64,
    /// The draft's bytes on the device (its loader's load, measured); 0 without a draft.
    pub draft: u64,
    /// The draft's ring for one prefix snapshot (`Draft::slot_ring_bytes`); 0 without a draft.
    pub ring_snap: u64,
    /// The card's free bytes now, the context up and nothing loaded; `None` when no device answered.
    pub cuda_free: Option<u64>,
    /// The host's `MemAvailable` now.
    pub host_available: Option<u64>,
    pub integrated: bool,
    pub floor: u64,
    pub margin: u64,
    pub prefix: Option<PrefixAsk>,
}

/// The boot's plan for one window: every figure the boot's `slot_plan`, `memory_view` and `prefix_plan` lines report, computed.
/// The figures that need the card are `None` when no device answered (`plan` on a build host: the pack's bytes and the slot plan
/// are exact, the fit is unknown).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowPlan {
    pub window: usize,
    pub max_rows: usize,
    /// The boot's `scratch_bytes`: the piece buffers and the attention scratch, the DSpark scratch included.
    pub scratch: u64,
    pub slot: SlotPlan,
    /// What the boot measures as the planning free before the state: after the weights, the draft and the scratch.
    pub planning_free: Option<u64>,
    /// The bytes the slots may take (`engine::slot_room`).
    pub room: Option<u64>,
    pub fits: Option<bool>,
    /// When the window does not fit: the longest window (whole pages) that does at these slots.
    pub largest_window: Option<usize>,
    /// The prefix cache's shape: `(snapshot slots, cap tokens, arena bytes)`, `None` when off, nothing fits, or no device answered.
    pub snapshots: Option<(usize, usize, usize)>,
    /// Free after the arena, beside the margin: what the reserve and the graphs come out of.
    pub left: Option<u64>,
}

/// [`engine::build_engine`]'s arithmetic for one window, in its order: the slot plan, the room it must fit, and the cache shaped
/// from what is left. No device is touched.
pub fn plan_window(i: &BootPlanInput<'_>, window: usize) -> WindowPlan {
    let max_rows = i.prefill_chunk.max(i.window_rows).min(MAX_ROWS);
    let scratch_plain = Scratch::planned_bytes(i.cfg, max_rows);
    let draft_scratch = if i.has_dspark { DsparkScratch::bytes(i.cfg, max_rows) } else { 0 };
    let slot = slot_plan(i.cfg, i.slots, window, i.kv_mode, i.has_dspark, i.drafting, max_rows, draft_scratch);
    let Some(cuda_free) = i.cuda_free else {
        return WindowPlan {
            window,
            max_rows,
            scratch: scratch_plain + slot.pieces,
            slot,
            planning_free: None,
            room: None,
            fits: None,
            largest_window: None,
            snapshots: None,
            left: None,
        };
    };
    // the boot measures the planning free once the weights, the draft and the scratch are on the device and before the state
    let cuda_before_state = cuda_free.saturating_sub(i.weights).saturating_sub(i.draft).saturating_sub(scratch_plain);
    let planning_free = hostmem::planning_free_from_available(cuda_before_state, i.host_available, i.integrated);
    let room = slot_room(planning_free, i.floor, i.margin);
    let fits = slot.total() <= room;
    let largest_window = if fits {
        None
    } else {
        Some(slot_fit(i.cfg, i.slots, window, i.kv_mode, i.has_dspark, i.drafting, max_rows, draft_scratch, room).1)
    };
    // the prefix arena is sized from what is left once the state, the pieces and the round buffers are allocated, less the floor
    let cuda_after = cuda_before_state.saturating_sub(slot.total());
    let host_after = i.host_available.map(|h| h.saturating_sub(slot.total()));
    let free_for_prefix = hostmem::planning_free_from_available(cuda_after, host_after, i.integrated).saturating_sub(i.floor);
    let snapshots = prefix_shape(i.prefix, i.cfg, i.kv_mode, i.has_dspark, window, Some(free_for_prefix), i.margin, i.ring_snap)
        .ok()
        .flatten();
    let left = match snapshots {
        Some((_, _, bytes)) => free_for_prefix.saturating_sub(bytes as u64),
        None => free_for_prefix,
    };
    WindowPlan {
        window,
        max_rows,
        scratch: scratch_plain + slot.pieces,
        slot,
        planning_free: Some(planning_free),
        room: Some(room),
        fits: Some(fits),
        largest_window,
        snapshots,
        left: Some(left),
    }
}

/// The plan for `o`'s pack at each of `windows` (the serving window first when `windows` is empty) and each of `expert_bits`
/// (the pack's own rate only when empty): text a person reads, or the same as JSON.
pub fn plan(o: &ServeOptions, windows: &[usize], expert_bits: &[f64], json_out: bool) -> Result<String, ModelError> {
    let dir = &o.model_dir;
    let cfg = Inkling2Config::from_dir(dir).map_err(ModelError::Config)?;
    let main = inventory::read_main(dir).map_err(ModelError::Config)?;
    let sidecar_path = dir.join(SIDECAR);
    let sidecar =
        if sidecar_path.is_file() { Some(inventory::read_shard(&sidecar_path).map_err(ModelError::Config)?) } else { None };
    let head_dir = inventory::head_sidecar_dir(dir).map_err(ModelError::Config)?;
    let head = match &head_dir {
        Some(h) => inventory::read_indexed(h).map_err(ModelError::Config)?,
        None => Vec::new(),
    };
    let classes = by_class(&main, &head, sidecar.as_ref());
    let pack_bits = Weights::expert_bits(&main).unwrap_or(0.0);
    let weights_meta = Inkling2Weights::new(&cfg, dir, main, sidecar.clone()).map_err(ModelError::Config)?;
    let cfg = weights_meta.config().clone();
    // the drafter, the vision tower and the KV mode as the boot picks them
    let draft_dir = crate::serve::draft_dir_for(o.spec, o.draft_dir.clone()).filter(|_| o.drafting && o.spec.uses_mtp());
    let want_dspark = o.drafting && o.spec.uses_mtp() && sidecar.is_some() && draft_dir.is_none();
    let want_vision = o.vision.is_some();
    let (kv_mode, _) = engine::kv_mode_from_env()?;
    let slots = o.slots.max(1);
    let prefill_chunk = o.prefill_chunk.clamp(1, MAX_ROWS);
    let max_rows = prefill_chunk.max(o.window_rows).min(MAX_ROWS);

    // the card, now: the context comes up and nothing is loaded; with no device (a build host) the pack and the slot plans are
    // still exact and the fit is unknown
    let device = gb_cuda::rt::init_context().ok();
    let integrated = device.map_or(false, |()| gb_cuda::rt::device_is_integrated());
    let host = hostmem::MemInfo::read();
    let floor = floor_bytes_for_device(o.floor_bytes, integrated);
    let margin = prefix_margin_from(|k| std::env::var(k).ok()).map_err(ModelError::Config)?;
    let reserve = activation_reserve_from(|k| std::env::var(k).ok()).unwrap_or(ACTIVATION_RESERVE);
    let prefix = engine::prefix_request(o);

    // the draft: loaded by its own loader and dropped, to measure what that loader holds (the one figure its headers do not give)
    let mut draft_bytes = 0u64;
    let mut ring_snap = 0u64;
    let mut draft_line = String::from("none");
    if let (Some(d), Some(())) = (draft_dir.as_deref(), device) {
        let pack = dflash2::check(d, &cfg)?;
        let head_bits = (weights_meta.unembed().map_err(ModelError::Config)?.twice / 2) as usize;
        let before = gb_cuda::rt::mem_info().map_err(ModelError::Cuda)?.0 as u64;
        let loaded = dflash2::load(&pack, &cfg, head_bits, slots, super::model::piece_cap_for(max_rows))?;
        let during = gb_cuda::rt::mem_info().map_err(ModelError::Cuda)?.0 as u64;
        ring_snap = loaded.draft.slot_ring_bytes() as u64;
        draft_bytes = before.saturating_sub(during).max(loaded.declared_bytes);
        draft_line = format!(
            "{} (declared {:.2} GiB, the loader held {:.2} GiB, a transient arena of {:.2} GiB while it loads)",
            d.display(),
            loaded.declared_bytes as f64 / GIB,
            draft_bytes as f64 / GIB,
            crate::draft::arena_block_bytes(&pack, crate::draft::use_fp8_draft(crate::draft::DraftGeom::INKLING2_MINI)) as f64
                / GIB
        );
        drop(loaded);
    } else if let Some(d) = draft_dir.as_deref() {
        draft_line = format!("{} (not loaded: no device answered; its bytes are not in the figures below)", d.display());
    }
    let cuda_free = device.and_then(|()| gb_cuda::rt::mem_info().ok()).map(|(free, _)| free as u64);
    let host_available = host.as_ref().map(|h| h.available);

    let windows: Vec<usize> = if windows.is_empty() { vec![o.max_model_len.max(1)] } else { windows.to_vec() };
    let rates: Vec<f64> = if expert_bits.is_empty() { vec![pack_bits] } else { expert_bits.to_vec() };
    let base = BootPlanInput {
        cfg: &cfg,
        slots,
        prefill_chunk,
        window_rows: o.window_rows,
        kv_mode,
        has_dspark: want_dspark,
        drafting: o.drafting,
        weights: 0,
        draft: draft_bytes,
        ring_snap,
        cuda_free,
        host_available,
        integrated,
        floor,
        margin,
        prefix,
    };
    let mut rows: Vec<(f64, u64, Vec<WindowPlan>)> = Vec::with_capacity(rates.len());
    for bits in rates {
        let weights = classes.at_expert_bits(pack_bits, bits).resident(want_vision, want_dspark);
        let input = BootPlanInput { weights, ..base };
        rows.push((bits, weights, windows.iter().map(|&w| plan_window(&input, w)).collect()));
    }

    if json_out {
        return Ok(plan_json(
            &dir.display().to_string(),
            &classes,
            pack_bits,
            &draft_line,
            cuda_free,
            host_available,
            integrated,
            floor,
            margin,
            reserve,
            &rows,
        ));
    }
    Ok(plan_text(
        &dir.display().to_string(),
        &classes,
        pack_bits,
        &draft_line,
        cuda_free,
        host_available,
        integrated,
        floor,
        margin,
        reserve,
        &rows,
    ))
}

fn plan_text(
    pack: &str,
    classes: &Weights,
    pack_bits: f64,
    draft_line: &str,
    cuda_free: Option<u64>,
    host_available: Option<u64>,
    integrated: bool,
    floor: u64,
    margin: u64,
    reserve: u64,
    rows: &[(f64, u64, Vec<WindowPlan>)],
) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "rexl3 plan: {pack} (experts {pack_bits:.2} bpw, {:.2} GiB trellis + {:.2} GiB scales; attention {:.2}, head {:.2}, trunk {:.2} GiB; vision {:.2}, sidecar {:.2} GiB on disk)\n",
        classes.experts_trellis as f64 / GIB,
        classes.experts_scales as f64 / GIB,
        classes.attention as f64 / GIB,
        classes.head as f64 / GIB,
        classes.trunk as f64 / GIB,
        classes.vision as f64 / GIB,
        classes.dspark as f64 / GIB
    ));
    s.push_str(&format!("draft: {draft_line}\n"));
    s.push_str(&format!(
        "device: {}, cuda_free {}, host available {}, floor {:.2} GiB, cache margin {:.2} GiB, activation reserve {:.2} GiB\n",
        match cuda_free {
            Some(_) if integrated => "unified memory",
            Some(_) => "discrete",
            None => "none (no CUDA device answered: the pack's bytes and the slot plans are exact, the fit is unknown)",
        },
        cuda_free.map_or("n/a".to_string(), |c| format!("{:.2} GiB", c as f64 / GIB)),
        host_available.map_or("n/a".to_string(), |h| format!("{:.2} GiB", h as f64 / GIB)),
        floor as f64 / GIB,
        margin as f64 / GIB,
        reserve as f64 / GIB
    ));
    for (bits, weights, plans) in rows {
        s.push_str(&format!(
            "experts at {bits:.2} bpw{}: the boot holds {:.2} GiB of target weights{}\n",
            if (*bits - pack_bits).abs() < 1e-9 { " (the pack's own)" } else { "" },
            *weights as f64 / GIB,
            if (*bits - pack_bits).abs() < 1e-9 { "" } else { " (an estimate: the trellis scales with the bits)" }
        ));
        for p in plans {
            s.push_str(&format!(
                "  window {}: max_rows {}, scratch {:.2} GiB, slot plan {:.2} GiB (state {:.2}, pieces {:.2}, rounds {:.2}), planning free {}, room {} -> {}\n",
                p.window,
                p.max_rows,
                p.scratch as f64 / GIB,
                p.slot.total() as f64 / GIB,
                p.slot.state as f64 / GIB,
                p.slot.pieces as f64 / GIB,
                p.slot.rounds as f64 / GIB,
                p.planning_free.map_or("n/a".to_string(), |f| format!("{:.2} GiB", f as f64 / GIB)),
                p.room.map_or("n/a".to_string(), |r| format!("{:.2} GiB", r as f64 / GIB)),
                match (p.fits, p.largest_window) {
                    (None, _) => "FIT UNKNOWN (no device)".to_string(),
                    (Some(true), _) => "FITS".to_string(),
                    (Some(false), Some(w)) => format!("DOES NOT FIT (a window of {w} fits at these slots)"),
                    (Some(false), None) => "DOES NOT FIT (no window fits at these slots)".to_string(),
                }
            ));
            match (p.snapshots, p.left) {
                (Some((n, cap, bytes)), Some(left)) => s.push_str(&format!(
                    "    prefix cache: {n} snapshots of {cap} tokens, {:.2} GiB; {:.2} GiB left beside the margin\n",
                    bytes as f64 / GIB,
                    left as f64 / GIB
                )),
                (None, Some(left)) => s.push_str(&format!(
                    "    prefix cache: off or nothing fits; {:.2} GiB left beside the margin\n",
                    left as f64 / GIB
                )),
                _ => {}
            }
        }
    }
    s
}

fn plan_json(
    pack: &str,
    classes: &Weights,
    pack_bits: f64,
    draft_line: &str,
    cuda_free: Option<u64>,
    host_available: Option<u64>,
    integrated: bool,
    floor: u64,
    margin: u64,
    reserve: u64,
    rows: &[(f64, u64, Vec<WindowPlan>)],
) -> String {
    let windows = |plans: &[WindowPlan]| {
        plans
            .iter()
            .map(|p| {
                json!({
                    "window": p.window,
                    "max_rows": p.max_rows,
                    "scratch_bytes": p.scratch,
                    "slot_plan_bytes": p.slot.total(),
                    "state_bytes": p.slot.state,
                    "pieces_bytes": p.slot.pieces,
                    "rounds_bytes": p.slot.rounds,
                    "planning_free_bytes": p.planning_free,
                    "room_bytes": p.room,
                    "fits": p.fits,
                    "largest_window": p.largest_window,
                    "snapshots": p.snapshots.map(|(n, cap, b)| json!({"slots": n, "cap_tokens": cap, "bytes": b})),
                    "left_bytes": p.left,
                })
            })
            .collect::<Vec<_>>()
    };
    let doc = json!({
        "pack": pack,
        "expert_bits": pack_bits,
        "weights_bytes": {
            "experts_trellis": classes.experts_trellis,
            "experts_scales": classes.experts_scales,
            "attention": classes.attention,
            "head": classes.head,
            "trunk": classes.trunk,
            "vision": classes.vision,
            "dspark": classes.dspark,
        },
        "draft": draft_line,
        "device": {
            "integrated": integrated,
            "cuda_free_bytes": cuda_free,
            "host_available_bytes": host_available,
            "floor_bytes": floor,
            "margin_bytes": margin,
            "reserve_bytes": reserve,
        },
        "rates": rows.iter().map(|(bits, weights, plans)| json!({
            "expert_bits": bits,
            "estimated": (*bits - pack_bits).abs() >= 1e-9,
            "weights_bytes": weights,
            "windows": windows(plans),
        })).collect::<Vec<_>>(),
    });
    Value::to_string(&doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::inkling2_loop::config;
    use crate::families::inkling2_loop::inventory::ShardRows;

    fn row(name: &str, bytes: u64) -> TensorRow {
        TensorRow { name: name.to_string(), dtype: "I16".into(), shape: vec![1, 1, 1], begin: 0, end: bytes }
    }

    fn shard(file: &str, tensors: Vec<TensorRow>) -> ShardRows {
        ShardRows { file: file.to_string(), data_start: 0, tensors }
    }

    fn real_cfg() -> Inkling2Config {
        config::tests::real()
    }

    fn gib(g: f64) -> u64 {
        (g * GIB) as u64
    }

    #[test]
    fn by_class_sorts_the_pack_the_way_the_boot_decides() {
        let main = vec![
            shard(
                "model-00001-of-00002.safetensors",
                vec![
                    row("model.llm.embed.weight", 1000),
                    row("model.visual.patch.weight", 300),
                    row("model.llm.layers.0.attn.wq_du.trellis", 50),
                    row("model.llm.layers.0.attn.norm.weight", 10),
                ],
            ),
            shard(
                "model-00002-of-00002.safetensors",
                vec![
                    TensorRow { shape: vec![8, 8, 64], ..row("model.llm.layers.0.mlp.experts.0.gate_up.trellis", 400) },
                    row("model.llm.layers.0.mlp.experts.0.gate_up.suh", 40),
                    row("model.llm.layers.0.mlp.experts.0.gate_up.mul1", 4),
                ],
            ),
        ];
        let head = vec![shard("model-00001-of-00001.safetensors", vec![row("model.llm.unembed.trellis", 200)])];
        let sidecar = shard("mtp.safetensors", vec![row("layers.0.mlp.weight", 500)]);
        let w = by_class(&main, &head, Some(&sidecar));
        assert_eq!(
            w,
            Weights { experts_trellis: 400, experts_scales: 44, attention: 60, head: 200, trunk: 1000, vision: 300, dspark: 500 }
        );
        assert_eq!(Weights::expert_bits(&main), Some(2.0), "the first expert trellis' inner width is 16 * twice: 64 / 32 bits");
        assert_eq!(w.resident(false, false), 1704, "vision and sidecar stay on disk");
        assert_eq!(w.resident(true, true), 2504);
    }

    #[test]
    fn at_expert_bits_scales_the_trellis_and_nothing_else() {
        let w =
            Weights { experts_trellis: 6_000, experts_scales: 300, attention: 500, head: 350, trunk: 900, ..Default::default() };
        let at3 = w.at_expert_bits(2.0, 3.0);
        assert_eq!(at3.experts_trellis, 9_000);
        assert_eq!(at3.experts_scales, 300);
        assert_eq!(at3.resident(false, false) - w.resident(false, false), 3_000);
        assert_eq!(w.at_expert_bits(2.0, 2.0), w, "the pack's own rate is the pack");
        assert_eq!(w.at_expert_bits(0.0, 3.0), w, "an unknown pack rate leaves the pack as it is");
    }

    fn input<'a>(cfg: &'a Inkling2Config, weights: u64, cuda_free: u64) -> BootPlanInput<'a> {
        BootPlanInput {
            cfg,
            slots: 1,
            prefill_chunk: 512,
            window_rows: 64,
            kv_mode: KvMode::Bf16,
            has_dspark: false,
            drafting: true,
            weights,
            draft: gib(0.9),
            ring_snap: gib(0.01),
            cuda_free: Some(cuda_free),
            host_available: Some(gib(25.0)),
            integrated: false,
            floor: gib(0.5),
            margin: gib(1.0),
            prefix: Some(PrefixAsk::Window),
        }
    }

    #[test]
    fn a_window_fits_until_the_weights_take_its_room() {
        let cfg = real_cfg();
        // a 24 GiB card as a boot finds it: 21.82 GiB free once the context and the scratch are up. The scratch holds the EXL3
        // workspaces, which a stub build prices at nothing and a CUDA build at their real size (`exl3_linear::prefill_scratch_bytes`),
        // so the card is stated after the scratch: the same card in both builds
        let card = |weights: f64| input(&cfg, gib(weights), Scratch::planned_bytes(&cfg, 512) + gib(21.82));
        // the 2.0 bpw pack and its draft: the window the matrix booted, with the cache on
        let roomy = plan_window(&card(7.46), 262_144);
        assert_eq!(roomy.fits, Some(true), "262,144 fits beside 7.46 GiB of weights on a 24 GiB card");
        assert!(roomy.snapshots.is_some(), "the cache is on when the window fits with room");
        assert_eq!(roomy.max_rows, 512);
        // the 3.0 bpw pack: the window still fits, and leaves the cache nothing (two snapshots of the smallest reach do not fit)
        let mid = plan_window(&card(10.3), 262_144);
        assert_eq!(mid.fits, Some(true), "262,144 fits beside 10.3 GiB of weights");
        assert_eq!(mid.snapshots, None, "with the cache off: nothing is left for it");
        // a pack 0.7 GiB heavier than that: the window does not fit, and the plan names the one that does
        let heavy = plan_window(&card(11.0), 262_144);
        assert_eq!(heavy.fits, Some(false), "262,144 does not fit beside 11.0 GiB of weights");
        let largest = heavy.largest_window.unwrap();
        assert!(largest < 262_144 && largest % super::super::memory::PAGE_TOKENS as usize == 0, "a whole-page window: {largest}");
        assert_eq!(plan_window(&card(11.0), largest).fits, Some(true), "the named window fits");
    }

    #[test]
    fn the_plan_follows_the_boot_s_order_weights_draft_scratch_then_the_state() {
        let cfg = real_cfg();
        let base = input(&cfg, gib(7.46), gib(23.4));
        let p = plan_window(&base, 131_072);
        // the planning free is measured after the weights, the draft and the scratch, before the state
        let before_state = base.cuda_free.unwrap() - base.weights - base.draft - Scratch::planned_bytes(&cfg, 512);
        assert_eq!(p.planning_free, Some(before_state));
        assert_eq!(p.room, Some(before_state - base.floor - base.margin));
        assert_eq!(p.scratch, Scratch::planned_bytes(&cfg, 512) + p.slot.pieces, "the boot's scratch_bytes carries the pieces");
        // a heavier pack moves the planning free by exactly its growth
        let heavier = plan_window(&BootPlanInput { weights: base.weights + gib(1.0), ..base }, 131_072);
        assert_eq!(p.planning_free.unwrap() - heavier.planning_free.unwrap(), gib(1.0));
        // with the cache off nothing is spent after the state
        let off = plan_window(&BootPlanInput { prefix: None, ..base }, 131_072);
        assert_eq!(off.snapshots, None);
        assert_eq!(off.left, Some(before_state - p.slot.total() - base.floor));
    }

    #[test]
    fn without_a_device_the_pack_and_the_slot_plans_are_exact_and_the_fit_unknown() {
        let cfg = real_cfg();
        let p = plan_window(&input(&cfg, gib(7.46), gib(22.4)), 131_072);
        let blind = BootPlanInput { cuda_free: None, ..input(&cfg, gib(7.46), gib(22.4)) };
        let q = plan_window(&blind, 131_072);
        assert_eq!(
            (q.fits, q.largest_window, q.snapshots, q.left, q.planning_free, q.room),
            (None, None, None, None, None, None)
        );
        assert_eq!((q.slot, q.scratch, q.max_rows), (p.slot, p.scratch, p.max_rows), "what needs no card is the same");
    }
}
