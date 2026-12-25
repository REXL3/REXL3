//! Standalone CPU integration tests for `Hy4-flash` (DFly2.0) and `Hy4.1-flash` (DFly2.1).
//!
//! Runs with `REXL3_NO_CUDA=1`: it parses the two published config fixtures through `HyV4FlashConfig` and the family
//! registry, checks both drafter contracts, both tensor recipes, the pure-Rust `fuse012` / logit-correction
//! references, and the memory plan for both variants.

use gb_cuda::moe::MoeDims;
use gb_model::families::hy_v4_flash::alloc::{self, DECODE_MOE_ROWS, IHC_FAST_MAX_ROWS, MLA_SPLIT_MAX_ROWS};
use gb_model::families::hy_v4_flash::config::HyV4FlashConfig;
use gb_model::families::hy_v4_flash::dfly::{apply_fuse012_ref, apply_logit_correction_ref, QueryBlock, TargetReuse};
use gb_model::families::hy_v4_flash::inventory::{
    Expected, PackInventory, HY41_PRIMARY_TENSORS, PLAIN_TENSORS, PRIMARY_TENSORS, SIDECAR_TENSORS,
};
use gb_model::families::hy_v4_flash::memory::{self, AnchorState, IndexPool, SparkAdmission, SparkPlan};
use gb_model::family::Registry;
use serde_json::Value;
use std::collections::BTreeMap;

const CONFIG_HY40: &str = include_str!("../../../testdata/hy_v4_flash/config.json");
const CONFIG_HY41: &str = include_str!("../../../testdata/hy_v4_flash/config_hy41.json");

fn parsed(text: &str) -> (Value, HyV4FlashConfig) {
    let root: Value = serde_json::from_str(text).expect("fixture is JSON");
    let cfg = HyV4FlashConfig::from_json(&root).expect("fixture parses as Hy4 flash config");
    (root, cfg)
}

fn hy40() -> HyV4FlashConfig {
    parsed(CONFIG_HY40).1
}

fn hy41() -> HyV4FlashConfig {
    parsed(CONFIG_HY41).1
}

fn shapes(rows: Vec<gb_model::families::hy_v4_flash::inventory::Row>) -> BTreeMap<String, Vec<usize>> {
    rows.into_iter().map(|row| (row.name, row.shape)).collect()
}

#[test]
fn both_configs_parse_and_detect_as_the_hy4_flash_family() {
    let registry = Registry::global();
    for (label, text) in [("Hy4-flash", CONFIG_HY40), ("Hy4.1-flash", CONFIG_HY41)] {
        let (root, cfg) = parsed(text);
        assert_eq!(cfg.model_type, "hy_v4_flash", "{label}");
        assert_eq!(cfg.layers, 42, "{label}");
        assert_eq!(cfg.hidden, 3072, "{label}");
        assert_eq!(cfg.vocab, 120_832, "{label}");
        assert_eq!(cfg.moe.experts, 512, "{label}");
        assert_eq!(cfg.moe.latent, 1536, "{label}");
        assert_eq!(cfg.engram.layer_ids, vec![2, 12, 22, 32], "{label}");
        let family = registry.detect(&root).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(family.id(), "hy_v4_flash", "{label}");
        assert!(family.architectures().contains(&"HYV4FlashForConditionalGeneration"), "{label}");
        assert!(family.architectures().contains(&"HYV4FlashForCausalLM"), "{label}");
        assert!(family.prefix_cache(), "{label}: prefix cache is wired");
    }
}

#[test]
fn hy40_drafter_is_dfly20_five_step_with_hidden_correction() {
    let c = hy40();
    let d = &c.dfly;
    assert_eq!((d.layers, d.predictions, d.block_size), (5, 5, 6));
    assert_eq!(d.query_slots(), 6, "anchor plus five prediction slots");
    assert_eq!(d.max_draft_tokens(), 5);
    assert_eq!(d.mask_token_id, 120_009);
    assert!(d.hidden_correction, "DFly2.0 corrects hidden state per slot");
    assert!(!d.enable_logit_correction, "DFly2.0 has no low-rank logit correction");
    assert!(!d.has_fuse012());
    assert_eq!(d.mtp_fusion, "slot0");
    assert!(!d.use_mtp_fuse012);
    assert!(!d.sample_from_anchor);
    assert!(!d.confidence_head_with_lc);
    assert_eq!((d.logit_correction_rank, d.logit_correction_intermediate_size, d.logit_correction_num_slots), (0, 0, 0));
    assert_eq!(d.target_kv_layers, vec![25, 29, 33, 37, 41]);
    assert_eq!(d.target_kv_layers, d.target_index_layers);

    let reuse = TargetReuse::new(d).expect("DFly2.0 target reuse");
    assert_eq!(reuse.bindings().len(), 5);
    for (i, binding) in reuse.bindings().iter().enumerate() {
        assert_eq!(binding.draft, i);
        assert_eq!(binding.target_kv, [25, 29, 33, 37, 41][i]);
        assert_eq!(binding.target_index, binding.target_kv);
        assert_eq!(binding.external_topk, 2048);
        assert_eq!(binding.padded_indices, (2048 + 6_usize).div_ceil(128) * 128);
        assert!(!binding.has_draft_indexer);
    }

    let block = QueryBlock::new(120_001, 4096, d).expect("DFly2.0 query block");
    assert_eq!(block.tokens.len(), 6);
    assert_eq!(block.tokens[0], 120_001, "the anchor leads the block");
    assert!(block.tokens[1..].iter().all(|&t| t == d.mask_token_id));
    assert_eq!(block.positions, (4096..4102).collect::<Vec<_>>());
}

#[test]
fn hy41_drafter_is_dfly21_seven_step_with_fuse012_and_logit_correction() {
    let c = hy41();
    let d = &c.dfly;
    assert_eq!((d.layers, d.predictions, d.block_size), (5, 7, 8));
    assert_eq!(d.query_slots(), 7, "sample_from_anchor needs one slot per prediction");
    assert_eq!(d.max_draft_tokens(), 7);
    assert_eq!(d.mask_token_id, 120_009);
    assert!(!d.hidden_correction, "DFly2.1 replaces hidden correction with logit correction");
    assert!(d.enable_logit_correction);
    assert!(d.has_fuse012());
    assert_eq!(d.mtp_fusion, "fuse012");
    assert!(d.use_mtp_fuse012);
    assert!(d.sample_from_anchor);
    assert!(d.confidence_head_with_lc);
    assert_eq!((d.logit_correction_rank, d.logit_correction_intermediate_size, d.logit_correction_num_slots), (128, 3072, 7));
    assert_eq!(d.target_kv_layers, vec![25, 29, 33, 37, 41]);
    assert_eq!(d.target_kv_layers, d.target_index_layers);

    let reuse = TargetReuse::new(d).expect("DFly2.1 target reuse");
    assert_eq!(reuse.bindings().len(), 5);
    for (i, binding) in reuse.bindings().iter().enumerate() {
        assert_eq!(binding.draft, i);
        assert_eq!(binding.target_kv, [25, 29, 33, 37, 41][i]);
        assert_eq!(binding.target_index, binding.target_kv);
        assert_eq!(binding.padded_indices, (2048 + 7_usize).div_ceil(128) * 128);
    }

    let block = QueryBlock::new(120_001, 8192, d).expect("DFly2.1 query block");
    assert_eq!(block.tokens.len(), 7);
    assert_eq!(block.tokens[0], 120_001);
    assert!(block.tokens[1..].iter().all(|&t| t == d.mask_token_id));
    assert_eq!(block.positions, (8192..8199).collect::<Vec<_>>());
}

#[test]
fn hy40_inventory_keeps_the_published_tp1v4_census() {
    let c = hy40();
    let expected = Expected::new(&c).expect("Hy4.0 recipe");
    assert_eq!(expected.primary_len(), PRIMARY_TENSORS);
    assert_eq!(expected.plain_count(), PLAIN_TENSORS);
    assert_eq!(expected.group_count(), 63_253);
    assert_eq!(expected.routed_group_count(), 62_976);
    assert_eq!(expected.dfly_group_count(), 30);
    assert_eq!(expected.sidecar_len(), SIDECAR_TENSORS);
    assert_eq!(expected.primary_rows(0).len(), PRIMARY_TENSORS);

    let shape_map = shapes(expected.primary_rows(0));
    assert_eq!(shape_map["lm_head.trellis"], vec![3072 / 16, 120_832 / 16, 48]);
    assert!(shape_map.contains_key("model.dfly_layers.mtp_fusion.gate"));
    assert!(!shape_map.keys().any(|name| name.contains("logit_correction")), "DFly2.0 has no logit correction tensors");
    assert!(!shape_map.keys().any(|name| name.ends_with("mtp_fusion.gate1") || name.ends_with("mtp_fusion.gate2")));
    assert_eq!(shape_map["model.dfly_layers.confidence_head.proj.weight"], vec![1, 3072]);
}

#[test]
fn hy41_inventory_has_1968_plain_tensors_with_dfly21_extras_and_no_hidden_correction() {
    let c = hy41();
    let expected = Expected::new(&c).expect("Hy4.1 recipe");
    assert_eq!(expected.primary_len(), HY41_PRIMARY_TENSORS);
    assert_eq!(HY41_PRIMARY_TENSORS, 1968);
    assert_eq!(expected.primary_len(), 1968);
    assert_eq!(expected.group_count(), 0, "Hy4.1 has no compressed groups");
    assert_eq!(expected.plain_count(), 1968);
    assert_eq!(expected.sidecar_len(), 0, "Hy4.1 Engram tables are primary BF16 tensors");

    let rows = expected.primary_rows(0);
    assert_eq!(rows.len(), 1968);
    // Round-trip through the fail-closed inventory matcher with an empty sidecar.
    let inventory = PackInventory::from_rows(&c, rows.clone(), Vec::new()).expect("Hy4.1 inventory matches");
    assert_eq!(inventory.primary.len(), 1968);
    assert!(inventory.sidecar.is_empty());

    let shape_map = shapes(rows);
    let hidden = c.hidden;
    let rank = c.dfly.logit_correction_rank;
    let inter = c.dfly.logit_correction_intermediate_size;
    let slots = c.dfly.logit_correction_num_slots;
    assert_eq!(c.vocab, 120_832);
    assert_eq!((hidden, rank, inter, slots), (3072, 128, 3072, 7));

    // Low-rank logit correction tensors and shapes.
    assert_eq!(shape_map["model.dfly_layers.logit_correction.hidden_norm.weight"], vec![hidden]);
    assert_eq!(shape_map["model.dfly_layers.logit_correction.embed_norm.weight"], vec![hidden]);
    assert_eq!(shape_map["model.dfly_layers.logit_correction.gate_proj.weight"], vec![inter, 2 * hidden]);
    assert_eq!(shape_map["model.dfly_layers.logit_correction.up_proj.weight"], vec![inter, 2 * hidden]);
    assert_eq!(shape_map["model.dfly_layers.logit_correction.down_proj.weight"], vec![rank, inter]);
    assert_eq!(shape_map["model.dfly_layers.logit_correction.out_proj.weight"], vec![c.vocab, rank]);
    assert_eq!(shape_map["model.dfly_layers.logit_correction.slot_scale"], vec![slots]);

    // fuse012 gates: gate is shared with DFly2.0, gate1/gate2 are new.
    for name in ["model.dfly_layers.mtp_fusion.gate", "model.dfly_layers.mtp_fusion.gate1", "model.dfly_layers.mtp_fusion.gate2"]
    {
        assert_eq!(shape_map[name], vec![hidden], "{name}");
    }

    // Confidence head reads cat(hidden, low): [1, hidden + rank] == [1, 3200].
    assert_eq!(shape_map["model.dfly_layers.confidence_head.proj.weight"], vec![1, hidden + rank]);
    assert_eq!(shape_map["model.dfly_layers.confidence_head.proj.weight"], vec![1, 3200]);
    assert_eq!(shape_map["model.dfly_layers.confidence_head.proj.bias"], vec![1]);

    // No hidden-correction tensors survive in DFly2.1.
    assert!(!shape_map.keys().any(|name| name.contains("hidden_correction")), "Hy4.1 must not carry hidden_correction.* tensors");
    assert!(!shape_map.keys().any(|name| name.ends_with(".trellis")), "Hy4.1 trace has no compressed groups");
    // BF16 Engram tables are primary tensors and keep their published rows.
    assert_eq!(
        shape_map["model.layers.1.engram_layer.multi_head_embedding.embedding.weight"],
        vec![c.engram.table_rows[0], c.engram.head_dim]
    );
}

#[test]
fn hy41_exl3_inventory_and_load_plan_accept_254617_primary_and_8_sidecar_tensors() {
    use gb_model::families::hy_v4_flash::inventory::{EXL3_GROUPS, HY41_EXL3_PLAIN_TENSORS, HY41_EXL3_PRIMARY_TENSORS};
    use gb_model::families::hy_v4_flash::plan::LoadPlan;
    let c = hy41();
    let expected = Expected::new_exl3(&c).expect("Hy4.1 EXL3 recipe");
    assert_eq!(expected.group_count(), EXL3_GROUPS);
    assert_eq!(expected.plain_count(), HY41_EXL3_PLAIN_TENSORS);
    assert_eq!(expected.primary_len(), HY41_EXL3_PRIMARY_TENSORS);
    assert_eq!(expected.sidecar_len(), SIDECAR_TENSORS);
    let rows = expected.primary_rows(0);
    let side = expected.sidecar_rows();
    let inventory = PackInventory::from_rows(&c, rows.clone(), side).expect("Hy4.1 EXL3 inventory matches");
    assert_eq!(inventory.primary.len(), 254_617);
    assert_eq!(inventory.sidecar.len(), 8);
    let plan = LoadPlan::new(&c, &inventory, 0).expect("Hy4.1 EXL3 LoadPlan accepts 254,617 + 8");
    assert_eq!(plan.items.len(), 254_617 + 8);
    let shape_map = shapes(rows);
    assert_eq!(shape_map["model.dfly_layers.logit_correction.slot_scale"], vec![7]);
    assert_eq!(shape_map["model.dfly_layers.confidence_head.proj.weight"], vec![1, 3200]);
    assert!(shape_map.contains_key("model.dfly_layers.mtp_fusion.gate1"));
    assert!(shape_map.contains_key("model.dfly_layers.mtp_fusion.gate2"));
    assert!(!shape_map.keys().any(|n| n.contains("hidden_correction")));
}

#[test]
fn fuse012_reference_matches_zero_gate_and_slot_identities() {
    let d = 4usize;
    let base: Vec<Vec<f32>> =
        vec![vec![1.0, -2.0, 3.0, 0.5], vec![4.0, 5.0, -6.0, 7.0], vec![-1.0, 2.0, 2.0, -2.0], vec![8.0, 0.0, 9.0, 10.0]];
    let fused = vec![10.0, 20.0, 30.0, 40.0];

    // Zero gates leave every slot untouched.
    let zeros = [0.0f32; 4];
    let mut slots = base.clone();
    apply_fuse012_ref(&mut slots, &fused, &zeros[..], Some(&zeros[..]), Some(&zeros[..])).unwrap();
    assert_eq!(slots, base);

    // `gate` hits slot 0 only when gate1/gate2 are absent.
    let gate = [0.5, -0.25, 0.0, 2.0];
    let mut slots = base.clone();
    apply_fuse012_ref(&mut slots, &fused, &gate[..], None, None).unwrap();
    for i in 0..4 {
        assert!((slots[0][i] - (base[0][i] + gate[i] * fused[i])).abs() < 1e-6);
    }
    assert_eq!(&slots[1..], &base[1..]);

    // gate1 and gate2 scale the same fused row into slots 1 and 2; slot 3 is never touched.
    let gate1 = [0.1, 0.2, 0.3, 0.4];
    let gate2 = [-0.5, 0.0, 1.0, 0.0];
    let mut slots = base.clone();
    apply_fuse012_ref(&mut slots, &fused, &gate[..], Some(&gate1[..]), Some(&gate2[..])).unwrap();
    for slot in 0..4 {
        let g = match slot {
            0 => Some(gate),
            1 => Some(gate1),
            2 => Some(gate2),
            _ => None,
        };
        for i in 0..4 {
            let want = match g {
                Some(g) => base[slot][i] + g[i] * fused[i],
                None => base[slot][i],
            };
            assert!((slots[slot][i] - want).abs() < 1e-6, "slot {slot} element {i}");
        }
    }

    // Width mismatches are refused, not silently truncated.
    let mut short = base.clone();
    assert!(apply_fuse012_ref(&mut short, &fused, &[0.0f32; 3][..], None, None).is_err());
    assert!(apply_fuse012_ref(&mut short, &fused[..3], &gate[..], None, None).is_err());
    assert!(apply_fuse012_ref(&mut [], &fused, &gate[..], None, None).is_err());
    assert_eq!(d, fused.len());
}

fn zero_gate_proj() -> Vec<f32> {
    // intermediate 3 x combined width (2 * hidden 4)
    vec![0.0; 3 * 8]
}

fn nonzero_lc_weights() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    // hidden = 4, rank = 2, intermediate = 3, vocab = 5
    let gate: Vec<f32> = (0..24).map(|i| 0.01 * (i as f32 + 1.0)).collect();
    let up: Vec<f32> = (0..24).map(|i| -0.008 * (i as f32 + 1.0)).collect();
    let down: Vec<f32> = (0..6).map(|i| 0.05 * (i as f32 + 1.0)).collect();
    let out: Vec<f32> = (0..10).map(|i| 0.03 * (i as f32 + 1.0)).collect();
    (gate, up, down, out)
}

#[test]
fn logit_correction_reference_matches_zero_gate_scaling_and_residual_delta() {
    let (rank, inter, vocab) = (2usize, 3usize, 5usize);
    let h = [1.0f32, -2.0, 3.0, 0.5];
    let prev = [0.5f32, 1.0, -1.5, 2.0];
    let hidden_norm = [1.0f32; 4];
    let embed_norm = [1.0f32; 4];
    let (gate, up, down, out) = nonzero_lc_weights();

    // Zero gate projection => zero low-rank vector and unchanged logits.
    let initial = [0.25f32, -1.0, 2.5, 0.0, 4.0];
    let zero = zero_gate_proj();
    let mut logits = initial;
    let low = apply_logit_correction_ref(
        &mut logits,
        &h,
        &prev,
        &hidden_norm,
        &embed_norm,
        &zero,
        &up,
        &down,
        &out,
        1.0,
        rank,
        inter,
        1e-5,
    )
    .unwrap();
    assert_eq!(low, vec![0.0; rank]);
    assert_eq!(logits, initial, "zero gate yields an identity correction");

    // Non-zero weights produce a residual delta on the vocab logits and return the rank-wide low vector.
    let mut logits_one = initial;
    let low_one = apply_logit_correction_ref(
        &mut logits_one,
        &h,
        &prev,
        &hidden_norm,
        &embed_norm,
        &gate,
        &up,
        &down,
        &out,
        1.0,
        rank,
        inter,
        1e-5,
    )
    .unwrap();
    assert_eq!(low_one.len(), rank);
    assert!(low_one.iter().any(|&v| v.abs() > 1e-6), "low-rank vector is non-zero");
    for v in &low_one {
        assert!(v.is_finite());
    }
    let delta_one: Vec<f32> = logits_one.iter().zip(initial).map(|(l, i)| l - i).collect();
    assert!(delta_one.iter().any(|&d| d.abs() > 1e-6), "vocab logits change by a non-zero residual");

    // slot_scale multiplies both the returned low vector and the logits delta linearly.
    let mut logits_quarter = initial;
    let low_quarter = apply_logit_correction_ref(
        &mut logits_quarter,
        &h,
        &prev,
        &hidden_norm,
        &embed_norm,
        &gate,
        &up,
        &down,
        &out,
        0.25,
        rank,
        inter,
        1e-5,
    )
    .unwrap();
    for i in 0..rank {
        assert!((low_quarter[i] - 0.25 * low_one[i]).abs() < 1e-6, "low[{i}] scales by slot_scale");
    }
    for i in 0..vocab {
        let delta_q = logits_quarter[i] - initial[i];
        assert!((delta_q - 0.25 * delta_one[i]).abs() < 1e-5, "logit delta[{i}] scales by slot_scale");
    }

    // slot_scale = 0 zeroes the correction exactly.
    let mut logits_zero = initial;
    let low_zero = apply_logit_correction_ref(
        &mut logits_zero,
        &h,
        &prev,
        &hidden_norm,
        &embed_norm,
        &gate,
        &up,
        &down,
        &out,
        0.0,
        rank,
        inter,
        1e-5,
    )
    .unwrap();
    assert_eq!(low_zero, vec![0.0; rank]);
    assert_eq!(logits_zero, initial);

    // Shape mismatches are refused.
    let mut short_logits = initial;
    assert!(apply_logit_correction_ref(
        &mut short_logits,
        &h[..3],
        &prev,
        &hidden_norm,
        &embed_norm,
        &gate,
        &up,
        &down,
        &out,
        1.0,
        rank,
        inter,
        1e-5,
    )
    .is_err());
}

#[test]
fn alloc_plan_is_nonzero_and_holds_the_eight_row_verify_for_both_variants() {
    assert_eq!(DECODE_MOE_ROWS, 16);
    assert_eq!(verify_rows(5), 6, "Hy4.0 verify rows");
    assert_eq!(verify_rows(7), 8, "Hy4.1 verify rows");
    assert!(verify_rows(8) <= DECODE_MOE_ROWS, "an 8-row verify fits in DECODE_MOE_ROWS");
    assert_eq!(MLA_SPLIT_MAX_ROWS, 8);

    let plan_of = |cfg: &HyV4FlashConfig, label: &str| -> (u64, u64, u64) {
        // A 32K context, one slot and the narrowest prefill chunk at a generous available-memory budget.
        let fixed = memory::fixed_scratch_bytes(cfg);
        let chunk = memory::chunk_scratch_bytes(cfg, 512, 32_768);
        assert!(fixed > 0, "{label}: fixed scratch must be non-zero");
        assert!(chunk > 0, "{label}: chunk scratch must be non-zero");
        assert!(cfg.dfly.block_size <= DECODE_MOE_ROWS, "{label}: verify block exceeds DECODE_MOE_ROWS");
        assert!(cfg.dfly.block_size <= IHC_FAST_MAX_ROWS, "{label}: verify rows exceed the two-stage iHC limit");
        assert!(cfg.dfly.query_slots() <= DECODE_MOE_ROWS, "{label}: query slots exceed DECODE_MOE_ROWS");
        assert!(
            alloc::topk_fast_fits(cfg.dfly.block_size, cfg.vocab, 8),
            "{label}: the verify's top-k must fit the decode fast path"
        );
        assert!(alloc::valid_prefill_chunk(512));
        let plan = SparkPlan::admit(SparkAdmission {
            config: cfg,
            mem_available: 1u64 << 40, // 1 TiB budget: we are pricing the planes, not the host
            weight_bytes: 0,
            bind_scratch_bytes: 0,
            slots: 1,
            context: 32_768,
            index_pool: IndexPool::Unpooled,
            anchor: AnchorState::Idle,
            vision_bytes: 0,
            activation_bytes: 0,
            prefix_cache_bytes: 0,
            engram_cache_bytes: 0,
            prefill_chunk: 512,
        })
        .unwrap_or_else(|e| panic!("{label}: memory plan refused: {e}"));
        assert_eq!(plan.context, 32_768);
        assert!(plan.required > 0, "{label}: required bytes must be non-zero");
        let scratch = plan
            .planes
            .iter()
            .find(|p| p.name == "prefill chunk scratch")
            .unwrap_or_else(|| panic!("{label}: plan must price the prefill chunk scratch"));
        assert!(scratch.bytes > 0, "{label}: prefill chunk scratch plane is zero");
        (plan.required, fixed, chunk)
    };

    let c40 = hy40();
    let c41 = hy41();
    let (total40, fixed40, chunk40) = plan_of(&c40, "Hy4-flash");
    let (total41, fixed41, chunk41) = plan_of(&c41, "Hy4.1-flash");

    // Hy4.1 carries the low-rank logit-correction scratch and a wider query block, so its plan is strictly larger.
    assert!(fixed41 > fixed40, "Hy4.1 fixed scratch must include logit_correction and wider query slots");
    assert_eq!(chunk41, chunk40, "the chunk scratch is shared; only fixed scratch differs by variant");
    assert!(total41 > total40, "Hy4.1 plan must be larger than Hy4.0");

    // Both verify widths (6 for Hy4.0 and 8 for Hy4.1) fit in one decode MoE block.
    assert_eq!(c40.dfly.block_size, 6);
    assert_eq!(c41.dfly.block_size, 8);
    assert!(c40.dfly.block_size <= DECODE_MOE_ROWS && c41.dfly.block_size <= DECODE_MOE_ROWS);
}

/// The widest speculative verify of `predictions` drafts plus the anchor row.
const fn verify_rows(predictions: usize) -> usize {
    predictions + 1
}

/// The exact fixed-scratch byte formula of `alloc::Scratch` buffers that do not scale with the chunk.
fn expected_fixed_scratch_bytes(c: &HyV4FlashConfig) -> u64 {
    let h = c.hidden as u64;
    let heads = c.swa_heads.max(c.heads) as u64;
    let q = c.dfly.query_slots().max(6) as u64;
    let lc = if c.dfly.enable_logit_correction {
        let rank = c.dfly.logit_correction_rank as u64;
        let inter = c.dfly.logit_correction_intermediate_size as u64;
        2 * rank * 2 + inter * 2 + (h + rank) * 2 + c.vocab as u64 * 4
    } else {
        0
    };
    alloc::fast_decode_scratch_bytes() as u64
        + 2048 * c.swa_heads as u64 * 512 * 2
        + 2048 * c.swa_heads as u64 * 512 * 2
        + MLA_SPLIT_MAX_ROWS as u64 * heads * alloc::MLA_SPLITS as u64 * 514 * 4
        + 8 * 4
        + 2 * 256 * 4
        + 5 * q * h * 2
        + 8 * 4
        + alloc::DFLY_GATE_BYTES as u64
        + lc
}

/// The exact chunk-scratch byte formula of `alloc::Scratch` buffers that scale with `chunk`.
fn expected_chunk_scratch_bytes(c: &HyV4FlashConfig, chunk: usize, capacity: usize) -> u64 {
    let (r, h) = (chunk as u64, c.hidden as u64);
    let ir = alloc::index_rows(chunk) as u64;
    let swa_qwidth = (c.swa_heads * 256) as u64;
    let slot = r * 16_384u64.max(swa_qwidth) * 2;
    let pool = (3 * slot).max(r * 5 * h * 4).max(2 * slot + r * h * 4);
    let dims = MoeDims {
        hidden: c.moe.latent,
        inter: c.moe.intermediate,
        experts: c.moe.experts,
        topk: c.moe.top_k,
        scale: 1.0,
        limit: 1.0,
    };
    let moe_prefill = memory::moe_prefill_scratch_bytes(&dims, chunk);
    r * 16
        + r * h * 2
        + r * 4 * h * 4
        + r * h * 2
        + r * c.q_rank as u64 * 2
        + pool // q, gate, attn, a, b, c, f32a, f32b, eng_k, eng_v shared pool
        + r * 576 * 2
        + r * c.moe.latent as u64 * 2
        + r * 4 * 4
        + alloc::logits_bytes(c.vocab) as u64
        + 2 * r * 64 * 4
        + DECODE_MOE_ROWS as u64 * h * 2
        + r * alloc::SELECTION_STRIDE as u64 * 4
        + r * 2 * 4
        + ir * capacity.div_ceil(4) as u64 * 4
        + (r + 4) * 128 * 2
        + ir * 16 * 128 * 4
        + r * 16 * 96 * 2
        + alloc::forward_workspace_bytes(c, chunk) as u64
        + moe_prefill
}

#[test]
fn scratch_byte_formulas_match_alloc_for_both_variants_with_the_exact_hy41_delta() {
    assert_eq!(alloc::PREFILL_CHUNK_DEFAULT, 8192);
    assert_eq!(alloc::PREFILL_CHUNK_MAX, 8192);
    assert_eq!(alloc::PREFILL_CHUNK_LADDER, [8192, 4096, 2048, 1024, 512]);
    assert!(alloc::valid_prefill_chunk(8192));
    let c40 = hy40();
    let c41 = hy41();
    let h = c40.hidden as u64;
    assert_eq!(c41.hidden, c40.hidden);
    assert_eq!(
        memory::fixed_scratch_bytes(&c40),
        277_600_336,
        "fixed scratch now includes DFLY_GATE_BYTES and MLA_INNER_ROWS=2048"
    );
    assert_eq!(memory::chunk_scratch_bytes(&c40, 8192, 262_144), 3_973_782_208);
    assert_eq!(memory::chunk_build_bytes(&c40, 4096, 1, 262_144), 2_532_291_344);
    assert_eq!(memory::chunk_build_bytes(&c40, 4096, 1, 1_048_576), 2_934_944_528);
    assert_eq!(memory::chunk_build_bytes(&c40, 8192, 1, 262_144), 4_552_192_784);
    assert_eq!(memory::chunk_build_bytes(&c40, 8192, 1, 1_048_576), 4_954_845_968);

    for (label, c) in [("Hy4-flash", &c40), ("Hy4.1-flash", &c41)] {
        assert_eq!(memory::fixed_scratch_bytes(c), expected_fixed_scratch_bytes(c), "{label}: fixed scratch formula");
        for (chunk, capacity) in [(512usize, 32_768usize), (1024, 32_768), (2048, 32_768), (4096, 32_768), (8192, 32_768)] {
            assert_eq!(
                memory::chunk_scratch_bytes(c, chunk, capacity),
                expected_chunk_scratch_bytes(c, chunk, capacity),
                "{label}: chunk scratch formula at {chunk} rows / {capacity} tokens"
            );
        }
    }

    let q40 = c40.dfly.query_slots().max(6) as u64;
    let q41 = c41.dfly.query_slots().max(6) as u64;
    assert_eq!((q40, q41), (6, 7), "Hy4.0 has six query slots, Hy4.1 seven");
    let rank = c41.dfly.logit_correction_rank as u64;
    let inter = c41.dfly.logit_correction_intermediate_size as u64;
    // alloc::Scratch: lc_low (rank*2) + lc_low_scaled (rank*2) + lc_act (inter*2) + lc_conf_in ((h+rank)*2)
    // + lc_logits (vocab*4); Hy4.0 allocates none of these (zero-length buffers).
    let lc_delta = 2 * rank * 2 + inter * 2 + (h + rank) * 2 + c41.vocab as u64 * 4;
    assert_eq!(lc_delta, 2 * 128 * 2 + 3072 * 2 + (3072 + 128) * 2 + 120_832 * 4);
    assert_eq!(lc_delta, 496_384, "low-rank logit-correction scratch bytes");
    // alloc::Scratch: dfly_h, dfly_carry, dfly_z, dfly_f, dfly_e are each q*h*2.
    let query_delta = 5 * (q41 - q40) * h * 2;
    assert_eq!(query_delta, 5 * 3072 * 2);
    assert_eq!(query_delta, 30_720, "one extra DFly query slot across five buffers");
    assert_eq!(
        memory::fixed_scratch_bytes(&c41) - memory::fixed_scratch_bytes(&c40),
        lc_delta + query_delta,
        "Hy4.1's fixed scratch exceeds Hy4.0's by exactly the logit-correction plus query-slot delta"
    );
    assert_eq!(lc_delta + query_delta, 527_104);
    for (chunk, capacity) in [(512usize, 32_768usize), (2048, 32_768), (4096, 32_768), (8192, 32_768)] {
        assert_eq!(
            memory::chunk_scratch_bytes(&c41, chunk, capacity),
            memory::chunk_scratch_bytes(&c40, chunk, capacity),
            "chunk scratch is identical across variants at {chunk} rows / {capacity} tokens"
        );
    }
}
