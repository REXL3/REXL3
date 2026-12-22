//! DeepSeek-V4.1 pack-format widths and KV cache pricing: `compress_ratios` (the KV layout's ratios, REXL3/REXL3#157),
//! the EXL3 trellis widths the routed experts and the NextN experts may carry (including half-integer 1.5/2.5/3.5 bpw),
//! the cache's format (`--kv-dtype`, `q4` on a serve boot) across `memory`, `plan`, and prefix-cache snapshots, and the
//! grouped resident fast MoE switch, which defaults ON with an explicit opt-out.
//!
//! CPU only: the committed fixture is the pack's own `config.json`, so these run everywhere.
use gb_model::families::deepseek_v41::alloc::{expert_projection_bytes, expert_projection_bytes_k2, KvQuant};
use gb_model::families::deepseek_v41::bind::bind;
use gb_model::families::deepseek_v41::config::SUPPORTED_COMPRESS_RATIOS;
use gb_model::families::deepseek_v41::device::{fast_moe_enabled, slot_trellis_bytes, Exl3Slot};
use gb_model::families::deepseek_v41::inventory::{MtpExpertFormat, PackInventory, Row};
use gb_model::families::deepseek_v41::memory::{memory_profile, DeepseekV41MemorySource};
use gb_model::families::deepseek_v41::plan::{
    attn_planes_bytes, estimated_snapshot_bytes, kv_bytes_per_token, snapshot_bytes, SNAPSHOT_REF_TOKENS,
};
use gb_model::families::deepseek_v41::DeepseekV41Config;
use gb_model::family::MemorySource;
use gb_model::memory::MemoryOptions;
use serde_json::{json, Value};

fn fixture() -> Value {
    serde_json::from_str(include_str!("../../../testdata/deepseek_v41/config.json")).expect("the fixture is JSON")
}

fn cfg() -> DeepseekV41Config {
    DeepseekV41Config::from_json(&fixture()).expect("the pack's own config loads")
}

/// The pack the config implies, as inventory rows: every name, dtype and shape matching by construction.
fn rows() -> Vec<Row> {
    PackInventory::expected(&cfg(), MtpExpertFormat::Int4).expect("the config implies a pack").rows(0)
}

/// Every trunk-expert trellis row with `last` int16 words a 16x16 tile, leaving every other tensor alone.
fn rows_with_trellis_width(last: usize) -> Vec<Row> {
    let mut rows = rows();
    for r in rows.iter_mut().filter(|r| r.name.contains(".ffn.experts.") && r.name.ends_with(".trellis")) {
        let dims = r.shape.clone();
        r.shape = vec![dims[0], dims[1], last];
        r.bytes = (dims[0] * dims[1] * last * 2) as u64;
    }
    rows
}

#[test]
fn the_grouped_fast_moe_switch_is_on_by_default_and_only_an_explicit_off_turns_it_off() {
    // the shipped default: unset (or empty) is ON, because the grouped resident path is what the decode contract runs
    assert!(fast_moe_enabled(None), "unset means on");
    assert!(fast_moe_enabled(Some("")), "an empty value means on");
    assert!(fast_moe_enabled(Some("1")), "1 is on, and is the default so no profile pins it");
    assert!(fast_moe_enabled(Some("on")));
    assert!(fast_moe_enabled(Some("true")));
    assert!(fast_moe_enabled(Some("yes")));
    // the opt-out, any case and either spelling of the numbers
    for off in ["0", "off", "false", "no", "OFF", "False", "No", " 0 ", "0\n"] {
        assert!(!fast_moe_enabled(Some(off)), "`{off}` must turn the grouped path off");
    }
}

#[test]
fn the_packs_config_loads_and_uses_only_the_supported_ratios() {
    let c = DeepseekV41Config::from_json(&fixture()).expect("the pack's own config loads");
    assert_eq!(c.compress.ratios.len(), 43, "40 trunk layers and 3 NextN layers");
    assert!(c.compress.ratios.iter().all(|r| SUPPORTED_COMPRESS_RATIOS.contains(r)), "{:?}", c.compress.ratios);
    assert_eq!(SUPPORTED_COMPRESS_RATIOS, [0, 1, 2]);
}

#[test]
fn a_ratio_the_layout_does_not_price_is_refused_with_its_entry_and_the_supported_values() {
    // a trunk layer, the last trunk layer and a NextN entry; ratios that divide the page and ratios that do not
    for (entry, ratio) in [(2usize, 4u64), (20, 3), (39, 8), (42, 4), (0, 255), (5, 256), (7, u32::MAX as u64)] {
        let mut j = fixture();
        j["text_config"]["compress_ratios"][entry] = json!(ratio);
        let e = DeepseekV41Config::from_json(&j).expect_err("refused");
        let want = format!("compress_ratios[{entry}]` is {ratio}, this engine implements ratios [0, 1, 2]");
        assert!(e.contains(&want), "entry {entry}, ratio {ratio}: {e}");
    }
}

// ------------------------------------------------------------------------------------------ the cache's format at 262K and 1M

/// **The `gb_sched` memory model prices the cache's format.** `q4` (the serve default) is 25,712 B a token and `fp16` (the
/// opt-in) 71,680: 2.787x, from the device's own row bytes — a 512-wide compressed entry at 368 B / 1,024 B and a 128-wide
/// index key at 80 B / 256 B.
#[test]
fn the_memory_model_prices_a_q4_token_two_point_eight_times_under_fp16() {
    let c = cfg();
    let opts = MemoryOptions::serving_defaults();
    let q4 = memory_profile(&c, KvQuant::Q4, &opts).expect("q4 profile");
    let f16 = memory_profile(&c, KvQuant::F16, &opts).expect("fp16 profile");
    assert_eq!(q4.kv_bytes_per_token(), 25_712);
    assert_eq!(f16.kv_bytes_per_token(), 71_680);
    let ratio = f16.kv_bytes_per_token() as f64 / q4.kv_bytes_per_token() as f64;
    assert!((2.7..2.9).contains(&ratio), "{ratio}");
    // a page is 256 tokens of it, in both formats, with no rounding
    assert_eq!(q4.kv_page_bytes(), 25_712 * 256);
    assert_eq!(f16.kv_page_bytes(), 71_680 * 256);
    // the family's own source prices q4 unless it is told otherwise
    let dflt = DeepseekV41MemorySource::new(c.clone()).profile(&opts).expect("default profile");
    assert_eq!(dflt.kv_bytes_per_token(), 25_712);
    let stated = DeepseekV41MemorySource::with_kv(c, KvQuant::F16).profile(&opts).expect("fp16 profile");
    assert_eq!(stated.kv_bytes_per_token(), 71_680);
}

/// **The two memory models agree about the format, at the two contexts the profile publishes.** `plan::attn_planes_bytes`
/// (what admission charges and the model allocates) and `memory`'s profile (what `gb_sched` prices) are different models of the
/// same cache — one prices the DSA planes' five buffers over the four KV source layers, the other a paged latent over every
/// layer — but they are built from the same device row sizes, so both put `q4` between 2.6x and 2.9x under `fp16` and stay
/// within a quarter of each other. (They are not equal by construction: the plan's figure is the compressed entries' own
/// 2.667x, the profile's 2.857x.)
#[test]
fn a_q4_cache_is_two_point_four_times_under_fp16_at_262k_and_1m_in_both_models() {
    let c = cfg();
    let opts = MemoryOptions::serving_defaults();
    let mem_ratio = {
        let q4 = memory_profile(&c, KvQuant::Q4, &opts).expect("q4 profile");
        let f16 = memory_profile(&c, KvQuant::F16, &opts).expect("fp16 profile");
        f16.kv_bytes_per_token() as f64 / q4.kv_bytes_per_token() as f64
    };
    let plan_ratio = {
        let q4 = kv_bytes_per_token(&c, 1, KvQuant::Q4);
        let f16 = kv_bytes_per_token(&c, 1, KvQuant::F16);
        assert_eq!(
            (q4, f16),
            (1_248, 3_328),
            "the three ratio-2 KV sources (2, 8, 14) at 224 B and layer 20 at 576 B (q4); 9,416 B/token was the price of 40 planes"
        );
        f16 as f64 / q4 as f64
    };
    assert!((2.6..2.9).contains(&plan_ratio), "plan {plan_ratio}");
    assert!((2.6..2.9).contains(&mem_ratio), "memory {mem_ratio}");
    assert!((mem_ratio - plan_ratio).abs() < 0.25, "memory {mem_ratio} against plan {plan_ratio}");
    for ctx in [262_144usize, 1_048_576] {
        for slots in [1usize, 8] {
            let f16 = attn_planes_bytes(&c, ctx, slots, KvQuant::F16);
            let q4 = attn_planes_bytes(&c, ctx, slots, KvQuant::Q4);
            let ratio = f16 as f64 / q4 as f64;
            // the window ring and the published selection are fp16/i32 in both layouts, and only four planes carry the
            // context, so the whole planes are 2.6x apart
            assert!((2.4..2.9).contains(&ratio), "ctx {ctx}, {slots} slot(s): {ratio}");
            assert!(q4 < f16);
            // the planes are linear in the slots and grow with the context, in both formats
            assert_eq!(attn_planes_bytes(&c, ctx, slots * 2, KvQuant::Q4), q4 * 2);
            assert!(attn_planes_bytes(&c, 2 * ctx, slots, KvQuant::Q4) > q4);
        }
    }
}

/// **A q4 prefix-cache snapshot is reserved at the q4 row's bytes.** The per-slot reservation the boot hands the cache budget is
/// `snapshot_bytes` at the reference prefix, not a flat 8 MiB: 4.4 MiB at q4 against 12.5 MiB at fp16, from the source layers'
/// entries and keys alone.
#[test]
fn a_q4_prefix_snapshot_is_priced_at_the_q4_row() {
    let c = cfg();
    let q4 = estimated_snapshot_bytes(&c, KvQuant::Q4);
    let f16 = estimated_snapshot_bytes(&c, KvQuant::F16);
    assert_eq!(SNAPSHOT_REF_TOKENS, 4_096);
    // 4 source layers (2, 8, 14 at ratio 2, 20 at ratio 1): 2048 entries x 3 + 4096 x 1, at 368 + 80 B / 1,024 + 256 B
    assert_eq!(q4, (2_048 * 3 + 4_096) * (368 + 80));
    assert_eq!(f16, (2_048 * 3 + 4_096) * (1_024 + 256));
    assert_eq!((q4, f16), (4_587_520, 13_107_200));
    assert!((f16 as f64 / q4 as f64 - 2.857).abs() < 0.01, "{}", f16 as f64 / q4 as f64);
    // a longer prefix holds proportionally more, and an empty one nothing
    assert_eq!(snapshot_bytes(&c, 262_144, KvQuant::Q4), q4 * 64);
    assert_eq!(snapshot_bytes(&c, 1_048_576, KvQuant::Q4), q4 * 256);
    assert_eq!(snapshot_bytes(&c, 0, KvQuant::Q4), 0);
}

// ------------------------------------------------------------------------------------------ half-integer & exact trellis widths

/// The eleven widths the format writes are the eleven cell counts a trellis may have: `8 * K2` for
/// `K2 in {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}`. The half-integer widths (24 = 1.5, 40 = 2.5, 56 = 3.5 bpw) are three of
/// them; the inventory accepts each one, and a bound expert states that same `k2` instead of halving it.
#[test]
fn every_trellis_width_the_format_writes_binds_at_its_own_k2() {
    let c = cfg();
    let widths = [(16usize, 2u8), (24, 3), (32, 4), (40, 5), (48, 6), (56, 7), (64, 8), (80, 10), (96, 12), (112, 14), (128, 16)];
    for &(last, _) in &widths {
        PackInventory::from_rows(&c, rows_with_trellis_width(last))
            .unwrap_or_else(|e| panic!("{last} words a tile is a width the format writes: {e}"));
    }
    // and a bound tree carries each width as its own `k2` (the half-integer three, which is what the re-upload would use)
    for (last, k2) in [(24usize, 3u8), (40, 5), (56, 7), (64, 8)] {
        let inv = PackInventory::from_rows(&c, rows_with_trellis_width(last)).expect("a width the format writes");
        let w = bind(&inv, &c).unwrap_or_else(|e| panic!("{last} words a tile: {e}"));
        let expert = &w.layers[0].experts.experts[0];
        for (p, proj) in expert.projections().into_iter().enumerate() {
            assert_eq!(proj.k2, k2, "projection {p} at {last} words a tile");
            // and the tree's own byte count is the `k2` one, not the halved `bits` one
            assert_eq!(proj.bytes(), expert_projection_bytes_k2(proj.k, proj.n, k2), "projection {p} at {last}");
        }
    }
}

/// `72` words a tile is 4.5 bits: a multiple of 8, inside the old `16..=128` window, and a width no codebook is defined
/// for. It is refused by name, and so is every other cell count the format does not write.
#[test]
fn a_trellis_width_the_format_has_no_codebook_for_is_refused_by_name() {
    let c = cfg();
    for last in [0usize, 8, 20, 72, 88, 104, 120, 144, 160, 256] {
        let e = PackInventory::from_rows(&c, rows_with_trellis_width(last)).expect_err("refused");
        let text = e.to_string();
        assert!(text.contains("trellis"), "{last}: the refusal names the tensor: {text}");
        assert!(
            text.contains("[16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128]"),
            "{last}: the refusal lists the widths the format writes: {text}"
        );
        assert!(text.contains(&format!(", {last}]")), "{last}: and what it found: {text}");
    }
}

/// The byte sizing of one expert projection at a half-integer width: `(k / 16) * (n / 16) * (8 * k2) * 2` of trellis
/// bytes plus the 4-byte marker and the two fp16 scale vectors. `expert_projection_bytes` (whole bits) delegates to it,
/// so a 2-bit projection and a `K2 = 4` one are the same bytes and an odd `K2` is not rounded down.
#[test]
fn a_half_integer_projection_is_priced_exactly() {
    // 1.5 bpw sits between the 1- and 2-bit prices: a truncating price would charge the 1-bit one
    assert_eq!(expert_projection_bytes_k2(5_120, 2_304, 3), (5_120u64 / 16) * (2_304 / 16) * 24 * 2 + 4 + 2 * 5_120 + 2 * 2_304);
    assert!(expert_projection_bytes_k2(5_120, 2_304, 3) > expert_projection_bytes(5_120, 2_304, 1));
    assert!(expert_projection_bytes_k2(5_120, 2_304, 3) < expert_projection_bytes(5_120, 2_304, 2));
    for bits in 1..=8u8 {
        assert_eq!(
            expert_projection_bytes(5_120, 2_304, bits),
            expert_projection_bytes_k2(5_120, 2_304, 2 * bits),
            "{bits} bits"
        );
    }
    // the pack's own two ends, as `alloc`'s own test has them: 1 bit and 4 bits
    assert_eq!(expert_projection_bytes(5_120, 2_304, 1), 5_120 * 2_304 / 8 + 4 + 2 * 5_120 + 2 * 2_304);
    assert_eq!(expert_projection_bytes(5_120, 2_304, 4), 4 * (5_120 * 2_304 / 8) + 4 + 2 * 5_120 + 2 * 2_304);
}

/// A streamed expert's slot states its own `k2` and slices the trellis by it, so an odd width's record view is the bytes
/// the record holds — `(k / 16) * (n / 16) * (8 * k2) * 2`, twelve bytes a tile short of the `bits * 2` figure.
#[test]
fn a_streamed_slot_slices_an_odd_width_exactly() {
    use gb_exl3::checkpoint::Group;
    use gb_exl3::{Bits, Codebook};
    let g = |k2: u8| Group {
        prefix: "layers.0.ffn.experts.0.w1".into(),
        bits: Bits::from_twice(k2).expect("a width the format writes"),
        codebook: Codebook::Mul1,
        k: 5_120,
        n: 2_304,
        in_scales: "suh",
        out_scales: "svh",
        bias: false,
        files: vec![],
        bytes: 0,
    };
    for k2 in [2u8, 3, 4, 5, 6, 7, 8] {
        let slot = Exl3Slot::of(&g(k2), [0, 4, 8, 12]).expect("a bias-free Expert group is a slot");
        assert_eq!((slot.k, slot.n, slot.k2), (5_120, 2_304, k2 as usize), "k2 {k2}: the width is the group's");
        assert_eq!(slot.trellis_bytes(), (5_120 / 16) * (2_304 / 16) * (8 * k2 as usize) * 2, "k2 {k2}");
        assert_eq!(slot.trellis_bytes() as u64, g(k2).trellis_bytes(), "k2 {k2}: and it is the group's own figure");
        // the record's own offsets, untouched by the geometry
        assert_eq!((slot.trellis, slot.suh, slot.svh), (0, 8, 12));
    }
    // `slot_trellis_bytes` is the one arithmetic the slot and its test share
    assert_eq!(slot_trellis_bytes(5_120, 2_304, 5), (5_120 / 16) * (2_304 / 16) * 40 * 2);
    // and a bias is refused rather than skipped (the slot would decode past it)
    let mut with_bias = g(5);
    with_bias.bias = true;
    assert!(Exl3Slot::of(&with_bias, [0, 4, 8, 12]).is_err(), "a biased expert has no slot layout");
}

// ------------------------------------------------------------------------------ the engram row record, read directly
//
// An engram table's row is a pack-format record: `cols` fp8 weights then `cols / 32` E8M0 group scales, stored at an
// arbitrary offset inside a shard. The boot maps the shard and reads rows through the mapping; a prefill chunk with a
// pending gather reads the same records through `O_DIRECT`/`F_NOCACHE` handles into a page-aligned bounce buffer, so the
// bytes are the same bytes and no page is dragged into the page cache. These tests pin the second reader against the
// first, byte for byte, on the shapes the alignment rounding exists for: a tensor that starts inside a page, a row whose
// 264-byte window crosses a page boundary, and the file's last row, where an aligned read would run past EOF.

/// A shard holding one engram table at a deliberately unaligned tensor offset, as a real safetensors shard does.
struct EngramShard {
    dir: std::path::PathBuf,
    table_rows: usize,
    /// The offset of the table's first row and of its first scale, in the shard file.
    embed_off: u64,
    scale_off: u64,
}

impl EngramShard {
    fn new(tag: &str, rows: usize) -> Self {
        let dir = std::env::temp_dir().join(format!("rexl3-dsv41-record-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let embed_off = 100u64;
        let scale_off = embed_off + (rows * 256) as u64 + 24;
        let len = scale_off as usize + rows * 8;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut body = vec![0u8; len];
        for (i, b) in body.iter_mut().enumerate() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let raw = (state >> 33) as u8;
            // the scale bytes must be legal E8M0 (0xFF is a NaN); the fp8 payload is any bit pattern
            *b = if (i as u64) >= scale_off { (raw % 0xF0).max(1) } else { raw };
        }
        std::fs::write(dir.join("shard.bin"), &body).unwrap();
        Self { dir, table_rows: rows, embed_off, scale_off }
    }

    fn table(&self) -> gb_model::families::deepseek_v41::engram::MmapTable {
        use gb_model::families::deepseek_v41::engram::{Loc, MmapTable};
        use gb_model::families::deepseek_v41::weights::{Dtype, MmapTable as TableDesc, Tensor};
        let path = self.dir.join("shard.bin");
        let rows = self.table_rows;
        let desc = TableDesc {
            layer: 1,
            rows,
            embed: Tensor::new(String::from("layers.1.engram.embed.weight"), Dtype::Fp8, vec![rows, 256]),
            scale: Tensor::new(String::from("layers.1.engram.embed.scale"), Dtype::E8m0, vec![rows, 8]),
        };
        let embed = Loc { path: path.clone(), offset: self.embed_off };
        let scale = Loc { path, offset: self.scale_off };
        MmapTable::open(&embed, &scale, &desc).expect("the fixture is the table's own geometry")
    }
}

impl Drop for EngramShard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn the_direct_reader_returns_the_mapped_row_record_byte_for_byte() {
    use gb_model::families::deepseek_v41::engram::{MmapTable, ShardReader};

    let shard = EngramShard::new("rows", 512);
    let table = shard.table();
    let reader = ShardReader::open(&table).expect("both shards open");
    eprintln!("direct reads on this platform: uncached={}", reader.uncached());

    let per = MmapTable::ROW_BYTES;
    let mut got = vec![0u8; per];
    for idx in 0..shard.table_rows {
        reader.read_row_bytes(idx, &mut got).expect("a row inside the tensor reads");
        let (e, k) = table.row(idx);
        let mut want = vec![0u8; per];
        want[..256].copy_from_slice(e);
        want[256..].copy_from_slice(k);
        assert!(got == want, "row {idx} of {} differs between the two readers", shard.table_rows);
    }
}

#[test]
fn a_row_window_that_crosses_a_page_boundary_reads_back_identically() {
    use gb_model::families::deepseek_v41::engram::{MmapTable, ShardReader, IO_BLOCK};

    let shard = EngramShard::new("page", 512);
    let table = shard.table();
    let reader = ShardReader::open(&table).unwrap();
    let per = MmapTable::ROW_BYTES;
    // the embed tensor starts `embed_off` bytes into page 0, so the first row whose 264-byte window leaves that page is
    // the one the bounce buffer's rounding exists for; the last row of the tensor is the one whose aligned read would
    // pass EOF, which must take the plain handle instead
    let first_crossing = ((IO_BLOCK as u64 - shard.embed_off) / 256) as usize + 1;
    let rows = [0usize, first_crossing - 1, first_crossing, first_crossing + 1, 256, shard.table_rows - 1];
    let mut got = vec![0u8; per];
    for idx in rows {
        reader.read_row_bytes(idx, &mut got).expect("row reads");
        let (e, k) = table.row(idx);
        let mut want = vec![0u8; per];
        want[..256].copy_from_slice(e);
        want[256..].copy_from_slice(k);
        assert!(got == want, "row {idx} differs across the page rounding");
        assert!(got[..256].iter().any(|&b| b != 0) || got.iter().all(|&b| b == 0), "row {idx} is not a zeroed placeholder");
    }
    // a row outside the tensor is refused by name, never read past the mapping
    let e = reader.read_row_bytes(shard.table_rows, &mut got).unwrap_err();
    assert!(e.to_string().contains("needs a 264-byte record"), "{e}");
    let e = reader.read_row_bytes(0, &mut [0u8; 16]).unwrap_err();
    assert!(e.to_string().contains("the buffer holds 16"), "{e}");
}
