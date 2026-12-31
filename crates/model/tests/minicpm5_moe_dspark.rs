//! The DSpark draft inside the MiniCPM5-15B-A2.5B engine (M7 of the port plan): the config's pairing with the target,
//! the closed-world inventory of the draft checkpoint, the memory pricing, the taps against the target's own residual
//! stream, the draft's context K/V against a host reference, the block forward against a host reference, drafted ==
//! serial through the engine, the plan against the allocations, and the attention window deep in a context.
//!
//! There is no shipped `dspark.py` oracle for this checkpoint (the HF repo's `auto_map` points at a module it does not
//! contain), so the draft arithmetic is proven two ways: the CUDA composition tests (`crates/cuda/tests/minicpm5_dspark_attn.rs`,
//! bit-exact against host mirrors) and the host references written in this file, which recompute the ingest and the block
//! forward in fp32 from the checkpoint's own tensors and compare with the device readbacks (`read_kv`, `StageDump`).
//!
//! Needs a device for the GPU tests (every one skips with `not run: ...` without it) and:
//!   * `REXL3_MINICPM5_DIR`: path to a target pack (a full-geometry 1-bit synthetic pack suffices for bit-exactness);
//!   * `REXL3_DSPARK5_DIR`: path to the original unquantized BF16 `MiniCPM5-15B-A2.5B-DSpark` draft checkpoint.
//!     Five tests (`the_draft_inventory_is_closed_world`, `the_plan_is_the_allocation_with_the_draft_attached`,
//!     `the_context_kv_is_the_host_reference`, `the_block_forward_matches_a_host_reference` and
//!     `a_deep_block_matches_a_host_reference_over_its_window`) read tensors of the original drafter by name or check its unquantized weight footprint, so they fail when `REXL3_DSPARK5_DIR`
//!     points at an EXL3-quantized drafter; the remaining engine and speculative tests work with either.
//!   * `REXL3_MINICPM5_REAL_DIR`: path to a real quantized target pack (for the `#[ignore]`d acceptance test).
//!
//! ```text
//! flock -s -w 1800 /tmp/rexl3-gpu.lock cargo test --release -p gb-model --test minicpm5_moe_dspark -- --nocapture --test-threads=1
//! ```

use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::{device_available, DevBuf, Stream};
use gb_engine::harness::drafted_equals_serial;
use gb_engine::{Backend, BudgetPolicy, Drafter, Engine, EngineConfig, NoDrafts, Request};
use gb_model::families::minicpm5_moe::backend::MiniCpm5Backend;
use gb_model::families::minicpm5_moe::boot::{boot, BootPlan};
use gb_model::families::minicpm5_moe::config::MiniCpm5MoeConfig;
use gb_model::families::minicpm5_moe::dspark::{
    attn_view, check_pairing, config_problems, graph_attn_window, DSparkConfig, DraftModel, DraftOptions, Head, HeadKind,
    ProposeReq, StageDump, ATTN_WINDOW, BLOCK, HIDDEN, KV_BYTES_PER_TOKEN, MAX_VIEW, RANK,
};
use gb_model::families::minicpm5_moe::engine::{engine_from, round_cost};
use gb_model::families::minicpm5_moe::memory::{self, allocations, draft_pool_bytes, AllocKind};
use gb_model::families::minicpm5_moe::model::MiniCpm5MoeModel;
use gb_model::families::minicpm5_moe::spec::{SlotState, SpecRig};
use gb_model::families::minicpm5_moe::{dspark, inventory};
use gb_model::pack::Pack;
use gb_model::serve::ServeOptions;
use gb_sampling::Sampling;
use gb_sched::{CostModel, ModelMemory};
use std::path::{Path, PathBuf};

fn pack_dir() -> Option<PathBuf> {
    let Some(d) = std::env::var_os("REXL3_MINICPM5_DIR").map(PathBuf::from) else {
        eprintln!("not run: REXL3_MINICPM5_DIR is not set");
        return None;
    };
    if d.join("config.json").exists() {
        Some(d)
    } else {
        eprintln!("not run: no target pack at {}", d.display());
        None
    }
}

fn draft_dir() -> Option<PathBuf> {
    let Some(d) = std::env::var_os("REXL3_DSPARK5_DIR").map(PathBuf::from) else {
        eprintln!("not run: REXL3_DSPARK5_DIR is not set");
        return None;
    };
    if d.join("config.json").exists() {
        Some(d)
    } else {
        eprintln!("not run: no draft checkpoint at {}", d.display());
        None
    }
}

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu() -> Option<std::sync::MutexGuard<'static, ()>> {
    if !device_available() {
        eprintln!("not run: no CUDA device");
        return None;
    }
    Some(GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
}

// --------------------------------------------------------------------------------------------------------------- CPU: the config

#[test]
fn the_shipped_config_parses_and_is_the_spec() {
    let Some(d) = draft_dir() else { return };
    let c = DSparkConfig::from_dir(&d).unwrap();
    assert_eq!(c.architecture, "Qwen3DSparkModel");
    assert_eq!((c.hidden, c.layers, c.heads, c.kv_heads, c.head_dim, c.intermediate), (2048, 5, 32, 2, 128, 8192));
    assert_eq!(c.block_size, 7);
    assert_eq!(c.target_layer_ids, vec![1, 7, 13, 19, 25]);
    assert_eq!(c.num_target_layers, 28);
    assert_eq!(c.mask_token_id, 5);
    assert_eq!((c.vocab, c.draft_vocab), (130560, 130560));
    assert_eq!(c.markov_rank, 256);
    assert!(c.enable_confidence_head && c.confidence_head_with_markov);
    assert_eq!(c.pad_token_id, None, "the checkpoint's pad_token_id is null");
    assert_eq!(c.rope_theta, 5_000_000.0);
    assert_eq!(c.rope_dim, 128, "full-width rotary");
    assert_eq!(config_problems(&c, 130560, 28), Vec::<String>::new());
}

#[test]
fn the_pairing_is_exactly_this_target() {
    let Some(d) = draft_dir() else { return };
    let Some(p) = pack_dir() else { return };
    let dc = DSparkConfig::from_dir(&d).unwrap();
    let tc = MiniCpm5MoeConfig::from_dir(&p).unwrap();
    check_pairing(&dc, &tc).unwrap();
    // a hidden or vocabulary mismatch is a foreign draft, refused by name
    let mut bad = tc.clone();
    bad.hidden = 1024;
    assert!(check_pairing(&dc, &bad).is_err());
    let mut bad = tc.clone();
    bad.vocab = 1000;
    assert!(check_pairing(&dc, &bad).is_err());
    // a tap at or past the target's layers is a mismatch of the pairing, not a runtime surprise
    let mut dbad = dc.clone();
    dbad.target_layer_ids = vec![1, 7, 13, 19, 28];
    assert!(check_pairing(&dbad, &tc).is_err() || !config_problems(&dbad, tc.vocab, tc.layers).is_empty());
}

#[test]
fn the_draft_inventory_is_closed_world() {
    let Some(d) = draft_dir() else { return };
    let dc = DSparkConfig::from_dir(&d).unwrap();
    let pack = Pack::open(&d).unwrap();
    let mut tensors = gb_model::pack_layout::Tensors::new();
    for (name, e) in &pack.ck.plain {
        tensors.insert(name.clone(), (e.dtype.clone(), e.shape.clone()));
    }
    // the real checkpoint: every tensor of the recipe, nothing else — 62 tensors of BF16
    let errs = inventory::check_draft(&dc, &tensors);
    assert_eq!(errs, Vec::<String>::new(), "closed world: {errs:?}");
    assert_eq!(tensors.len(), 62);
    // a missing tensor, a misshapen one and a stray are each named
    let mut missing = tensors.clone();
    missing.remove("layers.3.self_attn.k_proj.weight");
    assert!(inventory::check_draft(&dc, &missing).iter().any(|e| e.contains("layers.3.self_attn.k_proj")));
    let mut bad = tensors.clone();
    bad.insert("layers.0.self_attn.q_proj.weight".into(), ("BF16".into(), vec![2048, 2048]));
    assert!(inventory::check_draft(&dc, &bad).iter().any(|e| e.contains("q_proj")));
    let mut stray = tensors.clone();
    stray.insert("embed_tokens.weight".into(), ("BF16".into(), vec![130560, 2048]));
    assert!(
        inventory::check_draft(&dc, &stray).iter().any(|e| e.contains("embed_tokens")),
        "the embedding is the target's: a draft that ships one is refused"
    );
}

#[test]
fn the_memory_model_prices_the_draft_exactly() {
    let Some(d) = draft_dir() else { return };
    let Some(p) = pack_dir() else { return };
    let dc = DSparkConfig::from_dir(&d).unwrap();
    let tc = MiniCpm5MoeConfig::from_dir(&p).unwrap();
    // 5 layers x K,V x 2 heads x 128 x bf16 = 5,120 bytes of draft KV a token
    assert_eq!(dc.kv_bytes_per_token(), 5120);
    assert_eq!(KV_BYTES_PER_TOKEN, 5120);
    assert_eq!(memory::draft_page_bytes(&dc), 256 * 5120);
    let items = allocations(&tc, Some(&dc));
    let kv = items.iter().find(|i| i.name == "kv_draft").unwrap();
    assert_eq!(kv.bytes, 256 * 5120);
    let overflow = items.iter().find(|i| i.name == "kv_draft_overflow").unwrap();
    assert_eq!((overflow.kind, overflow.bytes), (AllocKind::PerSlot, 256 * 5120));
    assert_eq!(draft_pool_bytes(&tc, &dc, 100, 3), 256 * 5120 * 100 + 256 * 5120 * 3);
    // the memory model: the per-slot draft state is the overflow page, and the KV layout carries the draft's class
    let opts = gb_model::memory::MemoryOptions::serving_defaults();
    let profile = memory::memory_profile_with_draft(&tc, Some(&dc), &opts).unwrap();
    assert_eq!(profile.drafter_state_bytes_per_slot(), 256 * 5120);
    let plain = memory::memory_profile(&tc, &opts).unwrap();
    assert_eq!(plain.drafter_state_bytes_per_slot(), 0);
    assert!(
        profile.kv_bytes_per_token() == plain.kv_bytes_per_token() + 5120,
        "the shared page carries the draft's planes: {} vs {}",
        profile.kv_bytes_per_token(),
        plain.kv_bytes_per_token()
    );
}

#[test]
fn the_block_geometry_is_the_spec() {
    assert_eq!(BLOCK, 7);
    assert_eq!(dspark::VERIFY_ROWS, 8, "the anchor row and the 7 drafts fill the verify window");
    assert_eq!(HIDDEN, 2048);
    assert_eq!(RANK, 256);
    // the tap convention: `target_layer_ids` are 0-based decoder-layer outputs (the residual stream after that layer's
    // feed-forward add, exported by `SpecRig::export` at the layer loop). Cross-checked against MiniCPM-V-4.7's wiring:
    // its ids [3, 11, 19, 27, 35] of 40 layers sit at the same relative spacing (8 apart, ending 4-5 before the last
    // layer) as this checkpoint's [1, 7, 13, 19, 25] of 28 (6 apart, ending 2 before the last), and v4_7's proven
    // `spec.rs` exports `x` after the decoder layer of the same 0-based index. Both configs place the deepest tap two
    // or more layers below the top, consistent with "hidden states the classifier was trained on", and the spacing
    // ratio layer/28 vs layer/40 matches within one layer everywhere.
    assert_eq!(dspark::BLOCK + 1, 8);
}

/// Tokens of a KV page.
const PAGE: usize = 256;

#[test]
fn a_block_sees_the_last_2048_rows_in_whole_pages_and_itself() {
    // page ids unlike their places, so a view that starts or ends at a wrong page cannot look right
    let blocks: Vec<u32> = (0..1025).map(|i| 5000 - 3 * i).collect();
    for p in (0..6000).chain([65_535, 65_536, 141_534, 262_143, 262_144]) {
        let (view, start) = attn_view(&blocks, p);
        // every key from the start of the view to the block's last row is in the page the slot's own list names for it
        for q in (start..p + BLOCK).step_by(PAGE).chain([p + BLOCK - 1]) {
            assert_eq!(view[(q - start) / PAGE], blocks[q / PAGE], "position {q} of a block at {p}");
        }
        assert_eq!(view.len(), (p + BLOCK - start).div_ceil(PAGE), "no page past the block at {p}");
        let context = p - start;
        assert!(context >= p.min(ATTN_WINDOW), "a block at {p} misses rows of its window: it sees {context}");
        assert!(context < ATTN_WINDOW + PAGE && context + BLOCK <= MAX_VIEW, "a block at {p} sees {context} rows");
    }
}

#[test]
fn a_context_that_fits_the_window_is_seen_whole() {
    let blocks: Vec<u32> = (0..32).collect();
    for p in 0..ATTN_WINDOW + PAGE {
        assert_eq!(attn_view(&blocks, p).1, 0, "position {p}");
    }
    assert_eq!(attn_view(&blocks, ATTN_WINDOW + PAGE).1, PAGE);
}

#[test]
fn a_block_at_any_depth_replays_one_of_four_graphs() {
    let blocks: Vec<u32> = (0..1025).collect();
    let mut windows: Vec<usize> =
        (0..=262_144).map(|p| graph_attn_window(p + BLOCK - attn_view(&blocks, p).1, MAX_VIEW)).collect();
    windows.sort_unstable();
    windows.dedup();
    assert_eq!(windows, [512, 1024, 2048, MAX_VIEW]);
}

// ------------------------------------------------------------------------------------------------------- the rig (GPU from here)

struct Rig {
    backend: MiniCpm5Backend,
    plan: BootPlan,
    cfg: MiniCpm5MoeConfig,
    _gpu_lock: std::sync::MutexGuard<'static, ()>,
}

fn serve_options(dir: &Path, draft: Option<&Path>, slots: usize, max_ctx: usize) -> ServeOptions {
    let mut o = ServeOptions::new(dir.to_path_buf());
    o.slots = slots;
    o.slots_auto = false;
    o.allow_unvalidated_pack = true;
    o.max_model_len = max_ctx;
    o.kv_tokens = Some(slots * max_ctx);
    o.prefill_chunk = 512;
    o.floor_bytes = 0;
    o.draft_dir = draft.map(Path::to_path_buf);
    o
}

/// Boot the synth pack with the draft attached and build the engine: the boot's and the engine builder's own
/// plan == allocation comparisons run inside (a disagreement is a failed boot, not a shrug), and the rig keeps the
/// pieces the tests inspect.
fn rig(with_draft: bool, slots: usize, max_ctx: usize) -> Option<Rig> {
    let _gpu_lock = gpu()?;
    let dir = pack_dir()?;
    let ddir = if with_draft { Some(draft_dir()?) } else { None };
    let cfg = MiniCpm5MoeConfig::from_dir(&dir).unwrap();
    let o = serve_options(&dir, ddir.as_deref(), slots, max_ctx);
    let t = std::time::Instant::now();
    let loaded = boot(&o).unwrap_or_else(|e| panic!("boot: {e}"));
    let plan = loaded.plan.clone();
    let engine = engine_from(loaded, &o).unwrap_or_else(|e| panic!("engine: {e}"));
    eprintln!(
        "rig: {} slots, {} pages, context {}, draft {} in {:.1} s",
        plan.slots,
        plan.kv_pages,
        plan.max_context,
        with_draft,
        t.elapsed().as_secs_f64()
    );
    Some(Rig { backend: engine.backend, plan, cfg, _gpu_lock })
}

fn with_model<R>(r: &mut Rig, f: impl FnOnce(&mut MiniCpm5MoeModel) -> R) -> R {
    f(&mut r.backend.m)
}

// ------------------------------------------------------------------------------------------------------ plan == allocation

#[test]
fn the_plan_is_the_allocation_with_the_draft_attached() {
    let Some(r) = rig(true, 2, 4096) else { return };
    // reaching here at all is the first proof: `boot` compares the model scratch field by field with the allocator mirror
    // and the KV pool with the plan, and `engine_from` compares the draft's pool bytes, its weights against the shard files,
    // and the working set (model scratch plus the draft's scratch, taps and rings) against the engine reserve. What remains
    // for the test is the arithmetic of the items themselves.
    let items = allocations(&r.cfg, r.plan.draft.as_ref().map(|d| &d.cfg));
    let pool_items: u64 = items.iter().filter(|i| i.kind == AllocKind::PerPage).map(|i| i.bytes).sum();
    let pages = r.plan.kv_pages as u64;
    // the target and the draft share each page of the pool: target 7,340,032 B + draft 1,310,720 B a page
    assert_eq!(pool_items, 7_340_032 + 256 * 5120);
    with_spec_peek(&r, |sp| {
        let b = sp.bytes();
        assert_eq!(b.pool, draft_pool_bytes(&r.cfg, &r.plan.draft.as_ref().unwrap().cfg, r.plan.kv_pages, r.plan.slots));
        assert_eq!(b.pool, (256 * 5120) * (pages + r.plan.slots as u64));
        // the draft's 0.86 GB of weights are on the device (fp16 dense conversions, never more than the file)
        assert!(b.weights > 800 << 20 && b.weights < 900 << 20, "{} bytes of draft weights", b.weights);
        assert!(b.engine_reserve() > 0);
    });
    // the reserve covers the model scratch and the draft's rig together (the engine builder refused otherwise)
    let model_total = r.backend.m.bytes().total();
    assert!(model_total + with_spec_peek(&r, |sp| sp.bytes().engine_reserve()) <= r.plan.engine_reserve_bytes + 1);
}

fn with_spec_peek<R>(r: &Rig, f: impl FnOnce(&SpecRig) -> R) -> R {
    f(r.backend.m.spec().expect("a draft is attached"))
}

// ----------------------------------------------------------------------------------------------------------- taps and context

/// A deterministic pseudo-random token stream (no quality meaning at 1-bit weights; the ids must only be in range).
fn noise_tokens(seed: u64, n: usize, vocab: usize) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % vocab as u64) as u32
        })
        .collect()
}

#[test]
fn the_taps_are_the_targets_own_residual_stream() {
    let Some(mut r) = rig(true, 1, 4096) else { return };
    let vocab = r.cfg.vocab;
    let prompt = noise_tokens(7, 300, vocab);
    with_model(&mut r, |m| {
        m.release(0);
        m.set_capture(true);
        m.prefill_chunk(0, 0, &prompt, prompt.len(), gb_model::forward::HeadMode::None).unwrap();
        m.set_capture(false);
        let captured = m.take_captured();
        assert_eq!(captured.len(), 28, "one capture a layer");
        let sp = m.spec().unwrap();
        let taps = sp.tap_buffer();
        // the tap rows of layer l sit in column ti of the row's taps: compare bf16 bits exactly — the copy is a copy
        let rows = prompt.len();
        let mut buf = vec![0u16; rows * 5 * HIDDEN];
        taps.download_range(0, &mut buf).unwrap();
        for (ti, &layer) in sp.cfg.target_layer_ids.iter().enumerate() {
            let want = &captured[layer];
            let mut mismatches = 0;
            for row in 0..rows {
                for col in 0..HIDDEN {
                    if buf[row * 5 * HIDDEN + ti * HIDDEN + col] != want[row * HIDDEN + col] {
                        mismatches += 1;
                    }
                }
            }
            assert_eq!(mismatches, 0, "tap {ti} (layer {layer}): the export is the residual stream bit for bit");
        }
        m.release(0);
    });
}

/// The host reference of the ingest and the block forward, in fp32 from the checkpoint's BF16 tensors. Device arithmetic is
/// fp16 storage with fp32 accumulate; the references bound it, they do not reproduce it bit for bit.
mod host {
    pub fn bf16(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    /// `y = x . W^T` with `w` the checkpoint's `[n, k]` row-major table (fp32 accumulation).
    pub fn linear(x: &[f32], w: &[f32], k: usize, n: usize) -> Vec<f32> {
        let rows = x.len() / k;
        let mut y = vec![0f32; rows * n];
        for r in 0..rows {
            for j in 0..n {
                let mut acc = 0f64;
                for i in 0..k {
                    acc += x[r * k + i] as f64 * w[j * k + i] as f64;
                }
                y[r * n + j] = acc as f32;
            }
        }
        y
    }

    pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let d = w.len();
        let mut out = vec![0f32; x.len()];
        for row in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            let ms = row.0.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for (o, (&v, &g)) in row.1.iter_mut().zip(row.0.iter().zip(w)) {
                *o = v * inv * g;
            }
        }
        out
    }

    /// The per-head RMS norm of q/k (`q_norm`/`k_norm` are per-head, width head_dim) then the rotate-half rope at full width.
    pub fn rope(x: &[f32], heads: usize, head_dim: usize, pos: &[i32], theta: f64) -> Vec<f32> {
        let rows = pos.len();
        let mut out = x.to_vec();
        for r in 0..rows {
            for h in 0..heads {
                for i in 0..head_dim / 2 {
                    let freq = theta.powf(-2.0 * i as f64 / head_dim as f64);
                    let ang = pos[r] as f64 * freq;
                    let (c, s) = (ang.cos() as f32, ang.sin() as f32);
                    let a = x[r * heads * head_dim + h * head_dim + i];
                    let b = x[r * heads * head_dim + h * head_dim + i + head_dim / 2];
                    out[r * heads * head_dim + h * head_dim + i] = a * c - b * s;
                    out[r * heads * head_dim + h * head_dim + i + head_dim / 2] = a * s + b * c;
                }
            }
        }
        out
    }
}

/// Resolve the shard filename holding `tensor` inside `dir`: looks up `weight_map[tensor]` in
/// `model.safetensors.index.json` when present, otherwise falls back to `model.safetensors`.
fn tensor_shard(dir: &Path, tensor: &str) -> String {
    let index = dir.join("model.safetensors.index.json");
    if index.exists() {
        let text = std::fs::read_to_string(&index).unwrap_or_else(|e| panic!("read {}: {e}", index.display()));
        let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", index.display()));
        if let Some(file) = v.get("weight_map").and_then(|m| m.get(tensor)).and_then(|s| s.as_str()) {
            return file.to_string();
        }
        if !dir.join("model.safetensors").exists() {
            panic!("{} has no weight_map entry for {tensor}", index.display());
        }
    }
    "model.safetensors".to_string()
}

/// Read a tensor of the draft checkpoint as fp32 (bf16 bits, little endian). `name` is the checkpoint name.
fn draft_tensor(dir: &Path, name: &str) -> (Vec<f32>, Vec<usize>) {
    use std::io::{Read, Seek, SeekFrom};
    let shard = tensor_shard(dir, name);
    let mut f = std::fs::File::open(dir.join(&shard)).unwrap();
    let mut n8 = [0u8; 8];
    f.read_exact(&mut n8).unwrap();
    let hlen = u64::from_le_bytes(n8) as usize;
    let mut hbuf = vec![0u8; hlen];
    f.read_exact(&mut hbuf).unwrap();
    let hdr: serde_json::Value = serde_json::from_slice(&hbuf).unwrap();
    let e = &hdr[name];
    let shape: Vec<usize> = e["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    assert_eq!(e["dtype"].as_str().unwrap(), "BF16", "{name}");
    let [b0, b1] = [e["data_offsets"][0].as_u64().unwrap(), e["data_offsets"][1].as_u64().unwrap()];
    let mut raw = vec![0u8; (b1 - b0) as usize];
    f.seek(SeekFrom::Start(8 + hlen as u64 + b0)).unwrap();
    f.read_exact(&mut raw).unwrap();
    let v = raw.chunks_exact(2).map(|c| host::bf16(u16::from_le_bytes([c[0], c[1]]))).collect();
    (v, shape)
}

#[test]
fn the_context_kv_is_the_host_reference() {
    let Some(mut r) = rig(true, 1, 4096) else { return };
    let dir = draft_dir().unwrap();
    // a short synthetic context through the real ingest path: prefill the target so the taps hold real rows, absorb,
    // then read the draft's pages back and compare with the host pipeline over the same taps
    let vocab = r.cfg.vocab;
    let prompt = noise_tokens(11, 40, vocab);
    with_model(&mut r, |m| {
        m.release(0);
        m.prefill_chunk(0, 0, &prompt, prompt.len(), gb_model::forward::HeadMode::None).unwrap();
        // the ingest has run inside after_prefill; the draft's committed length is the prompt's
        let sp = m.spec_mut().unwrap();
        assert_eq!(sp.book.committed(0), Some(prompt.len()));
        assert_eq!(sp.draft.len(0), prompt.len());
        // the tap rows of position 0, host side: fc(concat taps) -> hidden_norm -> per-layer k/v with rope
        let mut tapbuf = vec![0u16; 5 * HIDDEN];
        sp.tap_buffer().download_range(0, &mut tapbuf).unwrap();
        let taps: Vec<f32> = tapbuf.iter().map(|&b| host::bf16(b)).collect();
        let (fc_w, fc_shape) = draft_tensor(&dir, "fc.weight");
        assert_eq!(fc_shape, vec![HIDDEN, 5 * HIDDEN]);
        let mut ctx = host::linear(&taps, &fc_w, 5 * HIDDEN, HIDDEN);
        let (hn, _) = draft_tensor(&dir, "hidden_norm.weight");
        ctx = host::rmsnorm(&ctx, &hn, 1e-6);
        for l in 0..5 {
            let (kw, _) = draft_tensor(&dir, &format!("layers.{l}.self_attn.k_proj.weight"));
            let (vw, _) = draft_tensor(&dir, &format!("layers.{l}.self_attn.v_proj.weight"));
            let (kn, _) = draft_tensor(&dir, &format!("layers.{l}.self_attn.k_norm.weight"));
            let kdim = 2 * 128;
            let kproj = host::linear(&ctx, &kw, HIDDEN, kdim);
            let vproj = host::linear(&ctx, &vw, HIDDEN, kdim);
            // per-head rms norm then rope at position 0 (angle zero: rope is the identity at position 0)
            let mut knormed = vec![0f32; kdim];
            for h in 0..2 {
                let seg = &kproj[h * 128..(h + 1) * 128];
                let ms = seg.iter().map(|v| v * v).sum::<f32>() / 128.0;
                let inv = 1.0 / (ms + 1e-6).sqrt();
                for i in 0..128 {
                    knormed[h * 128 + i] = seg[i] * inv * kn[i];
                }
            }
            let (kk, vv) = sp.draft.read_kv(0, l, 0, 1).unwrap();
            let dev_k: Vec<f32> = kk.iter().map(|&b| host::bf16(b)).collect();
            let dev_v: Vec<f32> = vv.iter().map(|&b| host::bf16(b)).collect();
            let err = |a: &[f32], b: &[f32]| {
                let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
                let den: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
                num / den.max(1e-9)
            };
            // fp16/bf16 storage against the fp32 reference: a few ulps of the wider format, never a pipeline mistake
            assert!(err(&dev_k, &knormed) < 2e-2, "layer {l} K rel err {}", err(&dev_k, &knormed));
            assert!(err(&dev_v, &vproj) < 2e-2, "layer {l} V rel err {}", err(&dev_v, &vproj));
        }
        m.release(0);
    });
}

// -------------------------------------------------------------------------------------------------- the engine harness rig

use gb_engine::{ImageSpan, PrefillStep, Proposal, ProposeRequest, RowOutput, RowRequest};
use gb_model::families::minicpm5_moe::model::WINDOW_ROWS;
use gb_sched::{MemoryProfile, RoundCost, StepCost};
use std::cell::RefCell;
use std::rc::Rc;

/// One backend shared by the engines and harness calls of a test (booting the pack is the cost; every call starts from released slots).
#[derive(Clone)]
struct Shared(Rc<RefCell<MiniCpm5Backend>>);

impl Backend for Shared {
    gb_engine::plain_hooks!(set_prefill_row_limit, step_budget, graph_counters, prefix_store, prefix_free_pages, full_row);
    fn vocab_size(&self) -> usize {
        self.0.borrow().vocab_size()
    }
    fn take_error(&mut self) -> Option<gb_engine::BackendError> {
        self.0.borrow_mut().take_error()
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.0.borrow_mut().prefill(slot, start, tokens, candidates)
    }
    fn prefill_piece(&mut self, slot: usize, start: u64, tokens: &[u32], total: usize, candidates: usize) -> RowOutput {
        self.0.borrow_mut().prefill_piece(slot, start, tokens, total, candidates)
    }
    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        self.0.borrow_mut().prefill_slice(slot, prompt, images, done, candidates)
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.0.borrow_mut().step(reqs, candidates)
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.0.borrow_mut().commit(slot, keep)
    }
    fn release(&mut self, slot: usize) {
        self.0.borrow_mut().release(slot)
    }
    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        self.0.borrow_mut().propose_batch_scored(reqs)
    }
}

struct ERig {
    backend: Rc<RefCell<MiniCpm5Backend>>,
    plan: BootPlan,
    profile: MemoryProfile,
    cfg: MiniCpm5MoeConfig,
    slots: usize,
    max_ctx: usize,
    parked: RefCell<Option<SpecRig>>,
    _gpu_lock: std::sync::MutexGuard<'static, ()>,
}

impl ERig {
    fn load(slots: usize, max_ctx: usize, with_draft: bool) -> Option<ERig> {
        let _gpu_lock = gpu()?;
        let dir = pack_dir()?;
        let ddir = if with_draft {
            let d = draft_dir()?;
            Some(d)
        } else {
            None
        };
        let cfg = MiniCpm5MoeConfig::from_dir(&dir).unwrap();
        let o = serve_options(&dir, ddir.as_deref(), slots, max_ctx);
        let t = std::time::Instant::now();
        let loaded = boot(&o).unwrap_or_else(|e| panic!("boot: {e}"));
        let plan = loaded.plan.clone();
        let profile = plan.profile.clone();
        let engine = engine_from(loaded, &o).unwrap_or_else(|e| panic!("engine: {e}"));
        eprintln!(
            "erig: {} slots, {} pages, context {}, draft {} in {:.1} s",
            plan.slots,
            plan.kv_pages,
            plan.max_context,
            with_draft,
            t.elapsed().as_secs_f64()
        );
        Some(ERig {
            backend: Rc::new(RefCell::new(engine.backend)),
            plan,
            profile,
            cfg,
            slots,
            max_ctx,
            parked: RefCell::new(None),
            _gpu_lock,
        })
    }

    fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    fn shared(&self) -> Shared {
        let mut b = self.backend.borrow_mut();
        for s in 0..self.slots {
            b.release(s);
        }
        let _ = b.take_error();
        drop(b);
        Shared(self.backend.clone())
    }

    fn with_model<R>(&self, f: impl FnOnce(&mut MiniCpm5MoeModel) -> R) -> R {
        f(&mut self.backend.borrow_mut().m)
    }

    fn with_spec<R>(&self, f: impl FnOnce(&mut SpecRig) -> R) -> R {
        self.with_model(|m| f(m.spec_mut().expect("a draft is attached")))
    }

    fn detach(&self) {
        let rig = self.with_model(|m| m.detach_spec()).unwrap();
        *self.parked.borrow_mut() = rig;
    }

    fn attach(&self) {
        let rig = self.parked.borrow_mut().take().expect("a detached draft");
        self.with_model(|m| m.attach_spec(rig)).unwrap();
    }

    /// An engine on the shared backend. `drafting` off is the serial reference; `flat` makes every verify row free so the
    /// budget never trims a window (full windows: what the acceptance counters need).
    fn engine(&self, drafting: bool, flat: bool) -> Engine<Shared> {
        let mm = ModelMemory::from_profile(&self.profile, 0, 0);
        let admission = self.plan.memory.admission(mm, self.slots, self.max_ctx).unwrap();
        let make: Box<dyn Fn() -> Box<dyn Drafter>> = Box::new(|| Box::new(NoDrafts));
        let rc = if flat { flat_cost() } else { round_cost() };
        Engine::new(
            self.shared(),
            admission,
            EngineConfig {
                max_rows: WINDOW_ROWS,
                max_drafts: BLOCK,
                cost: CostModel::from_table(gb_model::families::minicpm5_moe::engine::STEP_MS.to_vec()),
                drafting,
            },
            make,
        )
        .with_budget(BudgetPolicy::Scored, rc)
    }
}

fn flat_cost() -> RoundCost {
    RoundCost {
        verify: StepCost::rows_only(CostModel::from_table(vec![(1, 1.0), (64, 1.0)])),
        tree_verify: None,
        draft: None,
        kv_ms_per_token: 0.0,
        kv_pass_ms_per_token: 0.0,
        fixed_ms: 0.0,
    }
}

fn request(prompt: Vec<u32>, sampling: Sampling, max_new: usize, draft: bool) -> Request {
    Request { prompt, sampling, max_new, stop: vec![], draft, images: vec![], cache: false }
}

fn greedy() -> Sampling {
    Sampling { seed: 0, temperature: 0.0, top_k: 20, top_p: 1.0, min_p: 0.0 }
}

fn sampled(seed: u64) -> Sampling {
    Sampling { seed, temperature: 0.8, top_k: 20, top_p: 0.95, min_p: 0.0 }
}

// ----------------------------------------------------------------------------------------------------- drafted == serial

#[test]
fn drafted_equals_serial_greedy_one_stream() {
    let Some(r) = ERig::load(2, 4096, true) else { return };
    let v = r.vocab();
    let reqs = vec![request(noise_tokens(3, 180, v), greedy(), 40, true)];
    let rep = drafted_equals_serial(&|d| r.engine(d, false), &reqs).unwrap_or_else(|e| panic!("drafted == serial: {e}"));
    eprintln!("one stream: {} tokens, {} rounds, {} drafted, {} accepted", rep.tokens, rep.rounds, rep.drafted, rep.accepted);
    let d = r.with_spec(|sp| sp.counters.proposed);
    assert!(d > 0, "the draft actually proposed (the comparison would mean nothing otherwise)");
}

#[test]
fn drafted_equals_serial_greedy_several_streams() {
    let Some(r) = ERig::load(4, 4096, true) else { return };
    let v = r.vocab();
    let reqs: Vec<Request> = (0..4).map(|i| request(noise_tokens(17 + i as u64, 120 + 30 * i, v), greedy(), 48, true)).collect();
    let rep = drafted_equals_serial(&|d| r.engine(d, false), &reqs).unwrap_or_else(|e| panic!("drafted == serial: {e}"));
    eprintln!("four streams: {} tokens, {} rounds, {} drafted, {} accepted", rep.tokens, rep.rounds, rep.drafted, rep.accepted);
    let (rounds, proposed) = r.with_spec(|sp| (sp.counters.rounds, sp.counters.proposed));
    assert!(rounds > 0 && proposed > 0, "the draft ran: {rounds} rounds, {proposed} tokens proposed");
}

#[test]
fn drafted_equals_serial_sampled() {
    let Some(r) = ERig::load(3, 4096, true) else { return };
    let v = r.vocab();
    let s = sampled;
    let reqs: Vec<Request> = (0..3).map(|i| request(noise_tokens(41 + i as u64, 100, v), s(1000 + i as u64), 40, true)).collect();
    let rep = drafted_equals_serial(&|d| r.engine(d, false), &reqs).unwrap_or_else(|e| panic!("drafted == serial sampled: {e}"));
    eprintln!("sampled: {} tokens, {} rounds, {} accepted", rep.tokens, rep.rounds, rep.accepted);
}

#[test]
fn drafted_equals_serial_with_plain_slots_beside() {
    let Some(r) = ERig::load(4, 4096, true) else { return };
    let v = r.vocab();
    // slots 0 and 2 draft, 1 and 3 decode plainly: the plain rows are the reference implementation's rows and must not
    // notice the drafting beside them
    let reqs: Vec<Request> = (0..4).map(|i| request(noise_tokens(71 + i as u64, 90, v), greedy(), 32, i % 2 == 0)).collect();
    let rep = drafted_equals_serial(&|d| r.engine(d, false), &reqs).unwrap_or_else(|e| panic!("mixed: {e}"));
    eprintln!("mixed: {} tokens, {} rounds, {} accepted", rep.tokens, rep.rounds, rep.accepted);
}

// -------------------------------------------------------------------------------------------- the target's bits are the target's

#[test]
fn the_bits_of_the_target_do_not_depend_on_the_draft() {
    let Some(r) = ERig::load(2, 4096, true) else { return };
    let v = r.vocab();
    let prompt = noise_tokens(5, 150, v);
    // attached: a serial decode with the draft attached but unused (drafting off, plain rows)
    let attached = {
        let mut e = r.engine(false, false);
        run_one(&mut e, request(prompt.clone(), greedy(), 24, false))
    };
    // detached: the same bytes of the same prompt with no draft in the model at all
    r.detach();
    let detached = {
        let mut e = r.engine(false, false);
        run_one(&mut e, request(prompt.clone(), greedy(), 24, false))
    };
    r.attach();
    assert_eq!(attached, detached, "the target's token stream is bit-identical with the draft attached and detached");
}

#[test]
fn a_prefill_on_another_slot_does_not_corrupt_a_committed_slots_draft_kv() {
    use gb_model::families::minicpm5_moe::spec::SpecAsk;
    use gb_model::rows::RowBatch;

    let Some(mut r) = rig(true, 2, 4096) else { return };
    let v = r.cfg.vocab;
    let prompt_a = noise_tokens(31, 40, v);
    let win_tokens = noise_tokens(32, 4, v);
    let prompt_b = noise_tokens(97, 48, v);
    let keep = 3usize;
    let total_a = prompt_a.len() + keep;
    let mut seq_a = prompt_a.clone();
    seq_a.extend_from_slice(&win_tokens[..keep]);
    seq_a.push(win_tokens[keep]);
    let win_a =
        RowBatch::from_requests(&[RowRequest { slot: 0, first_position: prompt_a.len() as u64, tokens: win_tokens.clone() }]);
    let samp = greedy();

    let run = |r: &mut Rig, interleave_b: bool| -> Vec<(Vec<u16>, Vec<u16>)> {
        with_model(r, |m| {
            m.release(0);
            m.release(1);
            m.prefill_chunk(0, 0, &prompt_a, prompt_a.len(), gb_model::forward::HeadMode::None).unwrap();
            m.window_candidates(&win_a, 16).unwrap();
            m.commit(0, prompt_a.len(), keep).unwrap();
            if interleave_b {
                // Slot B prefills immediately after slot A's commit, before any flush or propose_round.
                m.prefill_chunk(1, 0, &prompt_b, prompt_b.len(), gb_model::forward::HeadMode::None).unwrap();
            }
            let asks = [SpecAsk { slot: 0, tokens: &seq_a, sampling: &samp, max: BLOCK }];
            let props = m.propose_round(&asks).unwrap();
            assert!(props[0].is_some(), "slot 0 must stay live and draft");
            let sp = m.spec().unwrap();
            assert_eq!(sp.draft.len(0), total_a);
            let kv: Vec<_> = (0..sp.cfg.layers).map(|l| sp.draft.read_kv(0, l, 0, total_a).unwrap()).collect();
            m.release(0);
            m.release(1);
            kv
        })
    };

    let kv_alone = run(&mut r, false);
    let kv_with_b = run(&mut r, true);
    assert_eq!(kv_alone.len(), kv_with_b.len());
    for (l, ((ka, va), (kb, vb))) in kv_alone.iter().zip(kv_with_b.iter()).enumerate() {
        assert_eq!(kb, ka, "draft layer {l} K for slot A changed when slot B prefilled before flush");
        assert_eq!(vb, va, "draft layer {l} V for slot A changed when slot B prefilled before flush");
    }
}

fn run_one(e: &mut Engine<Shared>, req: Request) -> Vec<u32> {
    e.submit(req).unwrap_or_else(|e| panic!("submit: {e}"));
    e.run().unwrap_or_else(|e| panic!("run: {e}"));
    let mut outs = e.take_outputs();
    assert_eq!(outs.len(), 1, "one request, one output");
    outs.remove(0).tokens
}

// ------------------------------------------------------------------------------------------------------------- failure isolation

#[test]
fn a_draft_fault_loses_its_slot_and_the_target_is_unharmed() {
    let Some(r) = ERig::load(2, 4096, true) else { return };
    let v = r.vocab();
    let prompt = noise_tokens(9, 100, v);
    // prefill the slot, then arm the injector: the next absorb or propose of slot 0 fails
    let with_fault = r.with_model(|m| {
        m.release(0);
        m.prefill_chunk(0, 0, &prompt, prompt.len(), gb_model::forward::HeadMode::None).unwrap();
        let len_before = m.spec().unwrap().draft.len(0);
        assert_eq!(len_before, prompt.len());
        m.spec_mut().unwrap().inject.fail_slot = Some(0);
        len_before
    });
    assert!(with_fault > 0);
    // a decode round: the draft refuses, the slot is lost, the target's rows are exactly the serial rows
    let mut e = r.engine(true, false);
    let got = run_one(&mut e, request(prompt.clone(), greedy(), 16, true));
    let mut es = r.engine(false, false);
    let want = run_one(&mut es, request(prompt.clone(), greedy(), 16, false));
    assert_eq!(got, want, "a lost draft never changes the target's bytes");
    let (lost, live) = r.with_spec(|sp| (sp.counters.lost_slots, matches!(sp.book.state(0), SlotState::Live { .. })));
    assert!(lost > 0 || !live, "the fault was noticed (lost_slots {lost}, slot live {live})");
    m_release_all(&r);
}

fn m_release_all(r: &ERig) {
    let mut b = r.backend.borrow_mut();
    for s in 0..r.slots {
        b.release(s);
    }
}

// --------------------------------------------------------------------------------- the block forward against a host reference

/// One row of a bf16 safetensors table as fp32 (`table[row]`, row-major `[rows, cols]`).
fn st_row(dir: &Path, file: &str, tensor: &str, row: usize) -> Vec<f32> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(dir.join(file)).unwrap();
    let mut n8 = [0u8; 8];
    f.read_exact(&mut n8).unwrap();
    let hlen = u64::from_le_bytes(n8) as usize;
    let mut hbuf = vec![0u8; hlen];
    f.read_exact(&mut hbuf).unwrap();
    let hdr: serde_json::Value = serde_json::from_slice(&hbuf).unwrap();
    let e = &hdr[tensor];
    let shape: Vec<usize> = e["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    assert_eq!(shape.len(), 2, "{tensor} is a table");
    assert_eq!(e["dtype"].as_str().unwrap(), "BF16", "{tensor}");
    let cols = shape[1];
    assert!(row < shape[0], "{tensor} row {row} of {}", shape[0]);
    let b0 = e["data_offsets"][0].as_u64().unwrap();
    let mut raw = vec![0u8; cols * 2];
    f.seek(SeekFrom::Start(8 + hlen as u64 + b0 + (row * cols * 2) as u64)).unwrap();
    f.read_exact(&mut raw).unwrap();
    raw.chunks_exact(2).map(|c| host::bf16(u16::from_le_bytes([c[0], c[1]]))).collect()
}

/// The draft transformer over the 7-row block, in fp32 on the host, with the device's own context K/V (read back after
/// the ingest — whose correctness `the_context_kv_is_the_host_reference` proves apart). Returns the residual stream
/// after each layer and the final norm's rows, `[rows][2048]`.
#[allow(clippy::too_many_arguments)]
fn host_block_forward(
    dir: &Path,
    x0: &[Vec<f32>],
    positions: &[i32],
    ctx_k: &[Vec<Vec<f32>>],
    ctx_v: &[Vec<Vec<f32>>],
) -> (Vec<Vec<Vec<f32>>>, Vec<Vec<f32>>) {
    let rows = x0.len();
    let eps = 1e-6f32;
    let theta = 5e6f64;
    let mut x: Vec<Vec<f32>> = x0.to_vec();
    let (l0n, _) = draft_tensor(dir, "layers.0.input_layernorm.weight");
    let flat = |xx: &[Vec<f32>]| -> Vec<f32> { xx.iter().flatten().copied().collect() };
    let unflat = |v: &[f32], rows: usize| -> Vec<Vec<f32>> { v.chunks_exact(HIDDEN).take(rows).map(|c| c.to_vec()).collect() };
    let mut layer_xs: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut h = unflat(&host::rmsnorm(&flat(&x), &l0n, eps), rows);
    for l in 0..5 {
        let pre = format!("layers.{l}.self_attn");
        let (qw, qsh) = draft_tensor(dir, &format!("{pre}.q_proj.weight"));
        let (kw, _) = draft_tensor(dir, &format!("{pre}.k_proj.weight"));
        let (vw, _) = draft_tensor(dir, &format!("{pre}.v_proj.weight"));
        let (ow, _) = draft_tensor(dir, &format!("{pre}.o_proj.weight"));
        let (qn, _) = draft_tensor(dir, &format!("{pre}.q_norm.weight"));
        let (kn, _) = draft_tensor(dir, &format!("{pre}.k_norm.weight"));
        assert_eq!(qsh, vec![4096, HIDDEN]);
        let xf = flat(&x);
        let _ = xf;
        let hf = flat(&h);
        // projections, all rows at once
        let q = host::linear(&hf, &qw, HIDDEN, 4096);
        let k = host::linear(&hf, &kw, HIDDEN, 256);
        let v = host::linear(&hf, &vw, HIDDEN, 256);
        // per-head norm + rope at the row's true position
        let per_head_norm = |y: &[f32], heads: usize, w: &[f32]| -> Vec<f32> {
            let mut out = vec![0f32; y.len()];
            for (r, row) in y.chunks_exact(heads * 128).enumerate() {
                let _ = r;
                for hd in 0..heads {
                    let seg = &row[hd * 128..(hd + 1) * 128];
                    let ms = seg.iter().map(|v| v * v).sum::<f32>() / 128.0;
                    let inv = 1.0 / (ms + eps).sqrt();
                    let base = (out.len() / rows) * r + hd * 128;
                    for i in 0..128 {
                        out[base + i] = seg[i] * inv * w[i];
                    }
                }
            }
            out
        };
        let qn_applied = per_head_norm(&q, 32, &qn);
        let kn_applied = per_head_norm(&k, 2, &kn);
        let qrope = host::rope(&qn_applied, 32, 128, positions, theta);
        let krope = host::rope(&kn_applied, 2, 128, positions, theta);
        // the block's own K/V rows sit at positions p..p+6; the context rows are the device's readback. Every row sees
        // them all (the non-causal block): attention over positions 0..p+6 with the GQA mapping h/16.
        let scale = 1.0 / (128f32).sqrt();
        let mut attn = vec![0f32; rows * 4096];
        for r in 0..rows {
            for hd in 0..32 {
                let kvh = hd / 16;
                let qv = &qrope[r * 4096 + hd * 128..r * 4096 + hd * 128 + 128];
                // gather the keys: context rows first (positions 0..P-1), then the block's rows
                let nctx = ctx_k[l].len();
                let total = nctx + rows;
                let mut scores = vec![0f32; total];
                for (t, score) in scores.iter_mut().enumerate() {
                    let kvrow: &[f32] = if t < nctx {
                        &ctx_k[l][t][kvh * 128..kvh * 128 + 128]
                    } else {
                        let br = t - nctx;
                        &krope[br * 256 + kvh * 128..br * 256 + kvh * 128 + 128]
                    };
                    let dot: f32 = qv.iter().zip(kvrow).map(|(a, b)| a * b).sum();
                    *score = dot * scale;
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for e in exps.iter_mut() {
                    *e /= sum;
                }
                for d in 0..128 {
                    let mut acc = 0f32;
                    for (t, &weight) in exps.iter().enumerate() {
                        let vv: f32 = if t < nctx {
                            ctx_v[l][t][kvh * 128 + d]
                        } else {
                            let br = t - nctx;
                            v[br * 256 + kvh * 128 + d]
                        };
                        acc += weight * vv;
                    }
                    attn[r * 4096 + hd * 128 + d] = acc;
                }
            }
        }
        // o projection, residual add, post-attention norm
        let o = host::linear(&attn, &ow, 4096, HIDDEN);
        for (xr, or) in x.iter_mut().zip(o.chunks_exact(HIDDEN)) {
            for i in 0..HIDDEN {
                xr[i] += or[i];
            }
        }
        let (pn, _) = draft_tensor(dir, &format!("layers.{l}.post_attention_layernorm.weight"));
        h = unflat(&host::rmsnorm(&flat(&x), &pn, eps), rows);
        // the MLP: gate/up, swiglu, down
        let (gw, _) = draft_tensor(dir, &format!("layers.{l}.mlp.gate_proj.weight"));
        let (uw, _) = draft_tensor(dir, &format!("layers.{l}.mlp.up_proj.weight"));
        let (dw, _) = draft_tensor(dir, &format!("layers.{l}.mlp.down_proj.weight"));
        let hf = flat(&h);
        let gate = host::linear(&hf, &gw, HIDDEN, 8192);
        let up = host::linear(&hf, &uw, HIDDEN, 8192);
        let mut sw = vec![0f32; rows * 8192];
        for i in 0..rows * 8192 {
            let g = gate[i];
            sw[i] = g / (1.0 + (-g).exp()) * up[i];
        }
        let down = host::linear(&sw, &dw, 8192, HIDDEN);
        for (xr, dr) in x.iter_mut().zip(down.chunks_exact(HIDDEN)) {
            for i in 0..HIDDEN {
                xr[i] += dr[i];
            }
        }
        layer_xs.push(x.clone());
        let next_name = if l + 1 < 5 { format!("layers.{}.input_layernorm.weight", l + 1) } else { "norm.weight".to_string() };
        let (nw, _) = draft_tensor(dir, &next_name);
        h = unflat(&host::rmsnorm(&flat(&x), &nw, eps), rows);
    }
    (layer_xs, h)
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>().sqrt();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum::<f64>().sqrt();
    num / den.max(1e-9)
}

fn widen(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| host::bf16(b)).collect()
}

#[test]
fn the_block_forward_matches_a_host_reference() {
    let Some(mut r) = rig(true, 1, 4096) else { return };
    let dir = draft_dir().unwrap();
    let pdir = pack_dir().unwrap();
    let vocab = r.cfg.vocab;
    let n_prompt = 24usize;
    let prompt = noise_tokens(23, n_prompt, vocab);
    with_model(&mut r, |m| {
        m.release(0);
        m.prefill_chunk(0, 0, &prompt, prompt.len(), gb_model::forward::HeadMode::None).unwrap();
        // the draft's state after the prefill: pages synced, context ingested, len == the prompt's
        let sp_len = m.spec().unwrap().draft.len(0);
        assert_eq!(sp_len, n_prompt);
        // the device round: anchor at position p, the mask rows behind it
        let anchor = 12345u32;
        let sampling = greedy();
        let reqs = [ProposeReq { slot: 0, anchor, p: n_prompt, sampling: &sampling }];
        let mut dump = StageDump::default();
        let props = m.draft_propose_debug(&reqs, 8, &mut dump).unwrap().expect("a draft is attached");
        assert_eq!(props.len(), 1);
        assert_eq!(props[0].tokens.len(), BLOCK, "a full block of drafts");
        // the host reference: the same context (the device's own K/V rows), the same embedding rows, the same weights
        let mut ctx_k: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut ctx_v: Vec<Vec<Vec<f32>>> = Vec::new();
        for l in 0..5 {
            let (kk, vv) = m.spec().unwrap().draft.read_kv(0, l, 0, n_prompt).unwrap();
            ctx_k.push(widen(&kk).chunks_exact(256).map(|c| c.to_vec()).collect());
            ctx_v.push(widen(&vv).chunks_exact(256).map(|c| c.to_vec()).collect());
        }
        let embed_shard = tensor_shard(&pdir, "model.embed_tokens.weight");
        let mask = 5u32;
        let mut x0: Vec<Vec<f32>> = Vec::new();
        for j in 0..BLOCK {
            let tok = if j == 0 { anchor } else { mask };
            x0.push(st_row(&pdir, &embed_shard, "model.embed_tokens.weight", tok as usize));
        }
        let positions: Vec<i32> = (0..BLOCK).map(|j| (n_prompt + j) as i32).collect();
        let (layer_xs, final_h) = host_block_forward(&dir, &x0, &positions, &ctx_k, &ctx_v);
        // stage 0: the embedding rows are the table's rows, bit-exact
        let dev_embed = widen(&dump.block_embed);
        for r in 0..BLOCK {
            let d = rel_l2(&dev_embed[r * HIDDEN..(r + 1) * HIDDEN], &x0[r]);
            assert!(d < 1e-6, "embed row {r}: rel {d:.2e} (the row is a copy)");
        }
        // the residual stream after each layer: fp16/bf16 storage against fp32 reference — close, never a pipeline error
        for (l, layer_x) in layer_xs.iter().enumerate().take(5) {
            let dev = widen(&dump.layer_out[l]);
            let want = layer_x.iter().flatten().copied().collect::<Vec<f32>>();
            let d = rel_l2(&dev, &want);
            assert!(d < 3e-2, "layer {l} output rel {d:.3e} — a stage of the block forward diverges from the reference");
            eprintln!("layer {l}: rel_l2 {d:.3e}");
        }
        let dev_fn = widen(&dump.final_norm);
        let want_fn = final_h.iter().flatten().copied().collect::<Vec<f32>>();
        let d = rel_l2(&dev_fn, &want_fn);
        eprintln!("final norm: rel_l2 {d:.3e}");
        assert!(d < 3e-2, "final norm rel {d:.3e}");
        m.release(0);
    });
}

#[test]
fn st_row_reads_embed_rows_from_a_sharded_pack_index() {
    let dir = std::env::temp_dir().join(format!("rexl3-minicpm5-sharded-embed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Without an index file, tensor_shard falls back to single-file model.safetensors.
    assert_eq!(tensor_shard(&dir, "model.embed_tokens.weight"), "model.safetensors");

    let shard_name = "model-00002-of-00002.safetensors";
    let row0 = [1.0f32, -2.0, 0.5, 3.5];
    let row1 = [-0.25f32, 4.0, 0.0, 1.5];
    let mut payload = Vec::new();
    for v in row0.iter().chain(row1.iter()) {
        let bf16 = (v.to_bits() >> 16) as u16;
        payload.extend_from_slice(&bf16.to_le_bytes());
    }
    let header = serde_json::json!({
        "model.embed_tokens.weight": {
            "dtype": "BF16",
            "shape": [2, 4],
            "data_offsets": [0, payload.len()]
        }
    })
    .to_string();
    let mut st = Vec::new();
    st.extend_from_slice(&(header.len() as u64).to_le_bytes());
    st.extend_from_slice(header.as_bytes());
    st.extend_from_slice(&payload);
    std::fs::write(dir.join(shard_name), &st).unwrap();

    let index = serde_json::json!({
        "weight_map": {
            "model.embed_tokens.weight": shard_name
        }
    });
    std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    assert!(!dir.join("model.safetensors").exists());

    let resolved = tensor_shard(&dir, "model.embed_tokens.weight");
    assert_eq!(resolved, shard_name);
    assert_eq!(st_row(&dir, &resolved, "model.embed_tokens.weight", 0), row0);
    assert_eq!(st_row(&dir, &resolved, "model.embed_tokens.weight", 1), row1);

    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------------------------------------------------------------- the prefix cache

use gb_model::families::minicpm5_moe::prefix::{self, NO_DRAFT};

#[test]
fn the_prefix_namespace_carries_the_draft_identity() {
    let fp = format!("sha256:{}", "ab".repeat(32));
    let pin = "pin-x";
    let fp = fp.as_str();
    let with = prefix::namespace_of(fp, pin, "dspark-test-identity").unwrap();
    let without = prefix::namespace_of(fp, pin, NO_DRAFT).unwrap();
    let other = prefix::namespace_of(fp, pin, "dspark-other-identity").unwrap();
    assert_ne!(with, without, "an engine with the draft never reads a no-draft engine's snapshots");
    assert_ne!(with, other, "another draft is a foreign snapshot");
    assert_ne!(prefix::draft_key("a"), prefix::draft_key("b"));
    assert_eq!(prefix::draft_key(NO_DRAFT), prefix::draft_key(NO_DRAFT));
}

/// A cache-hit prompt drafts: the snapshot's draft context is adopted on the restore (same engine, same draft), so the
/// second pass over the same prompt never runs the target's prefill and the draft still has its context rows. These two
/// run the engine `engine_from` builds — the serving wiring (`with_prefix_cache`) is what plans the cuts and looks the
/// prompt up, not the harness's own `Engine::new`.
fn serving_engine(
    with_draft: bool,
    drafting: bool,
    slots: usize,
) -> Option<(Engine<MiniCpm5Backend>, std::sync::MutexGuard<'static, ()>)> {
    let lock = gpu()?;
    let dir = pack_dir()?;
    let ddir = if with_draft { Some(draft_dir()?) } else { None };
    let mut o = serve_options(&dir, ddir.as_deref(), slots, 4096);
    o.drafting = drafting;
    let loaded = boot(&o).unwrap_or_else(|e| panic!("boot: {e}"));
    let engine = engine_from(loaded, &o).unwrap_or_else(|e| panic!("engine: {e}"));
    assert_eq!(engine.backend.m.has_draft(), with_draft);
    Some((engine, lock))
}

fn run_cached(e: &mut Engine<MiniCpm5Backend>, prompt: Vec<u32>, max_new: usize, draft: bool) -> gb_engine::Output {
    e.submit(Request { prompt, sampling: greedy(), max_new, stop: vec![], draft, images: vec![], cache: true })
        .unwrap_or_else(|e| panic!("submit: {e}"));
    e.run().unwrap_or_else(|e| panic!("run: {e}"));
    e.take_outputs().remove(0)
}

#[test]
fn a_prefix_cache_hit_still_drafts() {
    let Some((mut e, _lock)) = serving_engine(true, true, 2) else { return };
    let v = e.backend.m.cfg.vocab;
    let prompt = noise_tokens(31, 700, v);
    let first = run_cached(&mut e, prompt.clone(), 8, true);
    assert_eq!(first.cached_tokens, 0, "the first pass prefills");
    let (before_p, before_r) = (e.backend.m.spec().unwrap().counters.proposed, e.backend.m.spec().unwrap().counters.rounds);
    let second = run_cached(&mut e, prompt.clone(), 8, true);
    assert!(second.cached_tokens > 0, "the second pass is a hit ({} cached)", second.cached_tokens);
    assert_eq!(first.tokens, second.tokens, "cache hit or not, greedy decode is greedy decode");
    assert!(second.drafted > 0, "the hit sequence drafted ({} drafted of its own output)", second.drafted);
    let (after_p, after_r) = (e.backend.m.spec().unwrap().counters.proposed, e.backend.m.spec().unwrap().counters.rounds);
    assert!(
        after_r > before_r && after_p > before_p,
        "the cache-hit sequence drafted (rounds {before_r} -> {after_r}, proposed {before_p} -> {after_p}): the snapshot's draft context was adopted"
    );
    eprintln!("hit: {} cached of {}, {} drafted", second.cached_tokens, prompt.len(), second.drafted);
}

/// A hit whose draft context cannot transfer decodes plainly and correctly. The pages themselves are draft-agnostic —
/// the target's K and V are the same with or without a draft — so a restore is always entitled to them; what the draft
/// identity keys is the DRAFT CONTEXT recorded in the snapshot, adopted only when the attached draft is the very draft
/// that made it (`prefix.rs` restore). Detaching the draft (the test seam) makes the restore refuse the context: nothing
/// drafts, and the bytes are the reference bytes either way. (The cross-ENGINE rule — a no-draft boot never even finds
/// a drafted boot's snapshots, because the namespace is keyed at cache construction — is the CPU test above.)
#[test]
fn a_hit_without_the_drafts_context_decodes_plainly_and_correctly() {
    let Some((mut e, _lock)) = serving_engine(true, true, 2) else { return };
    let v = e.backend.m.cfg.vocab;
    let prompt = noise_tokens(37, 700, v);
    run_cached(&mut e, prompt.clone(), 8, true);
    // detach the draft: the restore may still hit (the pages are the target's own) but the draft context is refused
    let parked = e.backend.m.detach_spec().unwrap();
    assert!(!e.backend.m.has_draft());
    let out = run_cached(&mut e, prompt.clone(), 8, true);
    assert_eq!((out.drafted, out.accepted), (0, 0), "no draft attached: nothing drafted");
    eprintln!("detached hit: {} cached of {}, plainly decoded", out.cached_tokens, prompt.len());
    e.backend.m.attach_spec(parked.expect("the detached draft")).unwrap();
    // the reference: the same prompt with the draft attached and the cache off — the bytes never depend on either
    let want = {
        e.submit(Request {
            prompt: prompt.clone(),
            sampling: greedy(),
            max_new: 8,
            stop: vec![],
            draft: false,
            images: vec![],
            cache: false,
        })
        .unwrap();
        e.run().unwrap();
        e.take_outputs().remove(0).tokens
    };
    assert_eq!(out.tokens, want, "the bytes never depend on the cache or the draft");
}

// -------------------------------------------------------------------------------------------- adoption at the page level

/// The snapshot's draft context is the donor's own rows, bit for bit: the draft's K and V ride in the same page ids as the
/// target's, so the restore's reference counting hands the new slot the very pages the donor wrote, and the book resumes at
/// the cut. A page-aligned cut (512 rows) and a partial-page one (600) both adopt.
#[test]
fn a_restored_slots_draft_context_is_the_donors_own_pages() {
    let Some(mut r) = rig(true, 2, 4096) else { return };
    let v = r.cfg.vocab;
    let prompt = noise_tokens(53, 700, v);
    for cut in [512usize, 600] {
        // cold prefill of the donor with a capture at the cut: the draft context to `cut` is inside the snapshot
        let mut done = 0;
        let mut capture = None;
        while done < prompt.len() {
            let step = r.backend.prefill_slice_cuts(0, &prompt, &[], done, 8, &[cut]);
            assert!(step.step.done > done, "no progress at {done}");
            done = step.step.done;
            if let Some(c) = step.captured.into_iter().find(|c| c.len == cut) {
                capture = Some(c);
            }
        }
        let capture = capture.unwrap_or_else(|| panic!("the cut at {cut} was captured"));
        // the donor's draft rows at three positions of layer 0 (bit patterns, before the release)
        let donor_rows: Vec<(Vec<u16>, Vec<u16>)> = with_model(&mut r, |m| {
            assert_eq!(m.spec().unwrap().draft.len(0), prompt.len());
            [0usize, 100, cut - 1].iter().map(|&p| m.spec().unwrap().draft.read_kv(0, 0, p, 1).unwrap()).collect()
        });
        let len_before = with_model(&mut r, |m| m.spec().unwrap().draft.len(0));
        assert_eq!(len_before, prompt.len());
        r.backend.release(0);
        // the warm restore: the draft context adopts (same engine, same draft, valid at the cut)
        r.backend.prefix_restore(1, &capture.handle, cut).map_err(|e| panic!("restore: {e}")).unwrap();
        with_model(&mut r, |m| {
            let sp = m.spec().unwrap();
            assert_eq!(sp.book.committed(1), Some(cut), "the book resumes at the cut: the context is the donor's");
            assert_eq!(sp.draft.len(1), cut, "the draft's committed length is the cut");
            // the rows are the donor's own bits — the shared pages were never copied, just referenced
            for (i, &p) in [0usize, 100, cut - 1].iter().enumerate() {
                let (k, v) = sp.draft.read_kv(1, 0, p, 1).unwrap();
                assert_eq!(k, donor_rows[i].0, "cut {cut} pos {p}: the restored slot's draft K is the donor's page bits");
                assert_eq!(v, donor_rows[i].1, "cut {cut} pos {p}: the restored slot's draft V is the donor's page bits");
            }
        });
        // the warm continuation ingests the rest; a draft round for the slot answers a full block
        let mut done2 = cut;
        while done2 < prompt.len() {
            let step = r.backend.prefill_slice_cuts(1, &prompt, &[], done2, 8, &[]);
            assert!(step.step.done > done2);
            done2 = step.step.done;
        }
        with_model(&mut r, |m| {
            assert_eq!(m.spec().unwrap().draft.len(1), prompt.len());
            let sampling = greedy();
            let reqs = [ProposeReq { slot: 1, anchor: 999, p: prompt.len(), sampling: &sampling }];
            let mut dump = StageDump::default();
            let props = m.draft_propose_debug(&reqs, 8, &mut dump).unwrap().unwrap();
            assert_eq!(props[0].tokens.len(), BLOCK, "the adopted context drafts a full block");
        });
        r.backend.release(1);
        r.backend.prefix_release(capture.handle);
    }
}

// ------------------------------------------------------------------------------------------- the attention window, deep in a context

const VOCAB: usize = 130_560;
const TAP_ROW: usize = 5 * HIDDEN;

/// The draft in its serving shape behind the target pack's own head and embedding, without the target: the checks below compare the
/// draft with itself or with a host reference, so the tap rows are made here ([`noise`]). Rounds run on a non-blocking stream, as the
/// engine's do; context rows are written on another one, drained before any round.
struct DeepRig {
    dm: DraftModel,
    embed: DevBuf,
    head: Exl3Weights,
    st: Stream,
    fill: Stream,
    _gpu_lock: std::sync::MutexGuard<'static, ()>,
}

struct Round {
    props: Vec<dspark::Proposal>,
    dump: StageDump,
}

fn blocks_for(positions: usize, first: u32) -> Vec<u32> {
    (0..positions.div_ceil(PAGE)).map(|i| first + i as u32).collect()
}

impl DeepRig {
    fn new(slots: usize, streams: usize) -> Option<Self> {
        let _gpu_lock = gpu()?;
        let (target, draft) = (pack_dir()?, draft_dir()?);
        let pack = Pack::open(&target).expect("target pack");
        let mut ctx = gb_model::loadctx::LoadCtx::from_env();
        let head = ctx.group(&pack, "lm_head").expect("lm_head group");
        let embed = ctx.raw16(&pack, "model.embed_tokens.weight", "BF16", &[VOCAB, HIDDEN]).expect("embedding");
        ctx.finish().expect("load");
        let opts = DraftOptions {
            slots,
            pages: 128,
            max_streams: streams,
            max_ctx_rows: 512,
            max_context: 8192,
            max_blocks: 33,
            vocab: VOCAB,
            target_layers: 28,
            head_stride: head.n,
            head: HeadKind::Exl3 { bits: head.bits },
        };
        let (dm, _) = DraftModel::new(&DSparkConfig::from_dir(&draft).unwrap(), &draft, opts).expect("draft");
        Some(Self { dm, embed, head, st: Stream::new_nonblocking().unwrap(), fill: Stream::new().unwrap(), _gpu_lock })
    }

    /// Slot `slot` anew on pages of its own, holding the context rows `taps`.
    fn fill(&mut self, slot: usize, taps: &[u16]) {
        let rows = taps.len() / TAP_ROW;
        self.dm.begin_slot(slot, &blocks_for(rows + BLOCK, (slot * 32) as u32)).unwrap();
        self.write(slot, 0, taps);
    }

    fn write(&mut self, slot: usize, pos0: usize, taps: &[u16]) {
        let buf = DevBuf::from_slice(taps).unwrap();
        self.dm.ingest_taps(slot, pos0, taps.len() / TAP_ROW, &buf, 0, &self.fill).unwrap();
        self.dm.sync_uploads(&self.fill).unwrap();
    }

    /// A round over `slots` at their committed lengths: every stage read back (never a graph), or as the server runs it (a graph).
    fn propose(&mut self, slots: &[usize], dump: Option<&mut StageDump>) -> Vec<dspark::Proposal> {
        let sampling = greedy();
        let reqs: Vec<ProposeReq> =
            slots.iter().map(|&slot| ProposeReq { slot, anchor: 1000, p: self.dm.len(slot), sampling: &sampling }).collect();
        let head = Head::Exl3 { w: &self.head, valid: VOCAB };
        self.dm.propose_debug(&self.embed, &head, &reqs, 64, &self.st, dump).unwrap()
    }

    fn direct(&mut self, slots: &[usize]) -> Round {
        let mut dump = StageDump::default();
        let props = self.propose(slots, Some(&mut dump));
        Round { props, dump }
    }

    fn served(&mut self, slots: &[usize]) -> Vec<dspark::Proposal> {
        self.propose(slots, None)
    }
}

/// `rows` tap rows of fixed noise, bf16 of size 0.5 to 2 and either sign; another `seed`, other rows.
fn noise(rows: usize, seed: u64) -> Vec<u16> {
    let mut out = Vec::with_capacity(rows * TAP_ROW);
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    while out.len() < rows * TAP_ROW {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        out.extend((0..4).map(|i| ((z >> (16 * i)) as u16 & 0x80ff) | 0x3f00));
    }
    out
}

/// Stream `x` of one round and stream `y` of another: every layer's output, the final norm, the logits and the proposal.
fn same_bits(a: &Round, x: usize, b: &Round, y: usize, what: &str) {
    let part = |v: &[u16], i: usize, width: usize| v[i * BLOCK * width..(i + 1) * BLOCK * width].to_vec();
    for l in 0..5 {
        assert!(part(&a.dump.layer_out[l], x, HIDDEN) == part(&b.dump.layer_out[l], y, HIDDEN), "{what}: layer {l}");
    }
    assert!(part(&a.dump.final_norm, x, HIDDEN) == part(&b.dump.final_norm, y, HIDDEN), "{what}: final norm");
    let stride = a.dump.stride;
    assert!(part(&a.dump.logits, x, stride) == part(&b.dump.logits, y, stride), "{what}: logits");
    assert_eq!(a.props[x], b.props[y], "{what}: proposal");
}

/// Where the window starts: no bit of a round depends on a context row before the view's first page, and the first row of that page
/// is seen. A context of 2,303 rows is seen from its first row, one of 2,304 is not.
#[test]
fn a_block_sees_its_window_and_nothing_older() {
    let Some(mut r) = DeepRig::new(2, 1) else { return };
    for (p, start) in [(2303, 0), (2304, 256), (5000, 2816)] {
        assert_eq!(attn_view(&blocks_for(p + BLOCK, 0), p).1, start, "a block at {p}");
        let taps = noise(p, 1);
        r.fill(0, &taps);
        let whole = r.direct(&[0]);
        if start > 0 {
            let mut older = noise(start, 2);
            older.extend_from_slice(&taps[start * TAP_ROW..]);
            r.fill(1, &older);
            same_bits(&whole, 0, &r.direct(&[1]), 0, &format!("{p} rows, all before {start} replaced"));
        }
        let mut first = taps.clone();
        first[start * TAP_ROW..(start + 1) * TAP_ROW].copy_from_slice(&noise(1, 3));
        r.fill(1, &first);
        assert!(whole.dump.layer_out != r.direct(&[1]).dump.layer_out, "{p} rows: the round does not see row {start}");
    }
}

/// The block at 4,500 rows against the host reference over the rows it should see, each at its true position. The same reference over
/// the whole context must be far off, or the comparison would show nothing about the window.
#[test]
fn a_deep_block_matches_a_host_reference_over_its_window() {
    let Some(mut r) = DeepRig::new(1, 1) else { return };
    let (dir, pdir) = (draft_dir().unwrap(), pack_dir().unwrap());
    let (p, start) = (4500usize, 2304usize);
    r.fill(0, &noise(p, 50));
    let got = r.direct(&[0]);
    let shard = tensor_shard(&pdir, "model.embed_tokens.weight");
    let x0: Vec<Vec<f32>> =
        (0..BLOCK).map(|j| st_row(&pdir, &shard, "model.embed_tokens.weight", if j == 0 { 1000 } else { 5 })).collect();
    let positions: Vec<i32> = (0..BLOCK).map(|j| (p + j) as i32).collect();
    let worst = |from: usize| -> f64 {
        let rows = |v: &[u16]| -> Vec<Vec<f32>> { widen(v).chunks_exact(256).map(|c| c.to_vec()).collect() };
        let (k, v): (Vec<_>, Vec<_>) =
            (0..5).map(|l| r.dm.read_kv(0, l, from, p - from).unwrap()).map(|(k, v)| (rows(&k), rows(&v))).unzip();
        let (layers, _) = host_block_forward(&dir, &x0, &positions, &k, &v);
        let far = |l: usize| rel_l2(&widen(&got.dump.layer_out[l]), &layers[l].concat());
        (0..5).map(far).fold(0.0, f64::max)
    };
    let (window, whole) = (worst(start), worst(0));
    eprintln!("largest layer difference: {window:.3e} over the window, {whole:.3e} over the whole context");
    assert!(window < 3e-2, "the block is not the reference over rows {start}..{p}: {window:.3e}");
    assert!(
        whole > 3.0 * window,
        "the reference cannot tell the window from the whole context: {whole:.3e} against {window:.3e}"
    );
}

/// Streams of one round have views of their own: a deep one and two short ones, in any order, give what each gives alone. Direct
/// rounds first, then the served ones, which replay one graph over all three.
#[test]
fn deep_and_short_streams_share_a_round() {
    let Some(mut r) = DeepRig::new(3, 3) else { return };
    for (slot, rows) in [(0, 5000), (1, 300), (2, 2100)] {
        r.fill(slot, &noise(rows, 10 + slot as u64));
    }
    let alone: Vec<Round> = (0..3).map(|s| r.direct(&[s])).collect();
    for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
        let run = r.direct(&order);
        for (i, &s) in order.iter().enumerate() {
            same_bits(&alone[s], 0, &run, i, &format!("slot {s} in the round {order:?}"));
        }
    }
    for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0], [0, 1, 2]] {
        for (got, &s) in r.served(&order).iter().zip(&order) {
            assert_eq!(*got, alone[s].props[0], "slot {s} in the served round {order:?}");
        }
    }
}

/// A rollback over the edge where the window leaves a page brings that page back, and the replay takes it away again.
#[test]
fn a_rollback_over_a_page_edge_restores_the_earlier_view() {
    let Some(mut r) = DeepRig::new(2, 1) else { return };
    let taps = noise(2310, 20);
    r.fill(0, &taps);
    let before = r.direct(&[0]);
    r.dm.rollback(0, 2300).unwrap();
    let back = r.direct(&[0]);
    r.fill(1, &taps[..2300 * TAP_ROW]);
    same_bits(&back, 0, &r.direct(&[1]), 0, "rolled back to 2,300 rows == a slot that never held more");
    r.write(0, 2300, &taps[2300 * TAP_ROW..]);
    same_bits(&before, 0, &r.direct(&[0]), 0, "replayed to 2,310 rows == the first round");
}

/// What a prefix-cache restore does to the draft: a slot takes over the pages and the length of rows another slot wrote.
#[test]
fn a_slot_on_shared_pages_drafts_what_the_writer_of_the_rows_drafts() {
    let Some(mut r) = DeepRig::new(2, 1) else { return };
    r.fill(0, &noise(5000, 30));
    let writer = r.direct(&[0]);
    r.dm.begin_slot(1, &blocks_for(5000 + BLOCK, 0)).unwrap();
    r.dm.adopt_len(1, 5000).unwrap();
    same_bits(&writer, 0, &r.direct(&[1]), 0, "restored == written");
}

/// The served round replays a captured graph. Rounds at other depths replay the same one on other pages, so it must read each
/// round's own view; from a full window on, every depth shares one graph.
#[test]
fn the_captured_block_reads_the_view_of_its_own_round() {
    let Some(mut r) = DeepRig::new(2, 1) else { return };
    if std::env::var("REXL3_DSPARK_GRAPH").is_ok_and(|v| v == "0") {
        eprintln!("not run: REXL3_DSPARK_GRAPH=0 runs the block without graphs");
        return;
    }
    let taps = noise(7600, 40);
    let mut graphs = Vec::new();
    for p in [300, 2303, 2304, 2600, 5000, 7600] {
        r.fill(0, &taps[..p * TAP_ROW]);
        let direct = r.direct(&[0]);
        for pass in ["first", "second"] {
            assert_eq!(r.served(&[0]), direct.props, "{p} rows, {pass} served round");
        }
        graphs.push(r.dm.graph_count());
    }
    assert_eq!(graphs, [1, 2, 2, 2, 2, 2], "graphs captured after each depth");
    // two depths of one graph in turn, with no direct round in between that could leave the right view behind
    r.fill(0, &taps[..2304 * TAP_ROW]);
    r.fill(1, &noise(5000, 41));
    let direct = [r.direct(&[0]).props, r.direct(&[1]).props];
    assert_ne!(direct[0], direct[1], "the two slots must draft differently for this to show anything");
    for slot in [0, 1, 0, 1] {
        assert_eq!(r.served(&[slot]), direct[slot], "slot {slot}, served in turn");
    }
    assert_eq!(r.dm.graph_count(), 2, "both depths replay the graph that was there");
}

// ------------------------------------------------------------------------------------- the real pack: acceptance evidence

/// The end-to-end evidence on the real weights: the 6bpw EXL3 pack (the one `minicpm5-first-pack-notes.md` validated
/// against the bf16 oracle) with the real DSpark checkpoint, decoding greedy. The synthetic-pack tests prove exactness
/// and arithmetic; this one proves the draft is USEFUL — its proposals are the target's own next tokens most of the
/// time (acceptance per draft position, tokens per round). Heavy (a second ~13 GiB boot beside the running servers):
/// `#[ignore]`d, run it explicitly:
///
/// ```text
/// flock -x -w 3600 /tmp/rexl3-gpu.lock cargo test --release -p gb-model --test minicpm5_moe_dspark -- \
///     --ignored --test-threads=1 --nocapture the_real_pack_drafts_with_real_acceptance
/// ```
#[test]
#[ignore]
fn the_real_pack_drafts_with_real_acceptance() {
    let Some(real) = std::env::var_os("REXL3_MINICPM5_REAL_DIR").map(PathBuf::from) else {
        eprintln!("not run: REXL3_MINICPM5_REAL_DIR is not set");
        return;
    };
    if !real.join("config.json").exists() {
        eprintln!("not run: no real pack at {}", real.display());
        return;
    }
    let Some(_lock) = gpu() else { return };
    let Some(ddir) = draft_dir() else { return };
    let mut o = serve_options(&real, Some(&ddir), 2, 8192);
    o.drafting = true;
    let t = std::time::Instant::now();
    let loaded = match boot(&o) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("not run: the real pack does not fit beside the running servers: {e}");
            return;
        }
    };
    let mut engine = engine_from(loaded, &o).unwrap_or_else(|e| panic!("engine: {e}"));
    eprintln!("real pack booted with the draft in {:.1} s", t.elapsed().as_secs_f64());
    let v = engine.backend.m.cfg.vocab;
    // greedy continuations of varied prompts: whatever the target wants next, the trained draft should offer it
    let mut total_drafted = 0u64;
    let mut total_accepted = 0u64;
    let mut total_tokens = 0u64;
    let mut total_rounds = 0u64;
    for seed in [101u64, 202, 303] {
        let prompt = noise_tokens(seed, 300, v);
        engine
            .submit(Request { prompt, sampling: greedy(), max_new: 64, stop: vec![], draft: true, images: vec![], cache: false })
            .unwrap();
        engine.run().unwrap();
        let out = engine.take_outputs().remove(0);
        total_drafted += out.drafted;
        total_accepted += out.accepted;
        total_tokens += out.tokens.len() as u64;
        total_rounds += out.rounds;
        eprintln!(
            "seed {seed}: {} tokens in {} rounds, {} drafted {} accepted",
            out.tokens.len(),
            out.rounds,
            out.drafted,
            out.accepted
        );
    }
    // the draft's own counters: acceptance by draft position (the chain's conditional rates)
    let c = &engine.backend.m.spec().unwrap().counters;
    eprintln!("first reject at position: {:?}", c.first_reject);
    let reached: [u64; 10] = std::array::from_fn(|i| (0..7).map(|d| c.reached[d][i]).sum());
    let accepted: [u64; 10] = std::array::from_fn(|i| (0..7).map(|d| c.accepted[d][i]).sum());
    for d in 0..7 {
        let rr: u64 = (0..10).map(|i| c.reached[d][i]).sum();
        let aa: u64 = (0..10).map(|i| c.accepted[d][i]).sum();
        if rr > 0 {
            eprintln!("draft position {d}: reached {rr}, accepted {aa} ({:.1}%)", 100.0 * aa as f64 / rr as f64);
        }
    }
    let _ = (reached, accepted);
    assert!(total_drafted > 0, "the draft proposed");
    let rate = total_accepted as f64 / total_drafted.max(1) as f64;
    let per_round = total_tokens as f64 / total_rounds.max(1) as f64;
    eprintln!(
        "acceptance {:.1}% of {total_drafted} drafted; {per_round:.2} tokens a round (1.0 is plain decoding)",
        100.0 * rate
    );
    assert!(rate > 0.3, "a trained draft on its own target accepts most of its block: got {:.1}%", 100.0 * rate);
    assert!(per_round > 1.5, "drafting speeds up decode: {per_round:.2} tokens a round");
}
