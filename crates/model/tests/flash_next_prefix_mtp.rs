//! A prefix-cache hit leaves the MTP head's cache as a cold prefill does, on a compact synthetic model (no pack needed).
//!
//! The head runs one position ahead of the trunk: its row at a cut pairs the trunk's stack row before the cut with the prompt's token
//! AT the cut. A snapshot belongs to the prefix, so it cannot hold that row: the resumed prompt may have another token there, and at a
//! cut inside a page the copied page's rows from the cut on are zeroed. Every row and complete pooled key of the head is compared
//! with a cold prefill of the same prompt, at cuts on a page boundary and inside a page, for a follower that repeats the donor's token at
//! the cut and for one that does not, with the snapshot taken inside a chunk and at the end of a slice. Run with `-- --test-threads=1 --nocapture`.

use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::qfn_kv::QfnKvFmt;
use gb_cuda::{device_available, qsa, DevBuf};
use gb_exl3::checkpoint::LoadedGroup;
use gb_exl3::f16::f64_to_f16;
use gb_exl3::{Bits, Codebook};
use gb_model::families::qwen_flash_next::config::{FlashNextConfig, Member};
use gb_model::families::qwen_flash_next::device::{
    ExpertWeights, FlashNextLayer, FlashNextWeights, FullAttnWeights, HcWeights, HeadHcWeights, IndexerWeights, MixerWeights,
    MoeWeights, MtpWeights, PleWeights,
};
use gb_model::families::qwen_flash_next::inventory::{ngram_row_words, NGRAM_FILE};
use gb_model::families::qwen_flash_next::model::{FlashNextModel, ModelOptions, QSA_RING};
use gb_model::families::qwen_flash_next::ngram::NgramTable;
use gb_model::families::qwen_flash_next::prefix::{self, SliceRequest, SnapshotArena};
use gb_sched::prefix::CacheBudget;
use std::path::Path;
use std::sync::Arc;

const H: usize = 2560;
const HC: usize = 4;
const RANK: usize = 128;
const EXPERTS: usize = 16;
const INTER: usize = 640;
const VOCAB: usize = 8192;
const INDEX_HEADS: usize = 4;
const INDEX_DIM: usize = 128;
const PAGE: usize = 256;
const CHUNK: usize = 512;
const TOTAL: usize = 700;
/// On a page boundary inside a chunk and on the chunk grid; inside a page with the row at the cut opening, inside and completing a
/// pooled group; and one token before the donor's end.
const CUTS: [usize; 6] = [256, 300, 301, 303, 512, TOTAL - 1];

fn f16s(n: usize, value: f64) -> DevBuf {
    DevBuf::from_slice(&vec![f64_to_f16(value); n]).unwrap()
}

fn f32s(n: usize, value: f32) -> DevBuf {
    DevBuf::from_slice(&vec![value; n]).unwrap()
}

fn linear(k: usize, n: usize, seed: u64) -> Exl3Weights {
    // Four-bit Mul1 weights: deterministic, non-zero and small enough that several layers remain finite.
    let bits = 4;
    let trellis: Vec<i16> = (0..(k / 16) * (n / 16) * 16 * bits)
        .map(|i| ((i as u64).wrapping_mul(31).wrapping_add(seed) % 255) as i16 - 127)
        .collect();
    let group = gb_exl3::checkpoint::Group {
        prefix: format!("synthetic-{seed}"),
        bits: Bits::from_twice(2 * bits as u8).unwrap(),
        codebook: Codebook::Mul1,
        k,
        n,
        in_scales: "suh",
        out_scales: "svh",
        bias: false,
        files: vec![],
        bytes: 0,
    };
    let loaded = LoadedGroup { group, trellis, kt: k / 16, nt: n / 16, suh: vec![0.03125; k], svh: vec![0.03125; n], bias: None };
    Exl3Weights::from_loaded(&loaded).unwrap()
}

fn expert(k: usize, n: usize, seed: u64) -> ExpertWeights {
    ExpertWeights { gate: linear(k, n, seed), up: linear(k, n, seed + 1), down: linear(n, k, seed + 2) }
}

fn hc(inject: bool) -> HcWeights {
    HcWeights {
        norm: f16s(HC * H, 1.0),
        down: f16s(RANK * HC * H, 0.0625),
        up: f16s(HC * H * RANK, 0.0625),
        inject: f16s(if inject { HC * HC * H } else { 1 }, 0.0),
    }
}

fn layer(index: usize) -> FlashNextLayer {
    let seed = 1000 + index as u64 * 100;
    let mixer = MixerWeights::Full(Box::new(FullAttnWeights {
        // Qwen's fused query projection emits [query | gate] for every head; attn_prep reads both halves.
        q_proj: linear(H, 2 * 24 * 256, seed),
        k_proj: linear(H, 2 * 256, seed + 1),
        v_proj: linear(H, 2 * 256, seed + 2),
        o_proj: linear(24 * 256, H, seed + 3),
        q_norm: f32s(256, 1.0),
        k_norm: f32s(256, 1.0),
        indexer: Some(IndexerWeights {
            qk_proj: linear(H, (INDEX_HEADS + 1) * INDEX_DIM, seed + 4),
            q_norm: f32s(INDEX_DIM, 1.0),
            k_norm: f32s(INDEX_DIM, 1.0),
        }),
    }));
    let experts = (0..EXPERTS).map(|e| Some(expert(H, INTER, seed + 10 + e as u64 * 3))).collect();
    let moe = MoeWeights {
        router: {
            let mut values = Vec::with_capacity(EXPERTS * H);
            for e in 0..EXPERTS {
                for j in 0..H {
                    values.push(f64_to_f16((((e * H + j) % 17) as f64 - 8.0) / 256.0));
                }
            }
            DevBuf::from_slice(&values).unwrap()
        },
        shared_gate: {
            let values: Vec<u16> = (0..H).map(|j| f64_to_f16((j % 13) as f64 / 256.0)).collect();
            DevBuf::from_slice(&values).unwrap()
        },
        shared_expert: Box::new(expert(H, INTER, seed + 30)),
        experts,
        g_trellis_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        g_suh_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        g_svh_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        u_trellis_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        u_suh_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        u_svh_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        d_trellis_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        d_suh_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        d_svh_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        k_tab: DevBuf::zeroed((EXPERTS + 1) * 3 * 4).unwrap(),
    };
    FlashNextLayer { attn_hc: hc(true), mixer, mlp_hc: hc(true), moe }
}

fn config() -> FlashNextConfig {
    FlashNextConfig {
        member: Member::FlashNext,
        hidden: H,
        layers: 2,
        layer_types: vec!["full_attention".into(), "full_attention".into()],
        vocab: VOCAB,
        rms_norm_eps: 1e-6,
        heads: 24,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 1e7,
        max_position_embeddings: 1024,
        lin_key_heads: 16,
        lin_value_heads: 48,
        lin_key_dim: 128,
        lin_value_dim: 128,
        lin_conv_kernel: 4,
        experts: EXPERTS,
        experts_per_tok: 10,
        moe_intermediate: INTER,
        shared_intermediate: INTER,
        hc_streams: HC,
        hc_lowrank: RANK,
        indexer_heads: INDEX_HEADS,
        indexer_head_dim: INDEX_DIM,
        indexer_kv_heads: 1,
        indexer_budget: 2048,
        indexer_compress_ratio: 4,
        ple_layer_ids: vec![1],
        ngram_size: 3,
        heads_per_ngram: 8,
        ple_embed_dim: H,
        ple_conv_kernel: 4,
        eos_token_id: VOCAB as u32 - 1,
        mtp_layers: 1,
        quant_method: "exl3".into(),
    }
}

/// A one-shard n-gram table of four zero rows, in the layout `NgramTable::open` reads.
fn write_ngram_table(dir: &Path, cfg: &FlashNextConfig) {
    let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    let (rows, words) = (4usize, ngram_row_words(1));
    let p = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding";
    let i64s = |v: Vec<i64>| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let bias: Vec<u8> = (0..heads * gb_cuda::ple::ROW).flat_map(|i| f64_to_f16((i % 7) as f64 / 64.0).to_le_bytes()).collect();
    let tensors = [
        ("shard_0.trellis", "I16", vec![rows, words], vec![0u8; rows * words * 2]),
        ("head_offsets", "I64", vec![heads], i64s(vec![0; heads])),
        ("head_vocab_sizes", "I64", vec![heads], i64s(vec![rows as i64; heads])),
        ("layer_multipliers", "I64", vec![3], i64s(vec![1, 3, 5])),
        ("head_bias", "F16", vec![heads, gb_cuda::ple::ROW], bias),
    ];
    let mut head = serde_json::Map::new();
    head.insert(
        "__metadata__".into(),
        serde_json::json!({"format": "exl3_ngram_trellis", "codebook": "mul1", "K": "1", "rows": rows.to_string(),
                           "shard_rows": rows.to_string(), "row_dim": gb_cuda::ple::ROW.to_string()}),
    );
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in &tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        head.insert(
            format!("{p}.{name}"),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let text = serde_json::Value::Object(head).to_string().into_bytes();
    let mut file = (text.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&text);
    file.extend_from_slice(&data);
    std::fs::write(dir.join(NGRAM_FILE), file).unwrap();
}

fn ple(cfg: &FlashNextConfig) -> PleWeights {
    let dir = std::env::temp_dir().join(format!("rexl3-fn-prefix-mtp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    write_ngram_table(&dir, cfg);
    let table = NgramTable::open(&dir, cfg).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let (wide, dim) = (HC * H, cfg.ple_embed_dim);
    PleWeights {
        key_proj: f16s(wide * dim, 0.001),
        value_proj: f16s(H * dim, 0.001),
        norm_key: f32s(wide, 1.0),
        norm_query: f32s(wide, 1.0),
        norm_conv: f32s(wide, 1.0),
        conv_w: f16s(wide * cfg.ple_conv_kernel, 0.25),
        head_bias: DevBuf::from_slice(&table.head_bias).unwrap(),
        table: Arc::new(table),
        before_layer: 0,
    }
}

fn head_hc() -> HeadHcWeights {
    HeadHcWeights { norm: f16s(HC * H, 1.0), down: f16s(RANK * HC * H, 0.0625), up: f16s(HC * H * RANK, 0.0625) }
}

/// A two-layer trunk with the MTP head and the n-gram stage (a snapshot holds its ring).
fn model() -> FlashNextModel {
    let cfg = config();
    let embed: Vec<u16> = (0..VOCAB * H)
        .map(|i| {
            let b = (((i % 29) as f32 - 14.0) / 128.0).to_bits();
            ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
        })
        .collect();
    let mut w = FlashNextWeights {
        embed: DevBuf::from_slice(&embed).unwrap(),
        layers: vec![layer(0), layer(1)],
        head_hc: head_hc(),
        lm_head: linear(H, VOCAB, 9000),
        mtp: Some(MtpWeights {
            norm_hidden: f16s(HC * H, 0.0),
            norm_emb: f32s(H, 1.0),
            fc_hidden: linear(H, H, 9100),
            fc_embedding: linear(H, H, 9200),
            mixer: Some(head_hc()),
            layer: layer(2),
        }),
        ple: Some(ple(&cfg)),
        own: None,
        bytes: 0,
    };
    w.init_ptr_tables().unwrap();
    let opts =
        ModelOptions { slots: 2, kv_pages: 40, max_context: 1024, prefill_rows: CHUNK, warm: false, kv_fmt: QfnKvFmt::Bf16 };
    FlashNextModel::new(cfg, w, opts).unwrap()
}

/// What the head's draft chain reads of a slot after a prompt: by position, its K and V rows; by group, its complete pooled keys; its
/// raw-key ring's rows of the last positions; and the drafts it proposes from there.
#[derive(PartialEq)]
struct Head {
    rows: Vec<Vec<u8>>,
    pooled: Vec<Vec<u8>>,
    ring: Vec<Vec<u8>>,
    first: u32,
    drafts: Vec<u32>,
}

fn read(buf: &DevBuf, at: usize, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    buf.download_range(at, &mut v).unwrap();
    v
}

fn head(m: &mut FlashNextModel, slot: usize, prompt: &[u32], first: u32) -> Head {
    m.flush().unwrap();
    m.stream.sync().unwrap();
    let total = prompt.len();
    assert_eq!(m.mtp_done.get(&slot), Some(&(total - 1)), "the head's progress at the prompt's end");
    let kv = m.mtp_kv.as_ref().unwrap();
    let row = kv.block_bytes() / PAGE;
    let pages = m.kv_tab.blocks_of(slot).to_vec();
    let rows = (0..total)
        .map(|p| {
            let at = pages[p / PAGE] as usize * kv.block_bytes() + p % PAGE * row;
            [read(&kv.k, at, row), read(&kv.v, at, row)].concat()
        })
        .collect();
    let key = qsa::DK * 2;
    let pooled = (0..total / qsa::CR)
        .map(|g| {
            let at = pages[g / qsa::PAGE_BLOCKS] as usize * qsa::PAGE_BLOCKS + g % qsa::PAGE_BLOCKS;
            read(m.qsa_pool.last().unwrap(), at * key, key)
        })
        .collect();
    let ring = (total.saturating_sub(QSA_RING)..total)
        .map(|p| read(m.qsa_ring.last().unwrap(), (slot * QSA_RING + p % QSA_RING) * key, key))
        .collect();
    let history = [prompt, &[first]].concat();
    let drafts = m.mtp_propose(slot, &history, 4).unwrap();
    Head { rows, pooled, ring, first, drafts }
}

/// Prefill `prompt` from `done` in chunks of `chunk` rows with snapshots at `cuts`.
fn prefill(
    m: &mut FlashNextModel,
    a: &mut SnapshotArena,
    slot: usize,
    prompt: &[u32],
    mut done: usize,
    cuts: &[usize],
    chunk: usize,
) -> (u32, Vec<gb_engine::prefix::Captured>) {
    let mut captured = Vec::new();
    loop {
        let s = prefix::slice_with_cuts(m, a, SliceRequest { slot, prompt, done, candidates: 1, cuts, chunk }).unwrap();
        done = s.end;
        captured.extend(s.captured);
        if let Some(c) = s.row {
            return (c.ids[0] as u32, captured);
        }
    }
}

fn first_diff(a: &[Vec<u8>], b: &[Vec<u8>]) -> Option<usize> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).position(|(x, y)| x != y)
}

fn check(in_chunk: bool) {
    let mut m = model();
    assert!(m.has_mtp() && m.captures_in_chunk());
    let budget = CacheBudget {
        snapshot_slots: CUTS.len(),
        page_blocks: 24,
        snapshot_bytes: prefix::snapshot_bytes(&m.cfg, true),
        page_bytes: prefix::page_bytes(&m.cfg, true),
    };
    let mut a = SnapshotArena::new(&m, budget).unwrap();
    let donor: Vec<u32> = (0..TOTAL).map(|i| ((i * 37 + 11) % (VOCAB - 1)) as u32).collect();
    let (first, _) = prefill(&mut m, &mut a, 0, &donor, 0, &[], CHUNK);
    let donor_head = head(&mut m, 0, &donor, first);
    m.end_slot(0);
    let captured = if in_chunk {
        // one donor whose chunks run over the cuts (512 is also the end of its first chunk)
        prefill(&mut m, &mut a, 0, &donor, 0, &CUTS, CHUNK).1
    } else {
        // one donor a cut, on a grid that ends a slice at it
        let mut all = Vec::new();
        for cut in CUTS {
            let chunk = (1..=CHUNK).rev().find(|g| cut % g == 0).unwrap();
            all.extend(prefill(&mut m, &mut a, 0, &donor, 0, &[cut], chunk).1);
            m.end_slot(0);
        }
        all
    };
    m.end_slot(0);
    assert_eq!(captured.iter().map(|c| c.len).collect::<Vec<_>>(), CUTS);

    let mut wrong = Vec::new();
    for c in &captured {
        for same_token in [true, false] {
            // a follower of the donor's length, and one whose only new row is the row at the cut
            for total in [TOTAL, c.len + 1] {
                let mut prompt = donor[..total].to_vec();
                if !same_token {
                    for t in &mut prompt[c.len..] {
                        *t = (*t + 5) % (VOCAB as u32 - 1);
                    }
                }
                let tag =
                    format!("cut {}, {} token at it, {total} tokens", c.len, if same_token { "the donor's" } else { "another" });
                let (first, _) = prefill(&mut m, &mut a, 1, &prompt, 0, &[], CHUNK);
                let cold = head(&mut m, 1, &prompt, first);
                m.end_slot(1);
                // the comparison can see a missing row and the donor's row
                assert!(cold.rows[c.len].iter().any(|&b| b != 0), "{tag}: the cold row is all zero");
                assert_eq!(cold.rows[c.len] == donor_head.rows[c.len], same_token, "{tag}: the row at the cut follows its token");

                prefix::restore(&mut m, &a, 0, &c.handle, c.len).unwrap();
                let (first, _) = prefill(&mut m, &mut a, 0, &prompt, c.len, &[], CHUNK);
                let hit = head(&mut m, 0, &prompt, first);
                m.end_slot(0);
                assert_eq!(hit.first, cold.first, "{tag}: the trunk's token");
                if hit != cold {
                    wrong.push(format!(
                        "{tag}: first differing row {:?}, pooled key {:?}, ring row {:?}, drafts {:?} (cold {:?})",
                        first_diff(&hit.rows, &cold.rows),
                        first_diff(&hit.pooled, &cold.pooled),
                        first_diff(&hit.ring, &cold.ring),
                        hit.drafts,
                        cold.drafts
                    ));
                }
            }
        }
    }
    for c in captured {
        prefix::release(&mut m, &mut a, c.handle).unwrap();
    }
    assert_eq!(a.free_count(), CUTS.len(), "a snapshot slot leaked");
    assert!(wrong.is_empty(), "the MTP head's state after a hit is not a cold prefill's:\n{}", wrong.join("\n"));
}

#[test]
#[cfg_attr(rexl3_no_cuda, ignore = "requires CUDA GPU")]
fn a_hit_on_a_snapshot_taken_inside_a_chunk_leaves_the_mtp_head_as_a_cold_prefill_does() {
    assert!(device_available(), "requires CUDA GPU");
    check(true);
}

#[test]
#[cfg_attr(rexl3_no_cuda, ignore = "requires CUDA GPU")]
fn a_hit_on_a_snapshot_taken_at_the_end_of_a_slice_leaves_the_mtp_head_as_a_cold_prefill_does() {
    assert!(device_available(), "requires CUDA GPU");
    check(false);
}
