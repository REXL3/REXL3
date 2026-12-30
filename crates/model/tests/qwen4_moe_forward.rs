//! The Qwen4-35B-A3B forward on a real pack (the Flash-Next engine at this model's widths: `families::qwen_flash_next` with the
//! `qwen4_moe` member). Device tests; each prints `not run:` without its inputs and passes vacuously.
//!
//! ```text
//! REXL3_QWEN4_DIR=<pack> REXL3_QWEN4_ORACLE=<row.safetensors>[,<row.safetensors>...] \
//!   cargo test --release -p gb-model --test qwen4_moe_forward -- --nocapture --test-threads=1
//! ```
//!
//! **Self-consistency** (the pack alone): a tiled prefill leaves the same bits in any chunk grid, with and without an image in the
//! prompt, and a window of several rows equals the same rows decoded one at a time. These say the engine is one function of the tokens; they say nothing about whether
//! it is the model's function.
//!
//! **Against the reference** (`REXL3_QWEN4_ORACLE`: one or more safetensors files of one row each, as the quantization lane's
//! `q4ref.py oracle` writes them from the transformers forward: `input_ids` i64 `[T]`, `top64_ids` i64 `[T, 64]`,
//! `top64_logprobs` f32 `[T, 64]`): at every position, whether the engine's top-1 is the reference's, and the KL divergence from the
//! reference to the engine over the reference's 64 most likely tokens plus a tail bucket for the rest of the vocabulary. The figures are printed
//! for every row; a floor is asserted only when `REXL3_QWEN4_ORACLE_MIN_TOP1` / `REXL3_QWEN4_ORACLE_MAX_KL` say one (a pack's
//! distance from the reference is its bits' business; the engine's is the distance a lossless pack would leave, which is measured
//! against the reference's own bf16-against-fp32 distance, not assumed here).
//!
//! Sizes: `REXL3_QWEN4_PAGES` (64 pages of 256 tokens), `REXL3_QWEN4_CTX` (16384), `REXL3_QWEN4_PREFILL_ROWS` (1024),
//! `REXL3_QWEN4_PROMPT` (1031, the synthetic prompt of the self-consistency tests), `REXL3_QWEN4_ORACLE_PREFILL_UPTO` (positions
//! from here on run as decode windows of `REXL3_QWEN4_ORACLE_WIN` = 8 rows; default: all prefill).

use gb_engine::{Backend, ImageSpan, RowOutput, RowRequest};
use gb_model::families::qwen_flash_next::backend::FlashNextBackend;
use gb_model::families::qwen_flash_next::config::{FlashNextConfig, Geom, Member};
use gb_model::families::qwen_flash_next::model::{FlashNextModel, ModelOptions, WINDOW_ROWS};
use gb_model::forward::{Candidates, PrefillPath};
use gb_model::rows::RowBatch;
use gb_model::vision::ImageFeatures;
use serde_json::Value;
use std::path::{Path, PathBuf};

const CONFIG: &str = include_str!("../../../testdata/qwen4_moe/config.json");

/// The committed config is the member this file is about, and it names the kernel builds the engine runs it on.
#[test]
fn the_committed_config_is_the_qwen4_member_at_its_kernel_builds() {
    let c = FlashNextConfig::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap();
    assert_eq!(c.member, Member::Qwen4Moe);
    c.check_shapes().unwrap();
    let g = c.geom().unwrap();
    assert_ne!(g, Geom::FLASH_NEXT);
    assert_eq!((g.gdn.value_heads(), g.attn.q_heads(), g.attn.kv_heads().count(), g.ple_row), (32, 16, 2, 128));
    assert_eq!((c.full_layers(), c.linear_layers(), c.conv_channels()), (10, 30, 8192));
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn real() -> Option<PathBuf> {
    let Some(dir) = std::env::var("REXL3_QWEN4_DIR").ok().map(PathBuf::from) else {
        eprintln!("not run: REXL3_QWEN4_DIR is not set");
        return None;
    };
    if !dir.join("config.json").exists() {
        eprintln!("not run: {} holds no config.json", dir.display());
        return None;
    }
    if !gb_cuda::device_available() {
        eprintln!("not run: no CUDA device");
        return None;
    }
    Some(dir)
}

fn real_opts() -> ModelOptions {
    ModelOptions {
        slots: 1,
        kv_pages: env_usize("REXL3_QWEN4_PAGES", 64),
        max_context: env_usize("REXL3_QWEN4_CTX", 16_384),
        prefill_rows: env_usize("REXL3_QWEN4_PREFILL_ROWS", 1024),
        warm: false,
        kv_fmt: gb_cuda::qfn_kv::QfnKvFmt::Bf16,
    }
}

fn synthetic_prompt(n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i as u64 * 2_654_435_761) % (vocab as u64 - 16) + 8) as u32).collect()
}

fn chain(slot: usize, first: usize, tokens: &[u32]) -> RowBatch {
    RowBatch::from_requests(&[RowRequest { slot, first_position: first as u64, tokens: tokens.to_vec() }])
}

fn prefill_in_grid(m: &mut FlashNextModel, prompt: &[u32], grid: usize, count: usize) -> Candidates {
    let path = PrefillPath::for_prompt(prompt.len());
    let (mut done, mut last) = (0usize, None);
    while done < prompt.len() {
        let n = grid.min(prompt.len() - done);
        let want = if done + n == prompt.len() { Some(count) } else { None };
        last = m.prefill_chunk(&chain(0, done, &prompt[done..done + n]), path, want).unwrap();
        done += n;
    }
    last.expect("the last chunk was asked for candidates")
}

fn top1(c: &Candidates, row: usize) -> u32 {
    c.ids[row * c.count] as u32
}

/// Self-consistency: the last row's candidate ids and logit bits, and the window after the prefill, do not depend on the grid the
/// prompt was cut into (short of and past the sparse-attention threshold of 2,048 positions).
#[test]
fn a_tiled_prefill_leaves_the_same_bits_in_any_chunk_grid() {
    let Some(dir) = real() else { return };
    let mut m = FlashNextModel::load(&dir, real_opts()).unwrap();
    for total in [env_usize("REXL3_QWEN4_PROMPT", 1031), 2600] {
        assert_eq!(PrefillPath::for_prompt(total), PrefillPath::Tiled);
        let prompt = synthetic_prompt(total, m.vocab_size());
        m.begin_slot(0).unwrap();
        let grid = m.opts.prefill_rows.min(total);
        let whole = prefill_in_grid(&mut m, &prompt, grid, 8);
        let after_whole = m.window_candidates(&chain(0, total, &[top1(&whole, 0)]), 8).unwrap();
        m.commit(0, 1);
        m.flush().unwrap();
        for grid in [3usize, 97, 128, 257] {
            m.begin_slot(0).unwrap();
            let cut = prefill_in_grid(&mut m, &prompt, grid, 8);
            assert_eq!((&cut.ids, &cut.vals), (&whole.ids, &whole.vals), "{total} tokens, grid {grid}: the last row moved");
            let after = m.window_candidates(&chain(0, total, &[top1(&cut, 0)]), 8).unwrap();
            assert_eq!(
                (&after.ids, &after.vals),
                (&after_whole.ids, &after_whole.vals),
                "{total} tokens, grid {grid}: the state differs"
            );
            m.commit(0, 1);
            m.flush().unwrap();
        }
        eprintln!("ran: {total} tokens, identical bits in the last row and the window after it on 5 grids");
    }
}

/// Self-consistency with an image across the end of the dense range (2,048 positions) and text after it: the last row, the windows after it
/// and the MTP head's drafts do not depend on the grid the prompt was cut into. The server cuts prompts smaller while other replies are being
/// written, so a difference here is a reply that changes when other requests run. The image's features are noise: the trunk is the same
/// function of them as of a tower's.
#[test]
fn an_image_prompt_leaves_the_same_bits_in_any_chunk_grid() {
    let Some(dir) = real() else { return };
    let config: Value = serde_json::from_str(CONFIG).unwrap();
    let m = FlashNextModel::load(&dir, real_opts()).unwrap();
    let (vocab, hidden, chunk) = (m.vocab_size(), m.cfg.hidden, m.opts.prefill_rows);
    let mut b = FlashNextBackend::new(m, chunk, 4);
    let (start, grid, total) = (700usize, (40usize, 47usize), 2_900usize);
    let tokens = grid.0 * grid.1;
    let mut prompt = synthetic_prompt(total, vocab);
    prompt[start..start + tokens].fill(config["image_token_id"].as_u64().unwrap() as u32);
    // bf16 noise in about [-0.03, 0.03], the size of a token embedding's elements
    let noise: Vec<u16> = (0..(tokens * hidden) as u64)
        .map(|i| {
            let x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40;
            (((x as f32 / (1u64 << 24) as f32 - 0.5) * 0.06).to_bits() >> 16) as u16
        })
        .collect();
    let features = ImageFeatures { buf: gb_cuda::DevBuf::from_slice(&noise).unwrap(), tokens };
    let images = [ImageSpan { start, tokens, merged: grid, features: std::sync::Arc::new(features), key: 1 }];

    // the last row of the prompt and of 16 one-token windows after it, and the drafts the head makes before each window
    let mut run = |rows: Option<usize>| -> (Vec<RowOutput>, Vec<Vec<u32>>) {
        b.set_prefill_row_limit(rows);
        let (mut done, mut out, mut drafts) = (0usize, Vec::new(), Vec::new());
        while done < total {
            let step = b.prefill_slice(0, &prompt, &images, done, 8);
            assert!(b.take_error().is_none(), "a slice at {done}");
            done = step.done;
            out.extend(step.row);
        }
        assert_eq!(out.len(), 1, "one row, after the last slice");
        let mut history = prompt.clone();
        for _ in 0..16 {
            history.push(out.last().unwrap().ids[0]);
            drafts.push(b.m.mtp_propose(0, &history, 3).unwrap());
            let row =
                RowRequest { slot: 0, tokens: history[history.len() - 1..].to_vec(), first_position: history.len() as u64 - 1 };
            out.push(b.step(&[row], 8).remove(0).remove(0));
            assert!(b.take_error().is_none(), "a window at {}", history.len() - 1);
            b.commit(0, 1);
        }
        (out, drafts)
    };
    let (whole, whole_drafts) = run(None);
    assert!(whole.iter().all(|r| r.values.iter().all(|v| v.is_finite())));
    assert!(whole_drafts.iter().any(|d| !d.is_empty()), "the head drafts after an image");
    for rows in [512usize, 257, 97] {
        let (cut, drafts) = run(Some(rows));
        for (i, (a, c)) in whole.iter().zip(&cut).enumerate() {
            assert!(
                a.bits_eq(c),
                "chunks of {rows}: row {i} after the prompt differs from chunks of {chunk}: {:?} {:?}",
                a.ids,
                c.ids
            );
        }
        assert_eq!(whole_drafts, drafts, "chunks of {rows}: the head drafts something else");
    }
    eprintln!(
        "ran: {total} tokens with an image of {tokens}, identical bits in the last row, 16 windows and their drafts on 4 grids"
    );
}

/// Self-consistency: one window of `n` rows is the same function as `n` one-row windows.
#[test]
fn a_window_of_many_rows_equals_the_same_rows_decoded_one_at_a_time() {
    let Some(dir) = real() else { return };
    let mut m = FlashNextModel::load(&dir, real_opts()).unwrap();
    let total = env_usize("REXL3_QWEN4_PROMPT", 1031);
    let prompt = synthetic_prompt(total, m.vocab_size());
    let rows: Vec<u32> = synthetic_prompt(8, m.vocab_size()).into_iter().map(|t| t / 3 + 11).collect();
    m.begin_slot(0).unwrap();
    let grid = m.opts.prefill_rows.min(total);
    prefill_in_grid(&mut m, &prompt, grid, 1);
    let wide = m.window_candidates(&chain(0, total, &rows), 8).unwrap();
    m.commit(0, rows.len());
    m.flush().unwrap();
    m.begin_slot(0).unwrap();
    prefill_in_grid(&mut m, &prompt, grid, 1);
    for (j, &t) in rows.iter().enumerate() {
        let one = m.window_candidates(&chain(0, total + j, &[t]), 8).unwrap();
        m.commit(0, 1);
        let c = wide.count;
        assert_eq!(&one.ids[..c], &wide.ids[j * c..(j + 1) * c], "row {j}: candidate ids");
        assert_eq!(&one.vals[..c], &wide.vals[j * c..(j + 1) * c], "row {j}: logit bits");
    }
    m.flush().unwrap();
    eprintln!("ran: a window of {} rows equals the rows decoded one at a time, bit for bit", rows.len());
}

// ------------------------------------------------------------------ the reference

/// One tensor of a safetensors file: `(dtype, shape, bytes)`.
fn tensor(path: &Path, name: &str) -> (String, Vec<usize>, Vec<u8>) {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut n = [0u8; 8];
    f.read_exact(&mut n).unwrap();
    let n = u64::from_le_bytes(n);
    assert!(n < 64 << 20, "{}: a {n}-byte header", path.display());
    let mut head = vec![0u8; n as usize];
    f.read_exact(&mut head).unwrap();
    let head: Value = serde_json::from_slice(&head).unwrap();
    let t = head.get(name).unwrap_or_else(|| panic!("{}: no tensor `{name}`", path.display()));
    let shape: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
    let (a, b) = (t["data_offsets"][0].as_u64().unwrap(), t["data_offsets"][1].as_u64().unwrap());
    let mut bytes = vec![0u8; (b - a) as usize];
    f.seek(SeekFrom::Start(8 + n + a)).unwrap();
    f.read_exact(&mut bytes).unwrap();
    (t["dtype"].as_str().unwrap().to_string(), shape, bytes)
}

fn i64s(path: &Path, name: &str, shape: &[usize]) -> Vec<i64> {
    let (dtype, s, b) = tensor(path, name);
    assert_eq!((dtype.as_str(), s.as_slice()), ("I64", shape), "{name}");
    b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn bf16(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Where the engine leaves the reference, layer by layer: the residual streams after every trunk layer of a prefill of the row's
/// first `REXL3_QWEN4_ORACLE_STATE_ROWS` (256) positions against the reference's `state.L` (fp32 `[T, 4 * 2048]`), as the relative
/// distance `|ours - theirs| / |theirs|` over those rows. Printed for every layer (a jump localizes a fault; a smooth rise is
/// accumulated rounding: the reference's own bf16-against-fp32 distance rises from about 1.5% to 10-15%). Nothing is asserted.
#[test]
fn the_streams_follow_the_reference_layer_by_layer() {
    use gb_model::families::qwen_flash_next::model::StateProbe;
    let Some(dir) = real() else { return };
    let Ok(list) = std::env::var("REXL3_QWEN4_ORACLE") else {
        eprintln!("not run: REXL3_QWEN4_ORACLE is not set (a row file of the reference forward)");
        return;
    };
    let file = Path::new(list.split(',').next().unwrap());
    let (_, shape, raw) = tensor(file, "input_ids");
    let ids: Vec<u32> = raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect();
    let mut m = FlashNextModel::load(&dir, real_opts()).unwrap();
    let n = env_usize("REXL3_QWEN4_ORACLE_STATE_ROWS", 256).min(shape[0]).min(m.opts.prefill_rows);
    let layers = m.cfg.layers;
    m.state_probe = Some(StateProbe { layers: (0..layers).collect(), states: Vec::new() });
    m.begin_slot(0).unwrap();
    m.prefill_chunk(&chain(0, 0, &ids[..n]), PrefillPath::for_prompt(n), None).unwrap();
    m.flush().unwrap();
    let probe = m.state_probe.take().unwrap();
    assert_eq!(probe.states.len(), layers);
    let width = m.cfg.hc_streams * m.cfg.hidden;
    for (layer, ours) in &probe.states {
        let (dtype, shape, raw) = tensor(file, &format!("state.{layer}"));
        assert_eq!((dtype.as_str(), shape[1]), ("F32", width), "state.{layer}");
        let (mut num, mut den) = (0f64, 0f64);
        for (o, c) in ours.iter().zip(raw.chunks_exact(4)).take(n * width) {
            let t = f32::from_le_bytes(c.try_into().unwrap()) as f64;
            num += (*o as f64 - t).powi(2);
            den += t * t;
        }
        eprintln!("layer {layer:2}: relative distance of the streams from the reference {:.4}", (num / den.max(1e-30)).sqrt());
    }
    eprintln!("ran: {layers} layers over {n} positions of {}", file.display());
}

/// Position bands of the per-position readout: this model's forward amplifies a perturbation along the sequence, so the early
/// positions are the clean signal of an engine fault and the mean over a whole row is mostly amplification.
const BANDS: [(usize, usize); 5] = [(0, 32), (32, 128), (128, 512), (512, 1024), (1024, usize::MAX)];
/// Per band: every position's (top-1 agrees, KL).
type ByPosition = [Vec<(bool, f64)>; 5];

fn print_bands(name: &str, by: &mut ByPosition) {
    for (&(a, b), v) in BANDS.iter().zip(by.iter_mut()).filter(|(_, v)| !v.is_empty()) {
        v.sort_by(|x, y| x.1.total_cmp(&y.1));
        let n = v.len();
        let upto = if b == usize::MAX { "end".to_string() } else { b.to_string() };
        eprintln!(
            "ran: against {name}, positions {a}..{upto} ({n}): top-1 {:.4}, KL mean {:.5} p50 {:.5} p95 {:.5}",
            v.iter().filter(|x| x.0).count() as f64 / n as f64,
            v.iter().map(|x| x.1).sum::<f64>() / n as f64,
            v[n / 2].1,
            v[(n * 95 / 100).min(n - 1)].1
        );
    }
}

/// One row against a reference: `(top-1 agreements, sum of KL, positions)`; prints the row's figures and files every position
/// under its band of `by`.
#[allow(clippy::too_many_arguments)]
fn compare_row(
    m: &mut FlashNextModel,
    label: &str,
    ids: &[u32],
    want: &[i64],
    logp: &[f64],
    win: usize,
    ours: &mut [u16],
    by: &mut ByPosition,
) -> (usize, f64, usize) {
    let (n, vocab) = (ids.len(), m.vocab_size());
    assert!(n <= m.opts.max_context, "{label}: {n} tokens past REXL3_QWEN4_CTX");
    assert_eq!((want.len(), logp.len()), (n * 64, n * 64), "{label}");
    let upto = env_usize("REXL3_QWEN4_ORACLE_PREFILL_UPTO", n).min(n);
    let path = PrefillPath::for_prompt(upto.max(1));
    let grid = m.opts.prefill_rows;
    let (mut agree, mut kl_sum, mut kls) = (0usize, 0f64, Vec::with_capacity(n));
    m.begin_slot(0).unwrap();
    let mut at = 0usize;
    while at < n {
        let window = at >= upto;
        let end = if window { (at + win).min(n) } else { (at + grid).min(upto) };
        let b = chain(0, at, &ids[at..end]);
        if window {
            m.window_candidates(&b, 1).unwrap();
        } else {
            m.prefill_chunk(&b, path, None).unwrap();
        }
        let mut r = 0usize;
        while r < end - at {
            let k = WINDOW_ROWS.min(end - at - r);
            m.last_rows_logits(r, k, ours).unwrap();
            for j in 0..k {
                let p = at + r + j;
                let row = &ours[j * vocab..(j + 1) * vocab];
                let best = (0..vocab).max_by(|&a, &b| bf16(row[a]).total_cmp(&bf16(row[b]))).unwrap();
                let hit = best as i64 == want[p * 64];
                agree += hit as usize;
                // KL(reference || engine) over the reference's 64 most likely tokens plus a tail bucket (everything else), the
                // quantization lane's figure (`kl_check.kl_topk`): the reference's log-probabilities are over its whole vocabulary,
                // ours come from a softmax over the whole row
                let zmax = bf16(row[best]) as f64;
                let lse = zmax + row.iter().map(|&v| (bf16(v) as f64 - zmax).exp()).sum::<f64>().ln();
                let lp = &logp[p * 64..(p + 1) * 64];
                let (mut kl, mut p_in, mut q_in) = (0f64, 0f64, 0f64);
                for i in 0..64 {
                    let lq = bf16(row[want[p * 64 + i] as usize]) as f64 - lse;
                    kl += lp[i].exp() * (lp[i] - lq);
                    p_in += lp[i].exp();
                    q_in += lq.exp();
                }
                let (p_tail, q_tail) = ((1.0 - p_in).max(0.0), (1.0 - q_in).max(1e-12));
                if p_tail > 1e-12 {
                    kl += p_tail * (p_tail.ln() - q_tail.ln());
                }
                kl_sum += kl;
                kls.push(kl);
                by[BANDS.iter().position(|&(a, b)| (a..b).contains(&p)).unwrap()].push((hit, kl));
            }
            r += k;
        }
        if window {
            m.commit(0, end - at);
        }
        at = end;
    }
    m.flush().unwrap();
    kls.sort_by(f64::total_cmp);
    eprintln!(
        "{label}: {n} positions ({upto} prefilled, the rest in windows of {win}): top-1 {agree}/{n} = {:.4}; KL over the reference's top-64 + tail mean {:.5} p50 {:.5} p95 {:.5}",
        agree as f64 / n as f64,
        kl_sum / n as f64,
        kls[n / 2],
        kls[(n * 95 / 100).min(n - 1)]
    );
    (agree, kl_sum, n)
}

/// The engine against the transformers reference, position by position (see the file comment for what is compared and asserted).
/// Two reference layouts are read: `REXL3_QWEN4_ORACLE` (one row a file: `input_ids`, `top64_ids`, `top64_logprobs` f32; the bf16
/// forward) and `REXL3_QWEN4_FLOOR` with `REXL3_QWEN4_FLOOR_ROWS` (the fp32 forward of the quantization lane's evaluation rows:
/// `ids.R` i64 and `logp.R` f64 `[2048, 64]` a row, the rows file's `input_ids` `[rows, 2048]` and `lengths`; the first
/// `REXL3_QWEN4_FLOOR_N` = 4 rows are run). The bf16 and fp32 references differ from each other, so the two are reported apart.
#[test]
fn the_engine_agrees_with_the_reference_at_every_position() {
    let Some(dir) = real() else { return };
    let (oracle, floor) = (std::env::var("REXL3_QWEN4_ORACLE").ok(), std::env::var("REXL3_QWEN4_FLOOR").ok());
    if oracle.is_none() && floor.is_none() {
        eprintln!("not run: neither REXL3_QWEN4_ORACLE nor REXL3_QWEN4_FLOOR is set (a reference forward)");
        return;
    }
    let min_top1: Option<f64> = std::env::var("REXL3_QWEN4_ORACLE_MIN_TOP1").ok().and_then(|v| v.parse().ok());
    let max_kl: Option<f64> = std::env::var("REXL3_QWEN4_ORACLE_MAX_KL").ok().and_then(|v| v.parse().ok());
    let win = env_usize("REXL3_QWEN4_ORACLE_WIN", 8).clamp(1, WINDOW_ROWS);
    let mut m = FlashNextModel::load(&dir, real_opts()).unwrap();
    let mut ours = vec![0u16; WINDOW_ROWS * m.vocab_size()];
    let mut totals = Vec::new();
    if let Some(list) = oracle {
        let (mut agree, mut kl, mut n_all) = (0usize, 0f64, 0usize);
        let mut by = ByPosition::default();
        for file in list.split(',').map(Path::new) {
            let (dtype, shape, raw) = tensor(file, "input_ids");
            assert_eq!((dtype.as_str(), shape.len()), ("I64", 1), "input_ids");
            let n = shape[0];
            let ids: Vec<u32> = raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect();
            let want = i64s(file, "top64_ids", &[n, 64]);
            let (dtype, shape, raw) = tensor(file, "top64_logprobs");
            assert_eq!((dtype.as_str(), shape.as_slice()), ("F32", &[n, 64][..]), "top64_logprobs");
            let logp: Vec<f64> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect();
            let (a, k, c) = compare_row(&mut m, &file.display().to_string(), &ids, &want, &logp, win, &mut ours, &mut by);
            (agree, kl, n_all) = (agree + a, kl + k, n_all + c);
        }
        print_bands("the bf16 reference", &mut by);
        totals.push(("the bf16 reference", agree, kl, n_all));
    }
    if let Some(file) = floor {
        let file = Path::new(&file);
        let rows = std::env::var("REXL3_QWEN4_FLOOR_ROWS").expect("REXL3_QWEN4_FLOOR_ROWS: the rows the fp32 reference ran");
        let rows = Path::new(&rows);
        let (dtype, shape, raw) = tensor(rows, "input_ids");
        assert_eq!((dtype.as_str(), shape.len()), ("I64", 2), "input_ids of the rows file");
        let (count, width) = (shape[0], shape[1]);
        let lengths = i64s(rows, "lengths", &[count]);
        let (mut agree, mut kl, mut n_all) = (0usize, 0f64, 0usize);
        let mut by = ByPosition::default();
        for r in 0..env_usize("REXL3_QWEN4_FLOOR_N", 4).min(count) {
            let n = (lengths[r] as usize).min(width);
            let ids: Vec<u32> = raw[r * width * 8..(r * width + n) * 8]
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32)
                .collect();
            let want = i64s(file, &format!("ids.{r}"), &[width, 64]);
            let (dtype, shape, lraw) = tensor(file, &format!("logp.{r}"));
            assert_eq!((dtype.as_str(), shape.as_slice()), ("F64", &[width, 64][..]), "logp.{r}");
            let logp: Vec<f64> = lraw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
            let (a, k, c) =
                compare_row(&mut m, &format!("fp32 row {r}"), &ids, &want[..n * 64], &logp[..n * 64], win, &mut ours, &mut by);
            (agree, kl, n_all) = (agree + a, kl + k, n_all + c);
        }
        print_bands("the fp32 reference", &mut by);
        totals.push(("the fp32 reference", agree, kl, n_all));
    }
    for (name, agree, kl, n_all) in totals {
        let (top1_rate, kl_mean) = (agree as f64 / n_all as f64, kl / n_all as f64);
        eprintln!(
            "ran: against {name}, ALL {n_all} positions: top-1 {top1_rate:.4}, mean KL over the reference's top-64 + tail {kl_mean:.5}"
        );
        if let Some(floor) = min_top1 {
            assert!(top1_rate >= floor, "{name}: top-1 agreement {top1_rate:.4} below {floor}");
        }
        if let Some(ceil) = max_kl {
            assert!(kl_mean <= ceil, "{name}: mean KL {kl_mean:.5} above {ceil}");
        }
    }
}

/// Wall-clock speeds of the model alone (no server, no sampling, no draft), for the scorecard and as the nsys target: a cold prefill
/// of the evaluation rows laid end to end (`REXL3_QWEN4_BENCH_PROMPT` tokens, 8,192; chunks of `REXL3_QWEN4_PREFILL_ROWS`), then
/// `REXL3_QWEN4_BENCH_STEPS` (128) serial decode steps, then windows of 8 rows. Each phase is timed between two device syncs
/// (`flush` + stream sync) after one untimed warm pass of the same shape. `REXL3_QWEN4_BENCH_PHASE` = `prefill` | `decode` runs one
/// phase only (an nsys capture of that phase); `REXL3_QWEN4_BENCH_MOE_LEGACY=1` runs the window experts on their other launch
/// scheme. Needs `REXL3_QWEN4_FLOOR_ROWS` (the rows file) for real token ids.
#[test]
#[ignore]
fn bench_prefill_and_decode() {
    let Some(dir) = real() else { return };
    let rows = std::env::var("REXL3_QWEN4_FLOOR_ROWS").expect("REXL3_QWEN4_FLOOR_ROWS: the rows file, for real token ids");
    let (_, shape, raw) = tensor(Path::new(&rows), "input_ids");
    let all: Vec<u32> = raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect();
    let n = env_usize("REXL3_QWEN4_BENCH_PROMPT", 8192).min(shape[0] * shape[1]);
    let steps = env_usize("REXL3_QWEN4_BENCH_STEPS", 128);
    let phase = std::env::var("REXL3_QWEN4_BENCH_PHASE").unwrap_or_default();
    // A/B of the window experts' two gate/up launch schemes (the same bits): `REXL3_QWEN4_BENCH_MOE_LEGACY=1` takes the
    // global-partial kernels (more, smaller blocks) for the whole run
    if std::env::var("REXL3_QWEN4_BENCH_MOE_LEGACY").as_deref() == Ok("1") {
        gb_cuda::fmoe::set_legacy(true);
        eprintln!("window experts: the global-partial gate/up kernels (legacy scheme)");
    }
    let mut m = FlashNextModel::load(&dir, real_opts()).unwrap();
    assert!(n + 2 * steps * 9 <= m.opts.max_context, "REXL3_QWEN4_CTX is too small for {n} prompt tokens and the decode steps");
    let grid = m.opts.prefill_rows;
    let sync = |m: &mut FlashNextModel| {
        m.flush().unwrap();
        m.stream.sync().unwrap();
    };
    let prefill = |m: &mut FlashNextModel| -> (u32, f64) {
        m.begin_slot(0).unwrap();
        sync(m);
        let t = std::time::Instant::now();
        let c = prefill_in_grid(m, &all[..n], grid, 1);
        sync(m);
        (top1(&c, 0), t.elapsed().as_secs_f64())
    };
    let (_, cold) = prefill(&mut m);
    let (mut next, warm) = prefill(&mut m);
    eprintln!(
        "prefill of {n} tokens in chunks of {grid}: first pass {:.0} tok/s ({cold:.3} s, weights not yet touched), second pass {:.0} tok/s ({warm:.3} s)",
        n as f64 / cold,
        n as f64 / warm
    );
    if phase == "prefill" {
        return;
    }
    let mut at = n;
    let mut serial = |m: &mut FlashNextModel, count: usize, at: &mut usize, next: &mut u32| -> f64 {
        sync(m);
        let t = std::time::Instant::now();
        for _ in 0..count {
            let c = m.window_candidates(&chain(0, *at, &[*next]), 1).unwrap();
            m.commit(0, 1);
            (*next, *at) = (top1(&c, 0), *at + 1);
        }
        sync(m);
        t.elapsed().as_secs_f64()
    };
    serial(&mut m, 16, &mut at, &mut next);
    let s = serial(&mut m, steps, &mut at, &mut next);
    eprintln!(
        "serial decode at depth {n}: {:.1} tok/s ({:.2} ms a step, {steps} steps)",
        steps as f64 / s,
        1000.0 * s / steps as f64
    );
    for width in [2usize, 4, 8] {
        let toks: Vec<u32> = all[..width].to_vec();
        sync(&mut m);
        let t = std::time::Instant::now();
        for _ in 0..steps / 4 {
            m.window_candidates(&chain(0, at, &toks), 1).unwrap();
            m.commit(0, width);
            at += width;
        }
        sync(&mut m);
        let s = t.elapsed().as_secs_f64() / (steps / 4) as f64;
        eprintln!("window of {width} rows: {:.2} ms a window ({:.2} ms a row)", 1000.0 * s, 1000.0 * s / width as f64);
    }
}
