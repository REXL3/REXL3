//! The cases of tests/flash_next_dflash2.rs on Qwen4-35B-A3B with its DFlash2 draft (16 query over 2 key/value heads, taps of the
//! attention input of layers 20, 24, 28, 32 and 36: `families::qwen_flash_next::config::TapRead::NextAttnMix`): drafted == serial
//! on a short prompt and on one past the sparse-attention threshold and the draft's window, at depths 7 and 3; two sequences in
//! one round; a prefix snapshot keeps the draft's window. All `#[ignore]` and env-gated: `REXL3_QWEN4_DIR` (the target pack),
//! `REXL3_QWEN4_DRAFT_DIR` (the draft pack) and `REXL3_QWEN4_REF` (a directory with `ids_0.u32`, at least 2,401 prompt ids).
//! `REXL3_QWEN4_MIN_TOKENS_PER_ROUND` (1.3) is the usefulness floor; a run on a synthetic pack (tests/qwen4_moe_synth_pack.rs),
//! where only drafted == serial means anything, sets it to 0.
//!
//! Two more read the quantization lane's reference rows (`REXL3_QWEN4_DRAFT_EVAL`: a directory with `gen.json`, a list of
//! `{name, prompt_len, ids}` chat rows continued by the reference model, and `rows/row<N>.safetensors`, a reference forward of
//! each with `attn_in.L`, `hc_out.L`): the engine's taps against the reference's states, and the acceptance length by the
//! offline evaluation's definition.
//!
//! ```text
//! REXL3_QWEN4_DIR=<pack> REXL3_QWEN4_DRAFT_DIR=<draft> REXL3_QWEN4_REF=<dir with ids_0.u32> \
//!   cargo test --release -p gb-model --test qwen4_moe_dflash2 -- --ignored --nocapture --test-threads=1
//! ```
/// The target pack, the draft and the directory with `ids_0.u32`.
const ENV: [&str; 3] = ["REXL3_QWEN4_DIR", "REXL3_QWEN4_DRAFT_DIR", "REXL3_QWEN4_REF"];
/// No planning figure is pinned until a pack is qualified.
const SUB_HEAD_MIB: Option<u64> = None;
/// Tokens a round the draft must reach (the Flash-Next pair's floor until this pair has its own measured one).
fn min_tokens_per_round() -> f64 {
    std::env::var("REXL3_QWEN4_MIN_TOKENS_PER_ROUND").ok().and_then(|v| v.parse().ok()).unwrap_or(1.3)
}
include!("recipe_dflash2/cases.rs");

// ------------------------------------------------------------------ against the reference rows

fn eval_dir() -> Option<PathBuf> {
    let d = std::env::var_os("REXL3_QWEN4_DRAFT_EVAL").map(PathBuf::from);
    if d.is_none() {
        eprintln!("not run: REXL3_QWEN4_DRAFT_EVAL is not set (the reference rows of the draft evaluation)");
    }
    d
}

/// `(name, prompt_len, ids)` of every row of `gen.json`.
fn eval_rows(dir: &std::path::Path) -> Vec<(String, usize, Vec<u32>)> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("gen.json")).unwrap()).unwrap();
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let ids = r["ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
            (r["name"].as_str().unwrap().to_string(), r["prompt_len"].as_u64().unwrap() as usize, ids)
        })
        .collect()
}

/// A bf16 tensor of a safetensors file as f32, with its shape.
fn bf16_tensor(path: &std::path::Path, name: &str) -> (Vec<usize>, Vec<f32>) {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut n = [0u8; 8];
    f.read_exact(&mut n).unwrap();
    let n = u64::from_le_bytes(n);
    let mut head = vec![0u8; n as usize];
    f.read_exact(&mut head).unwrap();
    let head: serde_json::Value = serde_json::from_slice(&head).unwrap();
    let t = head.get(name).unwrap_or_else(|| panic!("{}: no tensor `{name}`", path.display()));
    assert_eq!(t["dtype"], "BF16", "{name}");
    let shape: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
    let (a, b) = (t["data_offsets"][0].as_u64().unwrap(), t["data_offsets"][1].as_u64().unwrap());
    let mut bytes = vec![0u8; (b - a) as usize];
    f.seek(SeekFrom::Start(8 + n + a)).unwrap();
    f.read_exact(&mut bytes).unwrap();
    (shape, bytes.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect())
}

/// `|a - b| / |b|`.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += (*x as f64 - *y as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

/// The tap convention, against the reference forward: for each tapped layer id L the engine's tap band must be nearest to the
/// reference's `attn_in.(L+1)` (the read layer L+1's attention makes of the state after layer L), nearer than to `attn_in.L` and
/// to the mean of the four streams after layer L. The distances are printed (they hold the pack's quantization error: the
/// reference is the bf16 model); the ORDER is asserted for every band of every row read (`REXL3_QWEN4_DRAFT_EVAL_ROWS`, 4).
#[test]
#[ignore]
fn the_taps_are_the_next_layers_attention_read() {
    let (Some(f), Some(dir)) = (fixture(), eval_dir()) else { return };
    let mut m = model(&f);
    let g = m.cfg.member.draft_geom();
    let (h, taps) = (g.hidden, g.tap_layers.len());
    let rows = eval_rows(&dir);
    let n_rows: usize = std::env::var("REXL3_QWEN4_DRAFT_EVAL_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    for (r, (name, _, ids)) in rows.iter().enumerate().take(n_rows) {
        let n = ids.len().min(CHUNK);
        prefill(&mut m, 0, &ids[..n]);
        let ours: Vec<f32> = m.dflash_tap_rows(n).unwrap().iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        m.flush().unwrap();
        let file = dir.join("rows").join(format!("row{r}.safetensors"));
        for (t, &layer) in g.tap_layers.iter().enumerate() {
            let band: Vec<f32> = (0..n).flat_map(|p| ours[(p * taps + t) * h..(p * taps + t + 1) * h].iter().copied()).collect();
            let (shape, next) = bf16_tensor(&file, &format!("attn_in.{}", layer + 1));
            assert!(shape[0] >= n && shape[1] == h, "attn_in.{}: {shape:?}", layer + 1);
            let (_, same) = bf16_tensor(&file, &format!("attn_in.{layer}"));
            let (_, streams) = bf16_tensor(&file, &format!("hc_out.{layer}"));
            let mean: Vec<f32> =
                (0..n * h).map(|i| (0..4).map(|s| streams[(i / h * 4 + s) * h + i % h]).sum::<f32>() / 4.0).collect();
            let (d_next, d_same, d_mean) = (rel(&band, &next[..n * h]), rel(&band, &same[..n * h]), rel(&band, &mean));
            eprintln!(
                "{name} tap {t} (layer id {layer}): distance to attn_in.{} {d_next:.4}, to attn_in.{layer} {d_same:.4}, to the stream mean after {layer} {d_mean:.4}",
                layer + 1
            );
            assert!(d_next < d_same && d_next < d_mean, "{name} tap {t}: the tap is not the next layer's attention read");
        }
    }
    eprintln!("ran: {} rows, {taps} taps each", n_rows.min(rows.len()));
}

/// Acceptance length by the offline evaluation's definition, on its rows: output tokens / verify steps, teacher-forced along the
/// reference's continuation, a step = the anchor and 7 drafts, drafts accepted while they equal the row's next tokens, the step
/// emits accepted + 1, steps with fewer than 7 row tokens left are not run. The draft's context is the taps of the positions
/// BEFORE the anchor (the anchor has not run through the target when the draft is asked: the evaluation's "context < anchor"
/// column). Two walks are measured: whole walks (margin cutoff 0, the evaluation's walk) and the served greedy walk (cutoff at
/// the first selector margin below 2), for which the verify rows a token cost is printed too. Nothing is asserted.
#[test]
#[ignore]
fn acceptance_length_on_the_reference_rows() {
    let (Some(f), Some(dir)) = (fixture(), eval_dir()) else { return };
    let mut m = model(&f);
    let rows = eval_rows(&dir);
    // `REXL3_QWEN4_DRAFT_EVAL_MARGINS` (a comma list) replaces the two walks with a sweep of the cutoff
    let margins: Vec<f32> = std::env::var("REXL3_QWEN4_DRAFT_EVAL_MARGINS")
        .map(|v| v.split(',').map(|x| x.trim().parse().expect("a margin")).collect())
        .unwrap_or_else(|_| vec![0.0, 2.0]);
    for margin in margins {
        let label = match margin {
            x if x == 0.0 => "whole walks".to_string(),
            x if x == 2.0 => "served walk (margin 2)".to_string(),
            x => format!("margin {x}"),
        };
        m.set_dflash_min_margin(margin);
        let mut groups: std::collections::BTreeMap<String, (usize, usize, usize)> = Default::default();
        for (name, prompt_len, ids) in &rows {
            let (mut out, mut steps, mut drafted) = (0usize, 0usize, 0usize);
            prefill(&mut m, 0, &ids[..*prompt_len]);
            let mut p = *prompt_len;
            while p + 8 <= ids.len() {
                assert!(m.dflash_ready(0, p + 1), "{name}: the draft's context must follow position {p}");
                let d = m.dflash_draft(&[DflashAsk { slot: 0, tokens: &ids[..=p], depth: 7, sampling: None }]).unwrap().remove(0);
                let acc = d.iter().zip(&ids[p + 1..]).take_while(|(a, b)| a == b).count();
                window_argmax(&mut m, &[(0, ids[p..=p + acc].to_vec(), p)]);
                m.commit(0, acc + 1);
                (out, steps, drafted, p) = (out + acc + 1, steps + 1, drafted + d.len(), p + acc + 1);
            }
            m.flush().unwrap();
            // `math-00` and `math-01-off` (reasoning off) are the kinds `math` and `math off`
            let kind = name.split('-').next().unwrap_or(name);
            let group = if name.ends_with("-off") { format!("{kind} off") } else { kind.to_string() };
            for key in [group, "ALL".to_string()] {
                let e = groups.entry(key).or_default();
                *e = (e.0 + out, e.1 + steps, e.2 + drafted);
            }
        }
        for (g, (out, steps, drafted)) in &groups {
            eprintln!(
                "{label}: {g}: AL {:.3} ({out} tokens / {steps} steps), {:.2} drafts a step, {:.3} verify rows a token",
                *out as f64 / (*steps).max(1) as f64,
                *drafted as f64 / (*steps).max(1) as f64,
                (*steps + *drafted) as f64 / (*out).max(1) as f64
            );
        }
    }
    eprintln!("ran: {} rows", rows.len());
}
