//! Inkling-2-Mini fidelity against the BF16 oracle: the lane's loss measurement and its quality reference. Over the oracle's held-out
//! tokens it scores every position's full-vocabulary logits (KL in nats: mean, p50, p95, max and the per-position series; cosine; top-1
//! agreement; the next-token NLL of both engines and their delta) and writes the figures to a JSON file. It records; it does not pass or
//! fail on the numbers. The structural asserts (token count, oracle size, finite logits) are what make the harness wrong or right.
//!
//! The prompt rows run with `all_rows`, so every row's logits come from the prompt arithmetic (`PassKind::Prompt`) in pieces of
//! the model's own cap, read back after each piece.
//!
//! `REXL3_INKLING2_DIR=<pack> REXL3_INKLING2_ORACLE_DIR=<oracle-bf16-v5> [REXL3_INKLING2_FIDELITY_OUT=<json>] cargo test --release
//! --locked -p gb-model --test inkling2_loop_fidelity -- --ignored --nocapture --test-threads=1`
use gb_model::families::inkling2_loop::alloc::{KvMode, Scratch, State};
use gb_model::families::inkling2_loop::config::Inkling2Config;
use gb_model::families::inkling2_loop::device::DeviceWeights;
use gb_model::families::inkling2_loop::inventory;
use gb_model::families::inkling2_loop::model::{Inkling2Model, PassKind};
use gb_model::families::inkling2_loop::weights::Inkling2Weights;
use gb_model::families::inkling2_loop::SIDECAR;
use std::path::{Path, PathBuf};

fn model(dir: &Path, max_ctx: usize) -> Result<Inkling2Model, String> {
    let cfg = Inkling2Config::from_dir(dir)?;
    let main = inventory::read_main(dir)?;
    let sidecar_path = dir.join(SIDECAR);
    let sidecar = if sidecar_path.is_file() { Some(inventory::read_shard(&sidecar_path)?) } else { None };
    let meta = Inkling2Weights::new(&cfg, dir, main, sidecar)?;
    let cfg = meta.config().clone();
    let dev = DeviceWeights::load(dir, &meta, false, false).map_err(|e| e.to_string())?;
    let state = State::alloc(&cfg, 1, max_ctx, KvMode::Bf16, false).map_err(|e| e.to_string())?;
    let scratch = Scratch::alloc(&cfg, 512).map_err(|e| e.to_string())?;
    Inkling2Model::new(cfg, dev, state, scratch).map_err(|e| e.to_string())
}

/// A directory an environment variable names; without the variable the test prints `not run` and passes.
fn input_dir(var: &str) -> Option<PathBuf> {
    let d = std::env::var_os(var).map(PathBuf::from);
    if d.is_none() {
        eprintln!("not run: {var} is unset");
    }
    d
}

/// The family's small-pass kernels keep process-global device scratch, so its GPU tests run one at a time in a process.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// Every row's logits for `tokens` in slot 0 from position 0: the prompt arithmetic, pieces of the model's cap, all rows emitting.
fn logits_for_all_rows(m: &mut Inkling2Model, tokens: &[u32]) -> Vec<Vec<f32>> {
    let cap = m.piece_cap();
    let mut rows = Vec::with_capacity(tokens.len());
    let mut start = 0usize;
    while start < tokens.len() {
        let len = cap.min(tokens.len() - start);
        m.forward_slot(0, start, &tokens[start..start + len], &[], 8, true, PassKind::Prompt).expect("a prompt piece");
        rows.extend(m.take_logits_rows(len).expect("the head's logits"));
        start += len;
    }
    assert_eq!(rows.len(), tokens.len(), "one logits row a token");
    rows
}

#[test]
#[ignore = "GPU: needs REXL3_INKLING2_DIR (an Inkling-2-Mini pack) and REXL3_INKLING2_ORACLE_DIR (oracle-bf16-v5)"]
fn inkling2_loop_fidelity_vs_bf16_oracle() {
    let _gpu = gpu_lock();
    let (Some(pack_dir), Some(oracle_dir)) = (input_dir("REXL3_INKLING2_DIR"), input_dir("REXL3_INKLING2_ORACLE_DIR")) else {
        return;
    };
    let out_json = std::env::var_os("REXL3_INKLING2_FIDELITY_OUT")
        .map_or_else(|| PathBuf::from("inkling2-loop-fidelity.json"), PathBuf::from);

    // the oracle: held-out token ids (little-endian i32) and the reference's logits for every position (f32, unpadded vocabulary)
    let raw_ids = std::fs::read(oracle_dir.join("holdout-tokens.i32")).expect("read holdout-tokens.i32");
    assert_eq!(raw_ids.len() % 4, 0, "holdout-tokens.i32: not i32");
    let tokens: Vec<u32> = raw_ids.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32).collect();
    assert!(tokens.len() >= 64, "need >= 64 tokens, got {}", tokens.len());
    let raw_ref = std::fs::read(oracle_dir.join("logits.f32")).expect("read logits.f32");

    let t0 = std::time::Instant::now();
    let mut m = model(&pack_dir, 2048).expect("the model on the pack");
    let load_s = t0.elapsed().as_secs_f64();
    let vocab = m.vocab_size();
    assert_eq!(
        raw_ref.len(),
        tokens.len() * vocab * 4,
        "logits.f32: {} bytes is not {} x {vocab} f32",
        raw_ref.len(),
        tokens.len()
    );
    assert!(tokens.iter().all(|&t| (t as usize) < vocab), "a held-out token is outside the vocabulary");

    let t1 = std::time::Instant::now();
    let got_rows = logits_for_all_rows(&mut m, &tokens);
    let score_s = t1.elapsed().as_secs_f64();

    // the stock family's harness computes these figures the same way (`inkling2_gpu.rs`): position `pos` predicts token `pos + 1`
    let n_pos = tokens.len() - 1;
    let mut sum_kl = 0.0f64;
    let mut kl_series = Vec::with_capacity(n_pos);
    let mut sum_cos = 0.0f64;
    let mut min_cos = 1.0f64;
    let mut top1_hits = 0usize;
    let mut ref_nll_sum = 0.0f64;
    let mut exl3_nll_sum = 0.0f64;
    for pos in 0..n_pos {
        let got = &got_rows[pos];
        assert_eq!(got.len(), vocab);
        let ref_base = pos * vocab * 4;
        let (mut r_max, mut g_max) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        let (mut r_arg, mut g_arg) = (0usize, 0usize);
        let (mut dot, mut nr, mut ng) = (0.0f64, 0.0f64, 0.0f64);
        let mut r_vec = Vec::with_capacity(vocab);
        for v in 0..vocab {
            let off = ref_base + v * 4;
            let rv = f32::from_le_bytes(raw_ref[off..off + 4].try_into().unwrap()) as f64;
            let gv = got[v] as f64;
            assert!(gv.is_finite(), "nonfinite logit at pos={pos} v={v}");
            r_vec.push(rv);
            if rv > r_max {
                r_max = rv;
                r_arg = v;
            }
            if gv > g_max {
                g_max = gv;
                g_arg = v;
            }
            dot += rv * gv;
            nr += rv * rv;
            ng += gv * gv;
        }
        if r_arg == g_arg {
            top1_hits += 1;
        }
        let cos = dot / (nr.sqrt() * ng.sqrt());
        sum_cos += cos;
        min_cos = min_cos.min(cos);
        let (mut r_lse, mut g_lse) = (0.0f64, 0.0f64);
        for v in 0..vocab {
            r_lse += (r_vec[v] - r_max).exp();
            g_lse += (got[v] as f64 - g_max).exp();
        }
        let r_logz = r_max + r_lse.ln();
        let g_logz = g_max + g_lse.ln();
        let mut kl = 0.0f64;
        for v in 0..vocab {
            let lr = r_vec[v] - r_logz;
            let lg = got[v] as f64 - g_logz;
            kl += lr.exp() * (lr - lg);
        }
        let kl = kl.max(0.0);
        sum_kl += kl;
        kl_series.push(kl);
        let nxt = tokens[pos + 1] as usize;
        ref_nll_sum += -(r_vec[nxt] - r_logz);
        exl3_nll_sum += -(got[nxt] as f64 - g_logz);
    }
    // the quality reference's percentiles: the nearest-rank p50 and p95 of the per-position KL, and the tail it keeps an eye on
    let mut sorted_kl = kl_series.clone();
    sorted_kl.sort_by(|a, b| a.total_cmp(b));
    let rank = |q: usize| sorted_kl[((n_pos * q).div_ceil(100)).saturating_sub(1).min(n_pos - 1)];
    let (p50_kl, p95_kl, max_kl) = (rank(50), rank(95), sorted_kl[n_pos - 1]);
    let over_05 = kl_series.iter().filter(|k| **k > 0.05).count();
    let over_10 = kl_series.iter().filter(|k| **k > 0.10).count();
    let worst = kl_series.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
    let report = serde_json::json!({
        "pack_dir": pack_dir.display().to_string(),
        "oracle_dir": oracle_dir.display().to_string(),
        "arithmetic": "PassKind::Prompt, all rows, pieces of the model's cap",
        "load_seconds": load_s,
        "score_seconds": score_s,
        "positions": n_pos,
        "mean_kl_nats": sum_kl / n_pos as f64,
        "p50_kl_nats": p50_kl,
        "p95_kl_nats": p95_kl,
        "max_kl_nats": max_kl,
        "max_kl_position": worst,
        "positions_kl_over_0_05": over_05,
        "positions_kl_over_0_10": over_10,
        "kl_series_nats": kl_series,
        "mean_cosine": sum_cos / n_pos as f64,
        "min_cosine": min_cos,
        "top1_match": top1_hits as f64 / n_pos as f64,
        "bf16_ref_mean_nll": ref_nll_sum / n_pos as f64,
        "rexl3_exl3_mean_nll": exl3_nll_sum / n_pos as f64,
        "nll_delta": (exl3_nll_sum - ref_nll_sum) / n_pos as f64,
    });
    let text = serde_json::to_string_pretty(&report).unwrap() + "\n";
    std::fs::write(&out_json, &text).unwrap_or_else(|e| panic!("write {}: {e}", out_json.display()));
    eprintln!("FIDELITY (inkling2_loop vs BF16 oracle):\n{text}");
    eprintln!(
        "QUALITY REFERENCE: mean KL {:.5} nats (p50 {:.5}, p95 {:.5}, max {:.5} at position {}), {} of {} positions over 0.05, top-1 {:.4}, cosine {:.5}, NLL delta {:+.5}",
        sum_kl / n_pos as f64, p50_kl, p95_kl, max_kl, worst, over_05, n_pos, top1_hits as f64 / n_pos as f64, sum_cos / n_pos as f64,
        (exl3_nll_sum - ref_nll_sum) / n_pos as f64
    );
}
