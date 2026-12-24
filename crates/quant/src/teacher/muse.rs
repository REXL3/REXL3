//! The Muse-Glimmer-1.5 text trunk as a teacher: the BF16 source's logits for token rows, a layer at a time on the device,
//! streamed from the checkpoint. The arithmetic is the one a serving family for this model runs (none is in this repository
//! yet), equation for equation, so its logits are the BF16 reference a pack's served logits are compared with:
//!
//! * embed (bf16 rows) -> weightless RMSNorm at `rms_norm_eps`;
//! * per layer: `x = (1 + w_in) * rms(h)`; `q, k, v, gate` projections; weightless per-head QK-norm (an FP32 ones gamma at
//!   `rms_norm_eps`, as the engine's `attn_prep`); RoPE at the layer's theta on the sliding-window layers only (half-split,
//!   `ops::rope`; the 2,048-token window never truncates a row of at most 2,048 tokens, so plain causal attention is exact);
//!   causal attention in fp64 with scale `qk_scale_factor / sqrt(head_dim)`; the output times `sigmoid(gate)`; `o_proj`;
//!   `h += (1 + w_post_attn) * rms(a)` at `post_norm_eps`; `x2 = (1 + w_pre_ffn) * rms(h)`; SwiGLU; `down_proj`;
//!   `h += (1 + w_post_ffn) * rms(m)` at `post_norm_eps`;
//! * final norm (the raw gamma, no `+ 1`); `lm_head` (bf16 rows); `* output_multiplier`; `20 * tanh(x / 20)` over the
//!   `vocab_size` valid columns (the padded tail the engine masks is not written).
//!
//! `rexl3-quant muse-logits --model DIR --rows FILE --out FILE [--rows-n N]`: the rows file is a safetensors `input_ids` I64
//! `[rows, cols]`; the output is `out` (`f32 [rows * cols, vocab]`, row-major, sequence by sequence) and `out.json` (the ids,
//! the config facts, the shapes). It reads the BF16 source only; nothing is quantized here.

use crate::core::dev::{upload, Gpu, Mat, QuantError, Result};
use crate::gpu::cublas::MathMode;
use crate::source::Source;
use gb_cuda::rt::DevBuf;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

use super::{load_f32, ops};

fn shape(msg: String) -> QuantError {
    QuantError::Shape(msg)
}

fn io(e: std::io::Error) -> QuantError {
    QuantError::Shape(e.to_string())
}

pub struct MuseConfig {
    pub hidden: usize,
    pub layers: usize,
    pub vocab: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub eps: f64,
    pub post_eps: f64,
    pub sliding_window: usize,
    pub rope_theta: Vec<f64>,
    pub qk_scale_factor: f64,
    pub output_multiplier: f64,
    pub softcap: f64,
    pub prefix: String,
}

impl MuseConfig {
    pub fn load(dir: &Path) -> Result<MuseConfig> {
        let s = std::fs::read_to_string(dir.join("config.json")).map_err(io)?;
        let v: Value = serde_json::from_str(&s).map_err(|e| shape(format!("config.json: {e}")))?;
        let t = v.get("text_config").unwrap_or(&v);
        let arch = v.get("architectures").and_then(|a| a.get(0)).and_then(Value::as_str).unwrap_or("?");
        if !arch.starts_with("MuseGlimmer") {
            return Err(shape(format!("architecture {arch} is not Muse-Glimmer")));
        }
        let u = |k: &str| t.get(k).and_then(Value::as_u64).map(|x| x as usize).ok_or_else(|| shape(format!("config: no {k}")));
        let f = |k: &str| t.get(k).and_then(Value::as_f64).ok_or_else(|| shape(format!("config: no {k}")));
        let rope_theta = t
            .get("layer_rope_theta")
            .and_then(Value::as_array)
            .ok_or_else(|| shape("config: no layer_rope_theta".into()))?
            .iter()
            .map(|x| x.as_f64().ok_or_else(|| shape("layer_rope_theta: not a number".into())))
            .collect::<Result<Vec<_>>>()?;
        let c = MuseConfig {
            hidden: u("hidden_size")?,
            layers: u("num_hidden_layers")?,
            vocab: u("vocab_size")?,
            n_q: u("num_attention_heads")?,
            n_kv: u("num_key_value_heads")?,
            head_dim: u("head_dim")?,
            inter: u("intermediate_size")?,
            eps: f("rms_norm_eps")?,
            post_eps: f("post_norm_eps")?,
            sliding_window: u("sliding_window").unwrap_or(2048),
            rope_theta,
            qk_scale_factor: f("qk_scale_factor")?,
            output_multiplier: f("output_multiplier")?,
            softcap: f("final_logit_softcapping")?,
            prefix: if v.get("text_config").is_some() { "model.language_model".into() } else { "model".into() },
        };
        if c.rope_theta.len() != c.layers {
            return Err(shape(format!("config: {} rope thetas for {} layers", c.rope_theta.len(), c.layers)));
        }
        Ok(c)
    }

    fn lp(&self, i: usize) -> String {
        format!("{}.layers.{i}", self.prefix)
    }

    /// RoPE inverse frequencies `1 / theta^(2i / head_dim)`, fp64 rounded to fp32.
    fn inv_freq(&self, theta: f64) -> Vec<f32> {
        let rd = self.head_dim;
        (0..rd / 2).map(|i| (1.0 / theta.powf((2 * i) as f64 / rd as f64)) as f32).collect()
    }
}

/// `ops::rmsnorm` (mode 0) computes `(x * rsqrt(mean(x^2) + eps)) * (1 + w)`: the sandwich norms of Muse take the
/// checkpoint's gamma as stored (`(1 + w) * rms(x)`, the Gemma convention), a weightless norm takes zeros, and the final
/// norm (the raw gamma, no `+ 1`) takes `w - 1`.
fn norm_as_stored(src: &Source, name: &str) -> Result<Mat> {
    let w = src.f32(name).map_err(io)?;
    let n = w.len();
    Mat::from_host(&w, 1, n)
}

fn norm_minus_one(src: &Source, name: &str) -> Result<Mat> {
    let w = src.f32(name).map_err(io)?;
    let w: Vec<f32> = w.iter().map(|v| v - 1.0).collect();
    let n = w.len();
    Mat::from_host(&w, 1, n)
}

fn linear(g: &Gpu, x: &Mat, w: &Mat) -> Result<Mat> {
    if w.cols != x.cols {
        return Err(shape(format!("linear: input {} wide, weight {} x {}", x.cols, w.rows, w.cols)));
    }
    let y = Mat::alloc(x.rows, w.rows)?;
    unsafe { ops::linear(g, x.ptr(), x.rows, x.cols, w.ptr(), w.rows, y.ptr())? };
    Ok(y)
}

fn rms(g: &Gpu, x: &Mat, w: &Mat, eps: f32) -> Result<Mat> {
    let out = Mat::alloc(x.rows, x.cols)?;
    ops::rmsnorm(g, out.ptr(), x.cols, x.ptr(), x.cols, w.ptr(), None, x.rows, x.cols, eps)?;
    Ok(out)
}

fn add(g: &Gpu, a: &Mat, b: &Mat) -> Result<Mat> {
    let out = Mat::alloc(a.rows, a.cols)?;
    crate::core::dev::binary(g, out.ptr(), a.cols, a.ptr(), a.cols, b.ptr(), b.cols, a.rows, a.cols, crate::core::dev::Bin::Add)?;
    Ok(out)
}

/// The logits of the rows in `ids_file` through the BF16 source at `model`, written to `out` as `f32 [rows * cols, vocab]`.
/// `dump`: `(path, layer)` writes the hidden state after `layer` (-1 = after the embedding norm) as `f32 [rows * cols, hidden]`.
pub fn logits(model: &Path, ids_file: &Path, out: &Path, max_rows: Option<usize>, dump: Option<(&Path, i64)>) -> Result<Value> {
    let cfg = MuseConfig::load(model)?;
    let src = Source::open(model).map_err(io)?;
    let rows_src = Source::open(ids_file).map_err(io)?;
    let raw = rows_src.raw("input_ids").map_err(io)?;
    if raw.shape.len() != 2 || raw.dtype != "I64" {
        return Err(shape(format!("input_ids is {} {:?}, expected I64 (rows, cols)", raw.dtype, raw.shape)));
    }
    let (r, c) = (raw.shape[0], raw.shape[1]);
    if c > cfg.sliding_window {
        return Err(shape(format!(
            "rows of {c} tokens exceed the sliding window {}: the teacher's attention is plain causal",
            cfg.sliding_window
        )));
    }
    let n_rows = max_rows.map_or(r, |n| n.min(r));
    let ids: Vec<i32> =
        raw.bytes.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().expect("8 bytes")) as i32).take(n_rows * c).collect();
    if ids.iter().any(|&t| t < 0 || t as usize >= cfg.vocab) {
        return Err(shape("a token id is outside the vocabulary".into()));
    }
    let g = Gpu::new(MathMode::Pedantic)?;
    let h = cfg.hidden;
    let (nq, nkv, hd) = (cfg.n_q, cfg.n_kv, cfg.head_dim);
    let n = n_rows * c;

    // the embedding rows, then the weightless input norm
    let table_name = format!("{}.embed_tokens.weight", cfg.prefix);
    let table_raw = src.raw(&table_name).map_err(io)?;
    if table_raw.dtype != "BF16" {
        return Err(shape(format!("{table_name}: {} (BF16 expected)", table_raw.dtype)));
    }
    let table = DevBuf::from_slice(&table_raw.bytes)?;
    let ids_dev = upload(&ids)?;
    let mut x = Mat::alloc(n, h)?;
    ops::embed_bf16(&g, x.ptr(), table.ptr() as *const u16, ids_dev.ptr() as *const i32, n, h)?;
    g.sync()?;
    drop(table);
    drop(ids_dev);
    let zeros_h = Mat::from_host(&vec![0.0f32; h], 1, h)?; // weightless: the kernel adds 1
    let zeros_d = Mat::from_host(&vec![0.0f32; hd], 1, hd)?;
    let eps = cfg.eps as f32;
    let post_eps = cfg.post_eps as f32;
    let attn_scale = cfg.qk_scale_factor / (hd as f64).sqrt();
    x = rms(&g, &x, &zeros_h, eps)?;
    let write_dump = |x: &Mat, layer: i64| -> Result<()> {
        if let Some((p, l)) = &dump {
            if *l == layer {
                let v = x.to_host(&g)?;
                let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                std::fs::write(p, &bytes).map_err(io)?;
                eprintln!("rexl3 event=muse_teacher_dump layer={layer} rows={} cols={}", x.rows, x.cols);
            }
        }
        Ok(())
    };
    write_dump(&x, -1)?;

    let t0 = std::time::Instant::now();
    for l in 0..cfg.layers {
        let lp = cfg.lp(l);
        let getf = |name: &str| load_f32(&g, &src, &format!("{lp}.{name}.weight"));
        // the attention block: pre-norm, the four projections, weightless QK-norm, RoPE on sliding layers, fp64 causal
        // attention, the sigmoid output gate, o_proj, post-norm, residual add
        let xi = rms(&g, &x, &norm_as_stored(&src, &format!("{lp}.input_layernorm.weight"))?, eps)?;
        let wq = getf("self_attn.q_proj")?;
        let ql = linear(&g, &xi, &wq)?;
        drop(wq);
        // the weightless QK-norm is per head: the projection row `[n, nq * hd]` is `[n * nq, hd]` in memory
        let q = rms(&g, &Mat { buf: ql.buf, rows: n * nq, cols: hd }, &zeros_d, eps)?;
        let wk = getf("self_attn.k_proj")?;
        let kl = linear(&g, &xi, &wk)?;
        drop(wk);
        let k = rms(&g, &Mat { buf: kl.buf, rows: n * nkv, cols: hd }, &zeros_d, eps)?;
        let wv = getf("self_attn.v_proj")?;
        let v = linear(&g, &xi, &wv)?;
        drop(wv);
        let wg = getf("self_attn.gate_proj")?;
        let gate = linear(&g, &xi, &wg)?;
        drop((wg, xi));
        let theta = cfg.rope_theta[l];
        if theta > 0.0 {
            let inv = upload(&cfg.inv_freq(theta))?;
            ops::rope(&g, q.ptr(), n * nq, c, nq, hd, hd, inv.ptr() as *const f32)?;
            ops::rope(&g, k.ptr(), n * nkv, c, nkv, hd, hd, inv.ptr() as *const f32)?;
        }
        let o = Mat::alloc(n, nq * hd)?;
        ops::attn_f64(&g, o.ptr(), q.ptr(), k.ptr(), v.ptr(), [n_rows, c, nq, nkv, hd], attn_scale)?;
        drop((q, k, v));
        ops::mul_sigmoid(&g, o.ptr(), o.ptr(), gate.ptr(), n * nq * hd)?;
        drop(gate);
        let wo = getf("self_attn.o_proj")?;
        let a = linear(&g, &o, &wo)?;
        drop((o, wo));
        let a = rms(&g, &a, &norm_as_stored(&src, &format!("{lp}.post_attention_layernorm.weight"))?, post_eps)?;
        x = add(&g, &x, &a)?;
        drop(a);
        // the MLP block: pre-norm, SwiGLU, down_proj, post-norm, residual add
        let x2 = rms(&g, &x, &norm_as_stored(&src, &format!("{lp}.pre_feedforward_layernorm.weight"))?, eps)?;
        let wgt = getf("mlp.gate_proj")?;
        let wup = getf("mlp.up_proj")?;
        let gt = linear(&g, &x2, &wgt)?;
        let up = linear(&g, &x2, &wup)?;
        drop((wgt, wup, x2));
        let hid = Mat::alloc(n, cfg.inter)?;
        ops::silu_mul(&g, hid.ptr(), hid.cols, gt.ptr(), gt.cols, up.ptr(), up.cols, n, cfg.inter)?;
        drop((gt, up));
        let wdn = getf("mlp.down_proj")?;
        let m = linear(&g, &hid, &wdn)?;
        drop((hid, wdn));
        let m = rms(&g, &m, &norm_as_stored(&src, &format!("{lp}.post_feedforward_layernorm.weight"))?, post_eps)?;
        x = add(&g, &x, &m)?;
        drop(m);
        g.sync()?;
        write_dump(&x, l as i64)?;
        if l % 13 == 0 || l + 1 == cfg.layers {
            eprintln!("rexl3 event=muse_teacher layer={}/{} elapsed_s={:.1}", l + 1, cfg.layers, t0.elapsed().as_secs_f64());
        }
    }
    // the final norm (raw gamma), the head, the output multiplier and the softcap
    x = rms(&g, &x, &norm_minus_one(&src, &format!("{}.norm.weight", cfg.prefix))?, eps)?;
    let head_name = if src.has(&format!("{}.lm_head.weight", cfg.prefix)) {
        format!("{}.lm_head.weight", cfg.prefix)
    } else {
        "lm_head.weight".to_string()
    };
    let whead = load_f32(&g, &src, &head_name)?;
    if whead.rows != cfg.vocab || whead.cols != h {
        return Err(shape(format!("{head_name}: {} x {}, expected {} x {h}", whead.rows, whead.cols, cfg.vocab)));
    }
    let logits = linear(&g, &x, &whead)?;
    drop(whead);
    let mut vals = logits.to_host(&g)?;
    let (mult, cap) = (cfg.output_multiplier as f32, cfg.softcap as f32);
    for v in vals.iter_mut() {
        *v *= mult;
        *v = cap * (*v / cap).tanh();
    }
    drop(logits);
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    drop(vals);
    let mut f = std::fs::File::create(out).map_err(io)?;
    std::io::Write::write_all(&mut f, &bytes).map_err(io)?;
    let info = json!({
        "schema": "rexl3.muse-teacher-logits.v1", "model": model, "rows": ids_file, "out": out,
        "rows_n": n_rows, "cols": c, "vocab": cfg.vocab, "layer_seconds": t0.elapsed().as_secs_f64(),
        "ids": ids,
        "config": {"hidden": h, "layers": cfg.layers, "n_q": nq, "n_kv": nkv, "head_dim": hd, "rms_norm_eps": cfg.eps,
                   "post_norm_eps": cfg.post_eps, "qk_scale_factor": cfg.qk_scale_factor, "attn_scale": attn_scale,
                   "output_multiplier": cfg.output_multiplier, "softcap": cfg.softcap, "sliding_window": cfg.sliding_window},
        "note": "BF16 source logits, a layer at a time; plain causal attention (rows <= the sliding window); softcapped like the engine",
    });
    let side = out.with_extension("json");
    std::fs::write(&side, serde_json::to_string_pretty(&info).unwrap_or_default()).map_err(io)?;
    Ok(info)
}

/// The CLI entry of `muse-logits`: `--model DIR --rows FILE --out FILE [--rows-n N]`.
pub fn command(args: &mut dyn Iterator<Item = String>) -> std::process::ExitCode {
    let (mut model, mut rows, mut out, mut max_rows, mut dump, mut dump_layer) = (None, None, None, None, None, -1i64);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next(),
            "--rows" => rows = args.next(),
            "--out" => out = args.next(),
            "--rows-n" => match positive(args.next()) {
                Some(v) => max_rows = Some(v),
                None => {
                    eprintln!("error: --rows-n needs a positive number");
                    return std::process::ExitCode::FAILURE;
                }
            },
            "--dump" => dump = args.next(),
            "--dump-layer" => match args.next().and_then(|v| v.parse::<i64>().ok()) {
                Some(v) => dump_layer = v,
                None => return fail("--dump-layer needs a number (-1 = after the embedding norm)"),
            },
            other => {
                eprintln!("error: muse-logits: unknown argument {other}");
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    let (Some(model), Some(rows), Some(out)) = (model, rows, out) else {
        eprintln!("error: muse-logits needs --model DIR, --rows FILE and --out FILE");
        return std::process::ExitCode::FAILURE;
    };
    let dump = dump.map(|p| (PathBuf::from(&p), dump_layer));
    match logits(Path::new(&model), Path::new(&rows), Path::new(&out), max_rows, dump.as_ref().map(|(p, l)| (p.as_path(), *l))) {
        Ok(v) => {
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

/// `H = Σ x xᵀ` over the bf16 rows of a capture tap file (row-major `[rows, k]`, the `TapSink`'s format), accumulated as the
/// quantizer's own capture does: an f32 gram a chunk (non-finite rows dropped), the fp64 pairwise tree over the chunks,
/// rounded to f32 once. Written as a safetensors tensor `H` `[k, k]` f32 with the row count in its metadata, the form
/// `rexl3-quant tensor --hessian` reads. The tree keeps up to `log2(chunks) + 1` fp64 partials of `8 k²` bytes alive, so a
/// wide `k` needs a large `--chunk`: 19,968 wide at 4,096 rows a chunk is about 15 GiB.
pub fn hess(rows: &Path, k: usize, out: &Path, chunk: usize, name: &str) -> Result<Value> {
    use super::Capture;
    let bytes = std::fs::metadata(rows).map_err(io)?.len() as usize;
    if k == 0 || bytes % (2 * k) != 0 {
        return Err(shape(format!("{}: {bytes} bytes is not bf16 rows of {k}", rows.display())));
    }
    if chunk == 0 {
        return Err(shape("a chunk of 0 rows".into()));
    }
    let total = bytes / (2 * k);
    let g = Gpu::new(MathMode::Pedantic)?;
    let mut cap = Capture::default();
    let t0 = std::time::Instant::now();
    let mut f = std::fs::File::open(rows).map_err(io)?;
    use std::io::Read;
    let mut raw = vec![0u8; chunk * 2 * k];
    let mut done = 0usize;
    while done < total {
        let n = chunk.min(total - done);
        f.read_exact(&mut raw[..n * 2 * k]).map_err(io)?;
        let dev = DevBuf::from_slice(&raw[..n * 2 * k])?;
        let x = Mat::alloc(n, k)?;
        ops::bf16_to_f32(&g, x.ptr(), dev.ptr() as *const u16, n * k)?;
        g.sync()?;
        drop(dev);
        cap.add(&g, name, x.ptr(), n, k)?;
        drop(x);
        done += n;
    }
    let h = cap.finish(&g)?;
    let (_, (kk, v, count)) = h.into_iter().next().ok_or_else(|| shape("no rows".into()))?;
    debug_assert_eq!(kk, k);
    crate::pack::write_safetensors(
        out,
        &[crate::pack::Part::f32(name.to_string(), vec![k, k], &v)],
        Some(
            [
                ("rows".to_string(), Value::from(count.to_string())),
                ("chunks".to_string(), Value::from(total.div_ceil(chunk).to_string())),
                ("source".to_string(), Value::from(rows.display().to_string())),
                ("arithmetic".to_string(), Value::from("f32 gram a chunk, fp64 pairwise tree, rounded to f32 once")),
            ]
            .into_iter()
            .collect(),
        ),
    )
    .map_err(io)?;
    Ok(json!({"h": out, "k": k, "rows": count, "chunks": total.div_ceil(chunk), "seconds": t0.elapsed().as_secs_f64()}))
}

/// The CLI entry of `hess`: `--rows FILE --k N --out FILE [--chunk ROWS=4096] [--name H]`.
pub fn hess_command(args: &mut dyn Iterator<Item = String>) -> std::process::ExitCode {
    let (mut rows, mut k, mut out, mut chunk, mut name) = (None, None, None, 4096usize, "H".to_string());
    while let Some(a) = args.next() {
        match a.as_str() {
            "--rows" => rows = args.next(),
            "--k" => match positive(args.next()) {
                Some(v) => k = Some(v),
                None => return fail("--k needs a positive number"),
            },
            "--out" => out = args.next(),
            "--chunk" => match positive(args.next()) {
                Some(v) => chunk = v,
                None => return fail("--chunk needs a positive number"),
            },
            "--name" => name = args.next().unwrap_or(name),
            other => return fail(&format!("hess: unknown argument {other}")),
        }
    }
    let (Some(rows), Some(k), Some(out)) = (rows, k, out) else {
        return fail("hess needs --rows FILE, --k N and --out FILE");
    };
    match hess(Path::new(&rows), k, Path::new(&out), chunk, &name) {
        Ok(v) => {
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

/// A command-line count above 0.
fn positive(v: Option<String>) -> Option<usize> {
    v.and_then(|v| v.parse().ok()).filter(|n| *n > 0)
}

fn fail(msg: &str) -> std::process::ExitCode {
    eprintln!("error: {msg}");
    std::process::ExitCode::FAILURE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_count_of_zero_is_refused() {
        let of = |v: &str| positive(Some(v.to_string()));
        assert_eq!((of("4096"), of("0"), of("-1"), of("x"), positive(None)), (Some(4096), None, None, None, None));
        let f = std::env::temp_dir().join(format!("rexl3_muse_hess_{}", std::process::id()));
        std::fs::write(&f, [0u8; 16]).unwrap();
        assert!(hess(&f, 4, &f.with_extension("out"), 0, "H").is_err());
        let _ = std::fs::remove_file(&f);
    }

    #[test]
    fn muse_config_parses_sliding_rope_and_global_nope_layers() {
        let tmp = std::env::temp_dir().join(format!("rexl3_muse_cfg_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let cfg_json = json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {
                "hidden_size": 6656,
                "num_hidden_layers": 4,
                "vocab_size": 202048,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "intermediate_size": 19968,
                "rms_norm_eps": 1e-6,
                "post_norm_eps": 1e-6,
                "qk_scale_factor": 1.0,
                "output_multiplier": 1.0,
                "final_logit_softcapping": 20.0,
                "layer_rope_theta": [10000.0, 10000.0, 10000.0, 0.0]
            }
        });
        std::fs::write(tmp.join("config.json"), serde_json::to_vec(&cfg_json).unwrap()).unwrap();
        let cfg = MuseConfig::load(&tmp).unwrap();
        assert_eq!(cfg.layers, 4);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.rope_theta, vec![10000.0, 10000.0, 10000.0, 0.0]);
        let inv = cfg.inv_freq(10000.0);
        assert_eq!(inv.len(), 64);
        assert!((inv[0] - 1.0).abs() < 1e-6);
        assert!(inv[63] > 0.0 && inv[63] < inv[0]);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
