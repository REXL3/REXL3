//! Wave 5C post-prefill parity probe (ignored; run on the GB10 with the real pack).
//!
//! Loads a Muse-Glimmer pack, builds the prefill shadow selected by `REXL3_PREFILL_SHADOW` (fp8 / hybrid / nvfp4) and,
//! for each tokenized prompt in `PROBE_IN` (JSON: {name: {"ids": [..], "n_gen": N}}), runs the REAL model prefill
//! (`forward_rows_emit` on chunks up to 4608 rows: the same path the server's prefill arm takes) and records the top-10
//! log-probabilities of the next token at the prompt's last position (prefill logits), then greedily decodes `n_gen-1`
//! more tokens (each through `forward_rows_emit` conditioned on the KV cache the prefill wrote), recording top-10
//! log-probabilities at every step. Writes `PROBE_OUT` as JSON for `compare_prefill_probe.py`.
//!
//! Env: REXL3_MUSE_PACK=<pack dir>, PROBE_IN=<json>, PROBE_OUT=<json>, REXL3_PREFILL_SHADOW=fp8|hybrid|nvfp4,
//!      REXL3_FP4_ALGO=heuristic (deterministic cuBLASLt candidate), PROBE_CTX (max context, default 65536).
use gb_cuda::{DevBuf, Stream};
use gb_engine::score::RowRecords;
use gb_model::families::muse_glimmer::alloc::{KvMode, Scratch, State};
use gb_model::families::muse_glimmer::config::MuseGlimmerConfig;
use gb_model::families::muse_glimmer::model::MuseGlimmerModel;
use gb_model::families::muse_glimmer::weights::MuseGlimmerWeights;
use gb_model::pack::Pack;
use std::path::Path;

#[test]
#[ignore]
fn wave5c_prefill_probe() {
    let pack_dir = std::env::var("REXL3_MUSE_PACK").expect("REXL3_MUSE_PACK");
    let in_path = std::env::var("PROBE_IN").expect("PROBE_IN");
    let out_path = std::env::var("PROBE_OUT").expect("PROBE_OUT");
    let ctx: usize = std::env::var("PROBE_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(65536);
    let shadow = std::env::var("REXL3_PREFILL_SHADOW").unwrap_or_else(|_| "fp8".into());
    let shadow = shadow.trim().to_ascii_lowercase();

    let dir = Path::new(&pack_dir);
    let cfg = MuseGlimmerConfig::from_dir(dir).expect("config");
    let pack = Pack::open(dir).expect("pack");
    let weights = MuseGlimmerWeights::load(&pack, &cfg, |_d, _t| {}).expect("weights");
    eprintln!("probe: weights loaded hidden={} layers={} vocab={}", cfg.hidden, cfg.layers, cfg.vocab);
    let scratch = Scratch::alloc_with_prefill(&cfg, 128, 4608).expect("scratch");
    let state = State::alloc(&cfg, 1, ctx, KvMode::Q4).expect("state");
    let mut model = MuseGlimmerModel::new(cfg.clone(), weights, state, scratch).expect("model");
    let st = gb_cuda::rt::Stream::new().expect("stream");
    let mode = match shadow.as_str() {
        "hybrid" | "mix" => 2u8,
        "nvfp4" | "fp4" => 1u8,
        _ => 0u8,
    };
    gb_cuda::exl3_linear::prefill_set_mode(mode).expect("set_mode");
    let bytes = match mode {
        2 => model.build_prefill_shadow_hybrid(&st).expect("hybrid shadow"),
        1 => model.build_prefill_shadow_nvfp4(&st).expect("nvfp4 shadow"),
        _ => model.build_prefill_shadow(&st).expect("fp8 shadow"),
    };
    eprintln!("probe: shadow mode={mode} bytes={bytes} gib={:.2}", bytes as f64 / (1u64 << 30) as f64);

    let spec: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&in_path).expect("read PROBE_IN")).expect("parse PROBE_IN");
    if std::env::var("PROBE_DIAG").is_ok() {
        // Numerics diagnostic on real layer-0 weights: single-linear NVFP4 vs FP8 prefill for gate (K=6656) and down
        // (K=19968) on (a) Gaussian activations and (b) SwiGLU-like activations silu(g)*u with g,u ~ N(0, scale).
        use gb_cuda::exl3_linear::Dtype;
        let layer = &model.weights.layers[0];
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for (wname, w) in [("gate", &layer.mlp.gate_proj), ("down", &layer.mlp.down_proj)] {
            let m = 48usize;
            let (k, n) = (w.k, w.n);
            for (aname, swiglu_scale) in [
                ("gauss", 0.0f64),
                ("swiglu1", 1.0f64),
                ("swiglu3", 3.0f64),
                ("swiglu10", 10.0f64),
                ("swiglu30", 30.0f64),
                ("swiglu100", 100.0f64),
            ] {
                let mut xv: Vec<u16> = Vec::with_capacity(m * k);
                for _ in 0..m * k {
                    let v: f64 = if swiglu_scale == 0.0 {
                        next()
                    } else {
                        let g = next() * swiglu_scale;
                        let u = next() * swiglu_scale;
                        let s = g / (1.0 + (-g).exp());
                        s * u
                    };
                    // bf16 bits of v
                    xv.push(((v as f32).to_bits() >> 16) as u16);
                }
                let x = DevBuf::from_slice(&xv).unwrap();
                let mut y8 = DevBuf::zeroed(m * n * 2).unwrap();
                let mut s8 = DevBuf::zeroed(w.prefill_scratch_bytes(m)).unwrap();
                w.forward_prefill_pinned_fp8(&x, &mut y8, m, Dtype::BF16, &mut s8, &st).unwrap();
                let mut yn = DevBuf::zeroed(m * n * 2).unwrap();
                let mut sn = DevBuf::zeroed(gb_cuda::exl3_linear::prefill_nvfp4_scratch_bytes(m, k, n)).unwrap();
                w.forward_prefill_pinned_nvfp4(&x, &mut yn, m, Dtype::BF16, &mut sn, &st).unwrap();
                st.sync().unwrap();
                let a = y8.to_vec::<u16>().unwrap();
                let b = yn.to_vec::<u16>().unwrap();
                let (mut e2, mut r2, mut e2i, mut r2i) = (0f64, 0f64, 0f64, 0f64);
                for (pa, pb) in a.iter().zip(&b) {
                    let fa = f32::from_bits((*pa as u32) << 16) as f64;
                    let fb = f32::from_bits((*pb as u32) << 16) as f64;
                    let d = fa - fb;
                    e2 += d * d;
                    r2 += fa * fa;
                    e2i += d * d;
                    r2i += fb * fb;
                }
                eprintln!(
                    "PROBE_DIAG {wname} {k}x{n} act={aname}: relL2(nv vs fp8)={:.6} relL2(vs nv)={:.6} rms_fp8={:.4} rms_nv={:.4}",
                    (e2 / r2.max(1e-30)).sqrt(),
                    (e2i / r2i.max(1e-30)).sqrt(),
                    (r2 / (m * n) as f64).sqrt(),
                    (r2i / (m * n) as f64).sqrt()
                );
            }
        }
        if std::env::var("PROBE_DIAG_ONLY").is_ok() {
            return;
        }
    }
    if std::env::var("PROBE_DIAG_PIPE").is_ok() {
        // The hybrid MLP pipeline vs the single-linear FP8 reference on real layer-0 weights, m=8.
        use gb_cuda::exl3_linear::Dtype;
        let layer = &model.weights.layers[0];
        let (gate, up, down) = (&layer.mlp.gate_proj, &layer.mlp.up_proj, &layer.mlp.down_proj);
        let m = 8usize;
        let (k, nmid, nout) = (gate.k, gate.n, down.n);
        let to_bf16 = |v: f32| -> u16 {
            let b = v.to_bits();
            ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
        };
        let from_bf16 = |u: u16| f32::from_bits((u as u32) << 16);
        let mut stt = 0x55aa55aa12345678u64;
        let mut next = || {
            stt ^= stt << 13;
            stt ^= stt >> 7;
            stt ^= stt << 17;
            (((stt >> 11) as f64) / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let xv: Vec<u16> = (0..m * k).map(|_| to_bf16(next() as f32 * 2.0)).collect();
        let x = DevBuf::from_slice(&xv).unwrap();
        let mut yg_ref = DevBuf::zeroed(m * nmid * 2).unwrap();
        let mut yu_ref = DevBuf::zeroed(m * nmid * 2).unwrap();
        let mut sgr = DevBuf::zeroed(gate.prefill_scratch_bytes(m)).unwrap();
        gate.forward_prefill_pinned_fp8(&x, &mut yg_ref, m, Dtype::BF16, &mut sgr, &st).unwrap();
        let mut sur = DevBuf::zeroed(up.prefill_scratch_bytes(m)).unwrap();
        up.forward_prefill_pinned_fp8(&x, &mut yu_ref, m, Dtype::BF16, &mut sur, &st).unwrap();
        st.sync().unwrap();
        let gv = yg_ref.to_vec::<u16>().unwrap();
        let uv = yu_ref.to_vec::<u16>().unwrap();
        let mut av: Vec<u16> = Vec::with_capacity(m * nmid);
        for (a, b) in gv.iter().zip(&uv) {
            let g = from_bf16(*a) as f64;
            let u = from_bf16(*b) as f64;
            av.push(to_bf16((g / (1.0 + (-g).exp()) * u) as f32));
        }
        let act = DevBuf::from_slice(&av).unwrap();
        let mut yd_ref = DevBuf::zeroed(m * nout * 2).unwrap();
        let mut sdr = DevBuf::zeroed(down.prefill_scratch_bytes(m)).unwrap();
        down.forward_prefill_pinned_fp8(&act, &mut yd_ref, m, Dtype::BF16, &mut sdr, &st).unwrap();
        // pipe
        let aux = Stream::new_nonblocking().unwrap();
        let plane = nmid * nout;
        let bytes = gb_cuda::exl3_linear::prefill_fp8_pipe_scratch_bytes(m, nmid, nmid, plane, k);
        let mut sc = DevBuf::zeroed(bytes).unwrap();
        gb_cuda::exl3_linear::prefill_fp8_pipe_reset(&mut sc, m, nmid, nmid, plane, k).unwrap();
        let mut yg_p = DevBuf::zeroed(m * nmid * 2).unwrap();
        let mut yu_p = DevBuf::zeroed(m * nmid * 2).unwrap();
        let mut yd_p = DevBuf::zeroed(m * nout * 2).unwrap();
        gate.forward_prefill_pinned_fp8_pipe(Some(up), Some(&x), None, &mut yg_p, m, Dtype::BF16, &mut sc, &st, &aux).unwrap();
        up.forward_prefill_pinned_fp8_pipe(Some(down), Some(&x), None, &mut yu_p, m, Dtype::BF16, &mut sc, &st, &aux).unwrap();
        down.forward_prefill_pinned_fp8_pipe(None, None, Some((&yg_p, &yu_p)), &mut yd_p, m, Dtype::BF16, &mut sc, &st, &aux)
            .unwrap();
        st.sync().unwrap();
        let rel = |a: &DevBuf, b: &DevBuf, n: usize| -> f64 {
            let xa = a.to_vec::<u16>().unwrap();
            let xb = b.to_vec::<u16>().unwrap();
            let (mut e2, mut r2) = (0f64, 0f64);
            for (p, q) in xa.iter().zip(&xb) {
                let fa = from_bf16(*p) as f64;
                let fb = from_bf16(*q) as f64;
                e2 += (fa - fb) * (fa - fb);
                r2 += fa * fa;
            }
            let _ = n;
            (e2 / r2.max(1e-30)).sqrt()
        };
        eprintln!(
            "PROBE_DIAG_PIPE mode={} gate_rel={:.4} up_rel={:.4} down_rel={:.4}",
            mode,
            rel(&yg_p, &yg_ref, m * nmid),
            rel(&yu_p, &yu_ref, m * nmid),
            rel(&yd_p, &yd_ref, m * nout)
        );
        return;
    }
    if std::env::var("PROBE_DIAG_ALL").is_ok() {
        // All 52 layers: SwiGLU activation stats and down_proj NVFP4 vs FP8 rel-L2 on random-input MLP chains.
        use gb_cuda::exl3_linear::Dtype;
        let m = 8usize;
        let to_bf16 = |v: f32| -> u16 {
            let b = v.to_bits();
            let r = b.wrapping_add(0x7fff + ((b >> 16) & 1));
            (r >> 16) as u16
        };
        let from_bf16 = |u: u16| f32::from_bits((u as u32) << 16);
        let mut stt = 0xabcdef0123456789u64;
        let mut next = || {
            stt ^= stt << 13;
            stt ^= stt >> 7;
            stt ^= stt << 17;
            (((stt >> 11) as f64) / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for (li, layer) in model.weights.layers.iter().enumerate() {
            let (gate, up, down) = (&layer.mlp.gate_proj, &layer.mlp.up_proj, &layer.mlp.down_proj);
            let (k, n_mid, n_out) = (gate.k, gate.n, down.n);
            let xv: Vec<u16> = (0..m * k).map(|_| to_bf16(next() as f32 * 2.0)).collect();
            let x = DevBuf::from_slice(&xv).unwrap();
            let mut g_out = DevBuf::zeroed(m * n_mid * 2).unwrap();
            let mut u_out = DevBuf::zeroed(m * n_mid * 2).unwrap();
            let mut sg = DevBuf::zeroed(gate.prefill_scratch_bytes(m)).unwrap();
            gate.forward_prefill_pinned_fp8(&x, &mut g_out, m, Dtype::BF16, &mut sg, &st).unwrap();
            let mut su = DevBuf::zeroed(up.prefill_scratch_bytes(m)).unwrap();
            up.forward_prefill_pinned_fp8(&x, &mut u_out, m, Dtype::BF16, &mut su, &st).unwrap();
            st.sync().unwrap();
            let gv = g_out.to_vec::<u16>().unwrap();
            let uv = u_out.to_vec::<u16>().unwrap();
            let mut av: Vec<u16> = Vec::with_capacity(m * n_mid);
            let (mut amax, mut arms) = (0f32, 0f64);
            for (a, b) in gv.iter().zip(&uv) {
                let g = from_bf16(*a) as f64;
                let u = from_bf16(*b) as f64;
                let v = (g / (1.0 + (-g).exp()) * u) as f32;
                amax = amax.max(v.abs());
                arms += (v as f64) * (v as f64);
                av.push(to_bf16(v));
            }
            let act = DevBuf::from_slice(&av).unwrap();
            let mut yd8 = DevBuf::zeroed(m * n_out * 2).unwrap();
            let mut sd8 = DevBuf::zeroed(down.prefill_scratch_bytes(m)).unwrap();
            down.forward_prefill_pinned_fp8(&act, &mut yd8, m, Dtype::BF16, &mut sd8, &st).unwrap();
            let mut ydn = DevBuf::zeroed(m * n_out * 2).unwrap();
            let mut sdn = DevBuf::zeroed(gb_cuda::exl3_linear::prefill_nvfp4_scratch_bytes(m, n_mid, n_out)).unwrap();
            down.forward_prefill_pinned_nvfp4(&act, &mut ydn, m, Dtype::BF16, &mut sdn, &st).unwrap();
            st.sync().unwrap();
            let a = yd8.to_vec::<u16>().unwrap();
            let b = ydn.to_vec::<u16>().unwrap();
            let (mut e2, mut r2, mut r2n) = (0f64, 0f64, 0f64);
            for (pa, pb) in a.iter().zip(&b) {
                let fa = from_bf16(*pa) as f64;
                let fb = from_bf16(*pb) as f64;
                let d = fa - fb;
                e2 += d * d;
                r2 += fa * fa;
                r2n += fb * fb;
            }
            eprintln!(
                "LAYER {li:2} swiglu rms={:.4} amax={:.2} | down relL2={:.4} rms={:.4}/{:.4}",
                (arms / (m * n_mid) as f64).sqrt(),
                amax,
                (e2 / r2.max(1e-30)).sqrt(),
                (r2 / (m * n_out) as f64).sqrt(),
                (r2n / (m * n_out) as f64).sqrt()
            );
        }
        return;
    }
    if std::env::var("PROBE_DIAG_MLP").is_ok() {
        // Real layer-0 MLP chain with real weights: x -> gate/up (FP8) -> SwiGLU -> down (FP8 vs NVFP4).
        use gb_cuda::exl3_linear::Dtype;
        let layer = &model.weights.layers[0];
        let (gate, up, down) = (&layer.mlp.gate_proj, &layer.mlp.up_proj, &layer.mlp.down_proj);
        let m = 48usize;
        let k = gate.k;
        let n_mid = gate.n;
        let n_out = down.n;
        let mut stt = 0x123456789abcdefu64;
        let mut next = || {
            stt ^= stt << 13;
            stt ^= stt >> 7;
            stt ^= stt << 17;
            (((stt >> 11) as f64) / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let to_bf16 = |v: f32| -> u16 {
            let b = v.to_bits();
            let r = b.wrapping_add(0x7fff + ((b >> 16) & 1));
            (r >> 16) as u16
        };
        let from_bf16 = |u: u16| f32::from_bits((u as u32) << 16);
        let xv: Vec<u16> = (0..m * k).map(|_| to_bf16(next() as f32 * 2.0)).collect();
        let x = DevBuf::from_slice(&xv).unwrap();
        let mut g_out = DevBuf::zeroed(m * n_mid * 2).unwrap();
        let mut u_out = DevBuf::zeroed(m * n_mid * 2).unwrap();
        let mut sg = DevBuf::zeroed(gate.prefill_scratch_bytes(m)).unwrap();
        gate.forward_prefill_pinned_fp8(&x, &mut g_out, m, Dtype::BF16, &mut sg, &st).unwrap();
        let mut su = DevBuf::zeroed(up.prefill_scratch_bytes(m)).unwrap();
        up.forward_prefill_pinned_fp8(&x, &mut u_out, m, Dtype::BF16, &mut su, &st).unwrap();
        st.sync().unwrap();
        let gv = g_out.to_vec::<u16>().unwrap();
        let uv = u_out.to_vec::<u16>().unwrap();
        let mut av: Vec<u16> = Vec::with_capacity(m * n_mid);
        let (mut amax, mut arms, mut big) = (0f32, 0f64, 0usize);
        for (a, b) in gv.iter().zip(&uv) {
            let g = from_bf16(*a) as f64;
            let u = from_bf16(*b) as f64;
            let s = g / (1.0 + (-g).exp()) * u;
            let v = s as f32;
            amax = amax.max(v.abs());
            arms += (v as f64) * (v as f64);
            if v.abs() > 100.0 {
                big += 1;
            }
            av.push(to_bf16(v));
        }
        eprintln!(
            "PROBE_DIAG_MLP swiglu act: rms={:.4} amax={:.2} frac>100={:.4}",
            (arms / (m * n_mid) as f64).sqrt(),
            amax,
            big as f64 / (m * n_mid) as f64
        );
        // per-16-block amax spread (how many blocks would zero the block's small values)
        let act = DevBuf::from_slice(&av).unwrap();
        let mut yd8 = DevBuf::zeroed(m * n_out * 2).unwrap();
        let mut sd8 = DevBuf::zeroed(down.prefill_scratch_bytes(m)).unwrap();
        down.forward_prefill_pinned_fp8(&act, &mut yd8, m, Dtype::BF16, &mut sd8, &st).unwrap();
        let mut ydn = DevBuf::zeroed(m * n_out * 2).unwrap();
        let mut sdn = DevBuf::zeroed(gb_cuda::exl3_linear::prefill_nvfp4_scratch_bytes(m, n_mid, n_out)).unwrap();
        down.forward_prefill_pinned_nvfp4(&act, &mut ydn, m, Dtype::BF16, &mut sdn, &st).unwrap();
        st.sync().unwrap();
        let a = yd8.to_vec::<u16>().unwrap();
        let b = ydn.to_vec::<u16>().unwrap();
        let (mut e2, mut r2, mut r2n) = (0f64, 0f64, 0f64);
        for (pa, pb) in a.iter().zip(&b) {
            let fa = from_bf16(*pa) as f64;
            let fb = from_bf16(*pb) as f64;
            let d = fa - fb;
            e2 += d * d;
            r2 += fa * fa;
            r2n += fb * fb;
        }
        eprintln!(
            "PROBE_DIAG_MLP down NVFP4 vs FP8 on real swiglu act: relL2={:.6} rms_fp8={:.4} rms_nv={:.4}",
            (e2 / r2.max(1e-30)).sqrt(),
            (r2 / (m * n_out) as f64).sqrt(),
            (r2n / (m * n_out) as f64).sqrt()
        );
        return;
    }
    let mut out = serde_json::Map::new();
    for (name, body) in spec.as_object().expect("object") {
        let ids: Vec<u32> = body["ids"].as_array().expect("ids").iter().map(|v| v.as_u64().expect("id") as u32).collect();
        let n_gen: usize = body["n_gen"].as_u64().unwrap_or(32) as usize;
        model.state.clear_slot(0, &cfg, &model.stream).expect("clear slot");
        let chunk_cap = model.scratch.max_rows;
        let mut pos = 0usize;
        let mut steps: Vec<serde_json::Value> = Vec::new();
        let k = 10usize;
        let mut gen = 0usize;
        let mut next_tok: u32 = 0;
        while pos < ids.len() {
            let end = (pos + chunk_cap).min(ids.len());
            let rows: Vec<(usize, usize, u32)> = ids[pos..end].iter().enumerate().map(|(i, &t)| (0usize, pos + i, t)).collect();
            let is_last = end == ids.len();
            model.forward_rows_emit(&rows, 1, false, false, is_last).expect("prefill chunk");
            model.commit(0, end - pos);
            pos = end;
            if is_last {
                let mut rec = RowRecords::new(k);
                model.pass_row_records(&[-1], &mut rec, true).expect("records");
                steps.push(record_json(&rec, 0));
                next_tok = rec.top_ids[0];
                gen = 1;
            }
        }
        while gen < n_gen {
            let pos_now = ids.len() + gen - 1;
            let rows = vec![(0usize, pos_now, next_tok)];
            model.forward_rows_emit(&rows, 1, false, false, true).expect("decode step");
            model.commit(0, 1);
            let mut rec = RowRecords::new(k);
            model.pass_row_records(&[-1], &mut rec, true).expect("records decode");
            steps.push(record_json(&rec, 0));
            next_tok = rec.top_ids[0];
            gen += 1;
        }
        let mut o = serde_json::Map::new();
        o.insert("prompt_tokens".into(), serde_json::json!(ids.len()));
        o.insert("steps".into(), serde_json::Value::Array(steps));
        out.insert(name.clone(), serde_json::Value::Object(o));
        eprintln!("probe: {name} prompt_tokens={} gen={}", ids.len(), n_gen);
    }
    std::fs::write(&out_path, serde_json::Value::Object(out).to_string()).expect("write PROBE_OUT");
}

fn record_json(rec: &RowRecords, r: usize) -> serde_json::Value {
    let k = rec.k;
    let lse = rec.lse[r] as f64;
    let mut top: Vec<serde_json::Value> = Vec::with_capacity(k);
    for i in 0..k {
        let id = rec.top_ids[r * k + i];
        let lp = rec.top_logits[r * k + i] as f64 - lse;
        top.push(serde_json::json!([id, lp]));
    }
    let tok = rec.top_ids[r * k];
    serde_json::json!({"tok": tok, "logprob": top[0][1], "top": top})
}
