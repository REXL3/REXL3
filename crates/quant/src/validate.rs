//! The validate stage (`rexl3-quant validate`) and the decode it starts with (`rexl3-quant decode`).
//!
//! **Decode.** Every EXL3 linear of a pack back to floating point, `[out, in]` at the source weight's own widths (the padding
//! dropped), keyed by the linear's key: the `--replace` input of the generic KL check (`tools/generic_capture/kl_check.py`).
//! The decode is the format's host decode (`gb_exl3::decode_weight`), written BF16 in files of at most `--file-gib` GiB, with
//! `decoded.json` naming each file's linears and SHA-256.
//!
//! **Validate**, with the serving binary the pack is meant for (`--serve BIN`):
//! 1. the quality: the KL check against the reference on the given rows (`--kl-*`), its result kept as it is, with its
//!    method; or, with `--no-kl`, recorded as not measured;
//! 2. the smoke: the pack served by `BIN` on loopback, ready within the boot budget, three chat requests answered with text,
//!    then stopped. The pack has no receipt yet, so this one run serves it as unvalidated (`--allow-unvalidated-pack`), on
//!    loopback only, and every smoke record says so (`allow_unvalidated_pack: true` and why). The flag is passed here and
//!    nowhere else: the receipt it leads to is what lets every later start go without it;
//! 3. the receipt `rexl3-local-validation.json` in the pack folder (schema [`RECEIPT_SCHEMA`], `docs/LOCAL_VALIDATION.md`): the
//!    target's and the draft's fingerprints (`BIN --print-fingerprints`), the family and its capability hash
//!    (`BIN --capabilities --model PACK`), the smoke's result, the engine (`BIN --version`) and the quality record;
//! 4. the local plan `local-plan.json` in `--out` (schema [`PLAN_SCHEMA`], `tools/local_profile.py`): the window
//!    (`/v1/models` `max_model_len`) and the slots ([`plan_slots`]) the smoke boot served on this device, one node.
//!
//! The receipt is written only when the smoke passed and the quality was measured or its absence stated; a failed smoke writes
//! the receipt with `smoke.passed: false`, which the engine refuses, so the failure is on record beside the pack. Before the
//! receipt is written, any `local-plan.json` an earlier run left in `--out` is removed, and a plan is written after it only
//! when this run's smoke passed: a plan never outlives the receipt it was made with.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub const RECEIPT_FILE: &str = "rexl3-local-validation.json";
pub const RECEIPT_SCHEMA: &str = "rexl3.local-validation.v1";
pub const PLAN_SCHEMA: &str = "rexl3.local-plan.v1";
pub const DECODED_SCHEMA: &str = "rexl3.decoded.v1";

// ------------------------------------------------------------------------------------------------------------------ decode

/// One EXL3 linear of a pack, as its header says.
#[derive(Clone, Debug)]
pub struct PackLinear {
    pub key: String,
    pub k: usize,
    pub n: usize,
    pub bits: usize,
}

/// The EXL3 linears of a pack (every `<key>.trellis` with its `suh`, `svh` and `mul1`).
pub fn pack_linears(pack: &crate::source::Source) -> Result<Vec<PackLinear>, String> {
    let mut out = Vec::new();
    for name in pack.names() {
        let Some(key) = name.strip_suffix(".trellis") else { continue };
        let s = pack.shape(name).unwrap_or(&[]);
        if s.len() != 3 || s[2] % 16 != 0 {
            return Err(format!("{name}: shape {s:?} is not an EXL3 trellis"));
        }
        for p in ["suh", "svh", "mul1"] {
            if !pack.has(&format!("{key}.{p}")) {
                return Err(format!("{key}: no {p} (only the mul1 codebook is decoded)"));
            }
        }
        out.push(PackLinear { key: key.to_string(), k: s[0] * 16, n: s[1] * 16, bits: s[2] / 16 });
    }
    Ok(out)
}

fn f16s(raw: &crate::source::Raw) -> Vec<f64> {
    raw.bytes.chunks_exact(2).map(|c| gb_exl3::f16::f16_to_f64(u16::from_le_bytes([c[0], c[1]]))).collect()
}

/// The decoded weight of `l`, `[rows, cols]` row-major (out x in), cut to `rows x cols` from the padded `n x k`.
pub fn decode_linear(
    pack: &crate::source::Source,
    l: &PackLinear,
    rows: usize,
    cols: usize,
    table: &[u16],
) -> Result<Vec<f32>, String> {
    let io = |e: std::io::Error| format!("{}: {e}", l.key);
    let tr = pack.raw(&format!("{}.trellis", l.key)).map_err(io)?;
    let trellis: Vec<i16> = tr.bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    let suh = f16s(&pack.raw(&format!("{}.suh", l.key)).map_err(io)?);
    let svh = f16s(&pack.raw(&format!("{}.svh", l.key)).map_err(io)?);
    let bits = gb_exl3::Bits::from_twice((2 * l.bits) as u8).ok_or_else(|| format!("{}: {} bits", l.key, l.bits))?;
    if rows > l.n || cols > l.k {
        return Err(format!("{}: [{rows}, {cols}] is larger than the stored {} x {}", l.key, l.n, l.k));
    }
    // W is [k, n] (in x out); the reference's weight is its transpose
    let w = gb_exl3::decode_weight(&trellis, l.k / 16, l.n / 16, bits, table, &suh, &svh);
    let mut out = vec![0f32; rows * cols];
    for o in 0..rows {
        for i in 0..cols {
            out[o * cols + i] = w[i * l.n + o] as f32;
        }
    }
    Ok(out)
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| gb_exl3::f16::f64_to_bf16(*x as f64).to_le_bytes()).collect()
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(format!("sha256:{:x}", h.finalize()))
}

/// Decodes every EXL3 linear of `pack` into `out` (see the module docs). `source_shape(key)` gives a linear's unpadded
/// `[out, in]` (from the inventory); a linear it does not know keeps its stored widths. Returns `decoded.json`.
pub fn decode(
    pack_dir: &Path,
    out: &Path,
    source_shape: &dyn Fn(&str) -> Option<(usize, usize)>,
    file_bytes: u64,
) -> Result<Value, String> {
    let pack = crate::source::Source::open(pack_dir).map_err(|e| format!("{}: {e}", pack_dir.display()))?;
    let linears = pack_linears(&pack)?;
    if linears.is_empty() {
        return Err(format!("{}: no EXL3 linear", pack_dir.display()));
    }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let table = gb_exl3::codebook(gb_exl3::Codebook::Mul1);
    let (mut files, mut batch, mut size) = (Vec::new(), Vec::<crate::pack::Part>::new(), 0u64);
    let flush = |batch: &mut Vec<crate::pack::Part>, files: &mut Vec<Value>| -> Result<(), String> {
        if batch.is_empty() {
            return Ok(());
        }
        let name = format!("decoded-{:05}.safetensors", files.len() + 1);
        let path = out.join(&name);
        crate::pack::write_safetensors(&path, batch, None).map_err(|e| format!("{}: {e}", path.display()))?;
        let keys: Vec<&String> = batch.iter().map(|p| &p.name).collect();
        files.push(json!({"file": name, "linears": keys, "sha256": sha256_file(&path)?}));
        batch.clear();
        Ok(())
    };
    for l in &linears {
        let (rows, cols) = source_shape(&l.key).unwrap_or((l.n, l.k));
        let w = decode_linear(&pack, l, rows, cols, &table)?;
        let bytes = bf16_bytes(&w);
        if size > 0 && size + bytes.len() as u64 > file_bytes {
            flush(&mut batch, &mut files)?;
            size = 0;
        }
        size += bytes.len() as u64;
        batch.push(crate::pack::Part { name: l.key.clone(), dtype: "BF16", shape: vec![rows, cols], bytes });
    }
    flush(&mut batch, &mut files)?;
    let doc = json!({"schema": DECODED_SCHEMA, "pack": pack_dir.display().to_string(), "dtype": "BF16", "orientation": "[out, in]",
                     "decode": "gb_exl3::decode_weight (host, float64), rounded once to BF16", "linears": linears.len(), "files": files});
    std::fs::write(out.join("decoded.json"), serde_json::to_string_pretty(&doc).expect("json") + "\n")
        .map_err(|e| e.to_string())?;
    Ok(doc)
}

// ------------------------------------------------------------------------------------------------------------- the binary

/// What the serving binary says about a pack.
#[derive(Clone, Debug, PartialEq)]
pub struct Identity {
    pub target: String,
    pub draft: Option<String>,
    pub family: String,
    pub capability_sha256: String,
    pub engine: Value,
}

fn output(bin: &Path, args: &[&str]) -> Result<String, String> {
    let o = Command::new(bin).args(args).output().map_err(|e| format!("{}: {e}", bin.display()))?;
    if !o.status.success() {
        return Err(format!(
            "{} {}: exit {:?}: {}",
            bin.display(),
            args.join(" "),
            o.status.code(),
            String::from_utf8_lossy(&o.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&o.stdout).into_owned())
}

/// The fingerprints, family, capability hash and version the binary reports for `pack` (and `draft`).
pub fn identity(bin: &Path, pack: &Path, draft: Option<&Path>) -> Result<Identity, String> {
    let p = pack.to_str().ok_or("the pack path is not UTF-8")?;
    let mut fa = vec!["--print-fingerprints", "--model", p];
    let d = draft.map(|d| d.to_str().unwrap_or("").to_string());
    if let Some(d) = &d {
        fa.extend(["--draft", d.as_str()]);
    }
    let fp = output(bin, &fa)?;
    let field =
        |k: &str| fp.lines().find_map(|l| l.strip_prefix(k).map(|v| v.trim().to_string())).filter(|v| v.starts_with("sha256:"));
    let target = field("target ").ok_or_else(|| format!("--print-fingerprints printed no target fingerprint: {fp}"))?;
    let draft_fp = match draft {
        Some(_) => Some(field("draft ").ok_or_else(|| format!("--print-fingerprints printed no draft fingerprint: {fp}"))?),
        None => None,
    };
    let caps: Value =
        serde_json::from_str(&output(bin, &["--capabilities", "--model", p])?).map_err(|e| format!("--capabilities: {e}"))?;
    let family = caps["family"].as_str().ok_or("--capabilities printed no family")?.to_string();
    if caps["servable"] != true {
        return Err(format!("family {family} is not servable by this binary: {}", caps["reason"]));
    }
    let cap = caps["sha256"].as_str().ok_or("--capabilities printed no sha256")?.to_string();
    let mut engine = serde_json::Map::new();
    for line in output(bin, &["--version"])?.lines() {
        if let Some((k, v)) = line.split_once(char::is_whitespace) {
            engine.insert(k.trim().to_string(), json!(v.trim()));
        }
    }
    Ok(Identity { target, draft: draft_fp, family, capability_sha256: cap, engine: Value::Object(engine) })
}

// ------------------------------------------------------------------------------------------------------------------ smoke

/// One HTTP/1.1 exchange on loopback (`Connection: close`): status and body.
pub fn http(port: u16, method: &str, path: &str, body: Option<&Value>, timeout: Duration) -> Result<(u16, String), String> {
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).map_err(|e| format!("127.0.0.1:{port}: {e}"))?;
    s.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    let b = body.map(|v| v.to_string()).unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}",
        b.len()
    );
    s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).map_err(|e| format!("{path}: {e}"))?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, rest) = text.split_once("\r\n\r\n").ok_or_else(|| format!("{path}: no HTTP response"))?;
    let status = head.split_whitespace().nth(1).and_then(|c| c.parse().ok()).ok_or_else(|| format!("{path}: bad status line"))?;
    let chunked = head
        .lines()
        .any(|l| l.to_ascii_lowercase().starts_with("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked"));
    Ok((status, if chunked { dechunk(rest) } else { rest.to_string() }))
}

fn dechunk(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((len, rest)) = s.split_once("\r\n") {
        let Ok(n) = usize::from_str_radix(len.trim(), 16) else { break };
        if n == 0 || rest.len() < n {
            break;
        }
        out.push_str(&rest[..n]);
        s = rest[n..].strip_prefix("\r\n").unwrap_or(&rest[n..]);
    }
    out
}

/// What the smoke asks: a short text reply, deterministic.
pub fn smoke_requests(model: &str) -> Vec<Value> {
    ["Reply with the single word: ready", "What is 2 + 3? Answer with the number only.", "Name one primary colour."]
        .iter()
        .map(|q| json!({"model": model, "messages": [{"role": "user", "content": q}], "max_tokens": 64, "temperature": 0}))
        .collect()
}

/// The smoke's settings.
pub struct Smoke<'a> {
    pub bin: &'a Path,
    pub pack: &'a Path,
    pub draft: Option<&'a Path>,
    pub port: u16,
    pub boot_budget: Duration,
    pub request_timeout: Duration,
    /// where the server's stderr goes
    pub log: &'a Path,
}

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        // SIGTERM first (the server drains), then kill if it does not stop
        let _ = Command::new("kill").arg("-TERM").arg(self.0.id().to_string()).status();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(60) {
            if let Ok(Some(_)) = self.0.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The slots this boot serves: the `slots` boot fact (a label of `/metrics` `rexl3_engine_info`), else the generic planner's `kv_plan`
/// line, else the count a `slots_shrunk` line granted, else the `rexl3_slots_total` gauge: the count the server was started with, which a
/// family that said none of these did not change.
pub fn plan_slots(metrics: &str, log: &str) -> Option<usize> {
    let fact = metrics.lines().find_map(|l| {
        let labels = l.strip_prefix("rexl3_engine_info{")?.split("} ").next()?;
        labels
            .split("\",")
            .find_map(|kv| kv.trim_start_matches(',').strip_prefix("slots=\""))
            .and_then(|v| v.trim_end_matches('"').parse().ok())
    });
    let gauge = || metrics.lines().find_map(|l| l.strip_prefix("rexl3_slots_total ")?.trim().parse().ok());
    fact.or_else(|| kv_plan_slots(log)).or_else(|| log_count(log, "slots_shrunk", "granted=")).or_else(gauge)
}

/// The slots of the boot's memory plan, from its `kv_plan` line.
pub fn kv_plan_slots(log: &str) -> Option<usize> {
    log_count(log, "kv_plan", "slots=")
}

/// The number after `field` in the last `event=<event>` line of a server's log.
fn log_count(log: &str, event: &str, field: &str) -> Option<usize> {
    let event = format!("event={event}");
    log.lines()
        .rfind(|l| l.split_whitespace().any(|w| w == event))?
        .split_whitespace()
        .find_map(|w| w.strip_prefix(field))
        .and_then(|v| v.parse().ok())
}

/// Why the smoke, and only the smoke, serves with `--allow-unvalidated-pack` (kept in every smoke record).
pub const UNVALIDATED_WHY: &str =
    "the pack has no receipt until this smoke passes; the flag is given to this loopback run of the \
validate stage only, and every later start of the pack goes without it";

/// Serves the pack, sends the smoke requests and stops it. Returns the smoke record and the boot's plan (`window`, `slots`).
/// Every record, passed or not, says that the run served the pack with `--allow-unvalidated-pack` and why.
pub fn smoke(s: &Smoke) -> Result<(Value, Option<(usize, usize)>), String> {
    let (mut rec, plan) = smoke_run(s)?;
    rec["allow_unvalidated_pack"] = json!(true);
    rec["allow_unvalidated_pack_why"] = json!(UNVALIDATED_WHY);
    Ok((rec, plan))
}

fn smoke_run(s: &Smoke) -> Result<(Value, Option<(usize, usize)>), String> {
    // a server already on the port would answer the smoke in this pack's place
    std::net::TcpListener::bind(("127.0.0.1", s.port))
        .map_err(|e| format!("127.0.0.1:{}: {e} (choose a free --port)", s.port))?;
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let name = format!("rexl3-validate-{}-{nanos}", std::process::id());
    let log = std::fs::File::create(s.log).map_err(|e| format!("{}: {e}", s.log.display()))?;
    let mut cmd = Command::new(s.bin);
    cmd.arg("--model").arg(s.pack);
    if let Some(d) = s.draft {
        cmd.arg("--draft").arg(d);
    }
    // the pack has no receipt yet: this run is the one that earns it
    cmd.args(["--host", "127.0.0.1", "--port", &s.port.to_string(), "--served-model-name", &name, "--allow-unvalidated-pack"]);
    cmd.stdout(Stdio::null()).stderr(log);
    let t0 = Instant::now();
    let mut server = Server(cmd.spawn().map_err(|e| format!("{}: {e}", s.bin.display()))?);
    let mut ready = false;
    while t0.elapsed() < s.boot_budget {
        if let Ok(Some(st)) = server.0.try_wait() {
            return Ok((
                json!({"passed": false, "reason": format!("the server exited during boot ({st})"), "log": s.log.display().to_string()}),
                None,
            ));
        }
        if matches!(http(s.port, "GET", "/health/ready", None, Duration::from_secs(5)), Ok((200, _))) {
            ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    let boot_s = t0.elapsed().as_secs_f64();
    if !ready {
        return Ok((
            json!({"passed": false, "reason": format!("not ready within {} s", s.boot_budget.as_secs()), "log": s.log.display().to_string()}),
            None,
        ));
    }
    let models =
        http(s.port, "GET", "/v1/models", None, s.request_timeout).ok().and_then(|(_, b)| serde_json::from_str::<Value>(&b).ok());
    let served = models.as_ref().and_then(|m| m["data"][0]["id"].as_str().map(str::to_string));
    if served.as_deref() != Some(name.as_str()) {
        let reason = format!("the server on port {} is not this run's (it serves {served:?})", s.port);
        return Ok((json!({"passed": false, "reason": reason, "log": s.log.display().to_string()}), None));
    }
    let mut answers = Vec::new();
    let mut passed = true;
    for r in smoke_requests(&name) {
        let t = Instant::now();
        let (code, body) =
            http(s.port, "POST", "/v1/chat/completions", Some(&r), s.request_timeout).unwrap_or((0, String::new()));
        let v: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
        let text = v["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
        let ok = code == 200 && !text.trim().is_empty() && v["choices"][0]["finish_reason"].is_string();
        passed &= ok;
        answers.push(json!({"status": code, "ok": ok, "finish_reason": v["choices"][0]["finish_reason"], "completion_tokens": v["usage"]["completion_tokens"],
                            "seconds": t.elapsed().as_secs_f64(), "text": text.chars().take(200).collect::<String>()}));
    }
    let metrics = http(s.port, "GET", "/metrics", None, s.request_timeout).map(|(_, b)| b).unwrap_or_default();
    // the process that answered must still be the one this run started
    let alive = matches!(server.0.try_wait(), Ok(None));
    passed &= alive;
    drop(server);
    let log_text = std::fs::read_to_string(s.log).unwrap_or_default();
    let window = models.as_ref().and_then(|m| m["data"][0]["max_model_len"].as_u64()).map(|w| w as usize);
    let plan = window.zip(plan_slots(&metrics, &log_text));
    let rec = json!({
        "passed": passed, "requests": answers.len(), "answers": answers, "boot_seconds": boot_s, "alive_after_requests": alive,
        "pack_validated_at_smoke": models.as_ref().map(|m| m["data"][0]["pack_validated"].clone()),
        "log": s.log.display().to_string(),
    });
    Ok((rec, plan))
}

// ------------------------------------------------------------------------------------------------------------ the files

/// The receipt for `id`, the smoke record and the quality record.
pub fn receipt(id: &Identity, smoke: &Value, quality: &Value) -> Value {
    json!({
        "schema": RECEIPT_SCHEMA,
        "target_fingerprint": id.target,
        "draft_fingerprint": id.draft,
        "family": id.family,
        "capability_sha256": id.capability_sha256,
        "smoke": smoke,
        "engine": id.engine,
        "quality": quality,
    })
}

/// The local plan of the smoke boot.
pub fn local_plan(window: usize, slots: usize, node: &str) -> Value {
    json!({
        "schema": PLAN_SCHEMA,
        "window": window,
        "slots": slots,
        "nodes": 1,
        "source": format!("the smoke boot on {node}: the slots it served and its /v1/models max_model_len, at the serving defaults"),
    })
}

/// Runs the KL check (`python3 KL_CHECK --model ... --replace FILES... --reference REF --out OUT.json --dtype bfloat16`) and
/// returns its result with the command that made it.
pub fn kl(k: &KlInputs, decoded: &Value, decoded_dir: &Path, out: &Path) -> Result<Value, String> {
    let (python, script, model, inventory, rows, reference, device) =
        (k.python, k.script, k.model, k.inventory, k.rows, k.reference, k.device);
    let files: Vec<PathBuf> = decoded["files"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|f| f["file"].as_str())
        .map(|f| decoded_dir.join(f))
        .collect();
    let mut cmd = Command::new(python);
    cmd.arg(script).arg("--model").arg(model).arg("--inventory").arg(inventory).arg("--rows").arg(rows).arg("--replace");
    cmd.args(&files).arg("--reference").arg(reference).arg("--out").arg(out).args(["--dtype", "bfloat16", "--device", device]);
    let shown = format!(
        "{python} {} --model {} --inventory {} --rows {} --replace <{} decoded files> --reference {} --out {} --dtype bfloat16 --device {device}",
        script.display(),
        model.display(),
        inventory.display(),
        rows.display(),
        files.len(),
        reference.display(),
        out.display()
    );
    let o = cmd.stderr(Stdio::piped()).output().map_err(|e| format!("{python}: {e}"))?;
    if !o.status.success() {
        let tail: Vec<String> = BufReader::new(&o.stderr[..]).lines().map_while(Result::ok).collect();
        return Err(format!(
            "the KL check failed (exit {:?}): {}",
            o.status.code(),
            tail.iter().rev().take(5).rev().cloned().collect::<Vec<_>>().join(" | ")
        ));
    }
    let result: Value = serde_json::from_str(&std::fs::read_to_string(out).map_err(|e| format!("{}: {e}", out.display()))?)
        .map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(
        json!({"kl_check": result, "method": {"command": shown, "reference_sha256": sha256_file(reference).ok(), "rows_sha256": sha256_file(rows).ok()}}),
    )
}

/// The KL check's inputs.
pub struct KlInputs<'a> {
    pub python: &'a str,
    pub script: &'a Path,
    /// the source checkpoint (the reference)
    pub model: &'a Path,
    pub inventory: &'a Path,
    pub rows: &'a Path,
    pub reference: &'a Path,
    /// where the reference model runs: `cuda`, or `cpu` (its weights stay memory-mapped, so a unified-memory box whose loader
    /// would hold the model twice on the device still fits it)
    pub device: &'a str,
}

/// What `validate` is told.
pub struct Validate<'a> {
    pub bin: &'a Path,
    pub pack: &'a Path,
    pub draft: Option<&'a Path>,
    /// the decoded weights, the KL result, the server log and the local plan go here
    pub out: &'a Path,
    /// `None`: not measured, for the reason in `no_kl`
    pub kl: Option<KlInputs<'a>>,
    pub no_kl: Option<&'a str>,
    pub port: u16,
    pub boot_budget: Duration,
    pub request_timeout: Duration,
    /// names the device in the plan's source line
    pub node: &'a str,
    pub file_bytes: u64,
}

/// The inventory's unpadded `[out, in]` of each linear key.
pub fn source_shapes(inventory: &Path) -> Result<std::collections::BTreeMap<String, (usize, usize)>, String> {
    let bytes = std::fs::read(inventory).map_err(|e| format!("{}: {e}", inventory.display()))?;
    let inv: crate::inventory::Inventory = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", inventory.display()))?;
    let mut out = std::collections::BTreeMap::new();
    for u in &inv.units {
        for l in u.linears() {
            let rows = inv.padded.get(&l.key).map(|p| p.rows).unwrap_or(l.outputs);
            out.insert(l.key.clone(), (rows, l.inputs));
        }
    }
    Ok(out)
}

/// Runs the stage (see the module docs). Returns its summary; the receipt is beside the pack and the plan in `out`.
pub fn validate(v: &Validate) -> Result<Value, String> {
    if v.kl.is_none() && v.no_kl.is_none_or(|r| r.trim().is_empty()) {
        return Err("the quality is measured by the KL check; without it, say why (--no-kl REASON)".into());
    }
    std::fs::create_dir_all(v.out).map_err(|e| format!("{}: {e}", v.out.display()))?;
    let id = identity(v.bin, v.pack, v.draft)?;
    let quality = match &v.kl {
        Some(k) => {
            let shapes = source_shapes(k.inventory)?;
            let dir = v.out.join("decoded");
            let decoded = decode(v.pack, &dir, &|key| shapes.get(key).copied(), v.file_bytes)?;
            kl(k, &decoded, &dir, &v.out.join("kl.json"))?
        }
        None => json!({"measured": false, "reason": v.no_kl}),
    };
    let (smoke_rec, plan) = smoke(&Smoke {
        bin: v.bin,
        pack: v.pack,
        draft: v.draft,
        port: v.port,
        boot_budget: v.boot_budget,
        request_timeout: v.request_timeout,
        log: &v.out.join("smoke-server.log"),
    })?;
    let passed = smoke_rec["passed"] == true;
    let plan_path = v.out.join("local-plan.json");
    let new_plan = match (passed, plan) {
        (true, Some((window, slots))) => Some(local_plan(window, slots, v.node)),
        _ => None,
    };
    // an earlier run's plan must not stand beside this run's receipt: removed before the receipt is written, and only this
    // run's plan (when its smoke passed) is written after it
    match std::fs::remove_file(&plan_path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e} (a plan from an earlier run could not be removed)", plan_path.display())),
    }
    let r = receipt(&id, &smoke_rec, &quality);
    let path = v.pack.join(RECEIPT_FILE);
    std::fs::write(&path, serde_json::to_string_pretty(&r).expect("json") + "\n")
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let plan_written = match new_plan {
        Some(p) => {
            std::fs::write(&plan_path, serde_json::to_string_pretty(&p).expect("json") + "\n").map_err(|e| e.to_string())?;
            true
        }
        None => false,
    };
    Ok(
        json!({"receipt": path.display().to_string(), "smoke_passed": passed, "family": id.family, "target_fingerprint": id.target,
              "plan": plan_written.then(|| plan_path.display().to_string()), "quality_measured": v.kl.is_some(),
              // a passed smoke without the boot's plan is not a usable result: the local profile needs it
              "plan_missing": (passed && !plan_written).then_some("the smoke boot reported no window or no slots (/v1/models, /metrics, kv_plan)")}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plan_reads_the_last_kv_plan_line() {
        let log = "x\nrexl3 event=kv_plan free_gib=10.0 kv_pages=3 kv_tokens=4096 slots=2\nrexl3 event=kv_plan free_gib=9.0 kv_pages=3 kv_tokens=4096 slots=4\n";
        assert_eq!(kv_plan_slots(log), Some(4));
        // the boot fact wins over the log line
        let m = "# TYPE rexl3_engine_info gauge\nrexl3_engine_info{pack_validated=\"no\",kv_tokens=\"65536\",slots=\"6\"} 1\n";
        assert_eq!(plan_slots(m, log), Some(6));
        assert_eq!(plan_slots("rexl3_engine_info{slots=\"2\",kv_tokens=\"1\"} 1\n", ""), Some(2));
        assert_eq!(plan_slots("rexl3_engine_info{kv_slots=\"9\"} 1\n", log), Some(4));
        assert_eq!(kv_plan_slots("nothing"), None);
        // a family without a boot fact and a kv_plan line: what it granted when it could not hold the default, else the gauge
        let gauge = "# HELP rexl3_slots_total x\n# TYPE rexl3_slots_total gauge\nrexl3_slots_total 8\n";
        let shrunk = "rexl3 level=warn event=slots_shrunk requested=8 granted=3 max_ctx=262144 reason=\"x\" (pass --slots N to pin the count)\n";
        assert_eq!(plan_slots(gauge, shrunk), Some(3));
        assert_eq!(plan_slots(gauge, "nothing"), Some(8));
        assert_eq!(plan_slots("rexl3_slots_total_other 5\n", "nothing"), None);
        assert_eq!(plan_slots("", ""), None);
        let p = local_plan(262_144, 4, "this device");
        assert_eq!((p["schema"].clone(), p["nodes"].clone()), (json!(PLAN_SCHEMA), json!(1)));
    }

    #[test]
    fn chunked_bodies_are_joined() {
        assert_eq!(dechunk("5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"), "hello world");
    }
}
