//! The validate stage end to end on the CPU, against a stand-in serving binary (a Python script that answers `--print-fingerprints`,
//! `--capabilities` and `--version` and serves the four routes the smoke uses), and the decode against the format's host decode.

use gb_quant::pack::{write_safetensors, Part};
use gb_quant::validate::{self, Validate};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rexl3-validate-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const FAKE: &str = r#"#!/usr/bin/env python3
import json, os, sys, http.server
a = sys.argv[1:]
T = "sha256:" + "a" * 64
if "--print-fingerprints" in a:
    print("model     x"); print("target    " + T)
    if "--draft" in a: print("draft     sha256:" + "b" * 64)
    print("validated no (serving needs --allow-unvalidated-pack)"); sys.exit(0)
if "--capabilities" in a:
    print(json.dumps({"schema": "rexl3.capabilities.v1", "family": "toy", "servable": True, "sha256": "sha256:" + "c" * 64})); sys.exit(0)
if "--version" in a:
    print("version              0.1.3"); print("commit               0123456"); sys.exit(0)
assert "--allow-unvalidated-pack" in a, a
port = int(a[a.index("--port") + 1])
name = a[a.index("--served-model-name") + 1]
sys.stderr.write("rexl3 event=boot\n"); sys.stderr.flush()
empty = os.path.exists(os.path.join(a[a.index("--model") + 1], "EMPTY"))
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def send(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health/ready": self.send(200, {"status": "ok"})
        elif self.path == "/v1/models": self.send(200, {"data": [{"id": name, "max_model_len": 32768, "pack_validated": "no"}]})
        elif self.path == "/metrics":
            b = ('rexl3_engine_info{pack_validated="no",slots="%s"} 1\n' % os.environ.get("FAKE_SLOTS", "3")).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        else: self.send(404, {})
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send(200, {"choices": [{"message": {"content": "" if empty else "ready"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 2}})
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"#;

fn fake_bin(dir: &Path) -> PathBuf {
    let (text, p) = (dir.join("fake-serve.py"), dir.join("fake-serve"));
    std::fs::write(&text, FAKE).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&text, std::fs::Permissions::from_mode(0o755)).unwrap();
    // `cp` writes the file that is run, so this process never has it open for writing. If it did, a child started by another
    // test at that moment would inherit the open file, and running it would fail with "Text file busy".
    let copied = std::process::Command::new("cp").arg("-p").arg(&text).arg(&p).status().unwrap();
    assert!(copied.success(), "cp: {copied}");
    p
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn run(dir: &Path, pack: &Path, port: u16) -> Result<Value, String> {
    let bin = fake_bin(dir);
    let out = dir.join("out");
    validate::validate(&Validate {
        bin: &bin,
        pack,
        draft: None,
        out: &out,
        kl: None,
        no_kl: Some("a test pack"),
        port,
        boot_budget: Duration::from_secs(30),
        request_timeout: Duration::from_secs(10),
        node: "the test host",
        file_bytes: 1 << 30,
    })
}

#[test]
fn a_passing_smoke_writes_the_receipt_505_reads_and_the_plan_506_reads() {
    if std::process::Command::new("python3").arg("-V").output().is_err() {
        eprintln!("not run: no python3");
        return;
    }
    let dir = tmp("pass");
    let pack = dir.join("pack");
    std::fs::create_dir_all(&pack).unwrap();
    let s = run(&dir, &pack, free_port()).unwrap();
    assert_eq!(s["smoke_passed"], true, "{s}");
    let r: Value = serde_json::from_str(&std::fs::read_to_string(pack.join(validate::RECEIPT_FILE)).unwrap()).unwrap();
    // the fields #505's `Receipt::parse` requires, with the types it checks
    assert_eq!(r["schema"], "rexl3.local-validation.v1");
    assert_eq!(r["target_fingerprint"], json!(format!("sha256:{}", "a".repeat(64))));
    assert_eq!(r["draft_fingerprint"], Value::Null);
    assert_eq!(
        (r["family"].clone(), r["capability_sha256"].clone()),
        (json!("toy"), json!(format!("sha256:{}", "c".repeat(64))))
    );
    assert_eq!(r["smoke"]["passed"], true);
    assert_eq!(r["smoke"]["requests"], 3);
    assert_eq!(r["quality"], json!({"measured": false, "reason": "a test pack"}));
    assert_eq!(r["engine"]["commit"], "0123456");
    // the smoke, the one run that serves the pack before its receipt exists, says it used the flag and why
    assert_eq!(r["smoke"]["allow_unvalidated_pack"], true);
    assert_eq!(r["smoke"]["allow_unvalidated_pack_why"], validate::UNVALIDATED_WHY);
    // the plan #506's `check_plan` requires: schema, positive window, slots and nodes (1), and a source line
    let p: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("out/local-plan.json")).unwrap()).unwrap();
    assert_eq!(
        (p["schema"].clone(), p["window"].clone(), p["slots"].clone(), p["nodes"].clone()),
        (json!("rexl3.local-plan.v1"), json!(32768), json!(3), json!(1))
    );
    assert!(p["source"].as_str().unwrap().contains("the slots it served"));
    // a port another process holds is refused before anything is served
    let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let e = run(&dir, &pack, held.local_addr().unwrap().port()).unwrap_err();
    assert!(e.contains("choose a free --port"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_failing_smoke_is_on_record_and_leaves_no_plan_even_from_an_earlier_run() {
    if std::process::Command::new("python3").arg("-V").output().is_err() {
        eprintln!("not run: no python3");
        return;
    }
    let dir = tmp("fail");
    let pack = dir.join("pack");
    std::fs::create_dir_all(&pack).unwrap();
    // the stand-in answers with empty text for a pack holding this marker
    std::fs::write(pack.join("EMPTY"), "").unwrap();
    let s = run(&dir, &pack, free_port()).unwrap();
    assert_eq!(s["smoke_passed"], false);
    let r: Value = serde_json::from_str(&std::fs::read_to_string(pack.join(validate::RECEIPT_FILE)).unwrap()).unwrap();
    assert_eq!(r["smoke"]["passed"], false);
    assert_eq!(r["smoke"]["allow_unvalidated_pack"], true);
    assert!(!dir.join("out/local-plan.json").exists());
    // and the failing smoke is on record without leaving an earlier passing run's plan behind
    std::fs::remove_file(pack.join("EMPTY")).unwrap();
    assert_eq!(run(&dir, &pack, free_port()).unwrap()["smoke_passed"], true);
    assert!(dir.join("out/local-plan.json").is_file());
    std::fs::write(pack.join("EMPTY"), "").unwrap();
    let s = run(&dir, &pack, free_port()).unwrap();
    assert_eq!((s["smoke_passed"].clone(), s["plan"].clone()), (json!(false), Value::Null));
    assert!(!dir.join("out/local-plan.json").exists(), "a stale plan survived a failed smoke");
    // and without the KL check and without a reason, nothing runs
    let bin = fake_bin(&dir);
    let e = validate::validate(&Validate {
        bin: &bin,
        pack: &pack,
        draft: None,
        out: &dir.join("out2"),
        kl: None,
        no_kl: None,
        port: free_port(),
        boot_budget: Duration::from_secs(5),
        request_timeout: Duration::from_secs(5),
        node: "x",
        file_bytes: 1 << 30,
    })
    .unwrap_err();
    assert!(e.contains("--no-kl"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_decode_is_the_formats_host_decode_transposed_and_cut_to_the_source_rows() {
    let dir = tmp("decode");
    let (k, n, bits) = (128usize, 256usize, 4usize);
    let mut x = 0x1234_5678u32;
    let trellis: Vec<i16> = (0..(k / 16) * (n / 16) * 16 * bits)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as i16
        })
        .collect();
    let suh: Vec<u16> = (0..k).map(|i| gb_exl3::f16::f64_to_f16(0.5 + i as f64 / 512.0)).collect();
    let svh: Vec<u16> = (0..n).map(|j| gb_exl3::f16::f64_to_f16(1.0 - j as f64 / 1024.0)).collect();
    let pack = dir.join("pack");
    std::fs::create_dir_all(&pack).unwrap();
    write_safetensors(
        &pack.join("model-00001-of-00001.safetensors"),
        &[
            Part::i16("lm_head.trellis".into(), vec![k / 16, n / 16, 16 * bits], &trellis),
            Part::f16("lm_head.suh".into(), vec![k], &suh),
            Part::f16("lm_head.svh".into(), vec![n], &svh),
            Part::i32_scalar("lm_head.mul1".into(), gb_quant::core::MUL1_MARKER),
            Part { name: "norm.weight".into(), dtype: "BF16", shape: vec![128], bytes: vec![0; 256] },
        ],
        None,
    )
    .unwrap();
    // the head's source has 200 rows: the decode drops the 56 padding rows
    let doc = validate::decode(&pack, &dir.join("dec"), &|key| (key == "lm_head").then_some((200, 128)), 1 << 30).unwrap();
    assert_eq!(doc["linears"], 1);
    let src = gb_quant::source::Source::open(&dir.join("dec")).unwrap();
    assert_eq!(src.shape("lm_head").unwrap(), [200, 128]);
    let got = src.f32("lm_head").unwrap();
    let f = |v: &[u16]| v.iter().map(|h| gb_exl3::f16::f16_to_f64(*h)).collect::<Vec<_>>();
    let want = gb_exl3::decode_weight(
        &trellis,
        k / 16,
        n / 16,
        gb_exl3::Bits::from_twice(8).unwrap(),
        &gb_exl3::codebook(gb_exl3::Codebook::Mul1),
        &f(&suh),
        &f(&svh),
    );
    for o in [0usize, 1, 77, 199] {
        for i in [0usize, 5, 127] {
            let w = f32::from_bits((gb_exl3::f16::f64_to_bf16(want[i * n + o]) as u32) << 16);
            assert_eq!(got[o * 128 + i], w, "({o}, {i})");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
