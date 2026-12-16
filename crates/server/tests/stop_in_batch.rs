//! A stop string, or a closed tool-call block, that completes in the middle of a drafted batch (one verify round commits several tokens,
//! which reach the server as one `Tokens` message) ends the reply at the token that completed it, exactly as the serial path does: the
//! same text, the same `usage.completion_tokens`, the same `token_ids` and the same finish reason. Before the fix the server counted (and
//! returned the ids of) the whole batch, so a drafted reply reported up to seven tokens more than its serial twin (REXL3/REXL3#196).
//!
//! The engine runs a fixed token script under the DeepSeek-V4.1 chat format and the mock tokenizer, with a drafter that proposes the
//! script's next tokens, so every draft is accepted and rounds commit up to eight tokens. The same request with `"draft": false` is the
//! serial reference. This path is the server's and is shared by every family; the test needs no pack and runs in CI.

mod common;

use common::{http, sse, Opts};
use gb_engine::mock::MockBackend;
use gb_engine::{Backend, Drafter, Engine, EngineConfig, ImageSpan, PrefillStep, RowOutput, RowRequest, ServeEngine};
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};
use gb_server::formats::deepseek_v41::DeepseekV41Format;
use gb_server::tokenizer::Tok;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};

const EOS: u32 = 258; // the mock fixture's end of turn (an eos in its generation_config.json)
const MAX_TOKENS: usize = 2000;

fn invoke(a: &str, b: &str) -> String {
    format!(
        "<｜DSML｜ invoke name=\"add\">\n<｜DSML｜ parameter name=\"a\" string=\"false\">{a}</｜DSML｜ parameter>\n\
         <｜DSML｜ parameter name=\"b\" string=\"false\">{b}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
    )
}

/// The scripted reply: prose with a stop marker in it, a DSML calls block, then text that neither a stop nor the closed block lets out.
fn reply_text() -> String {
    format!(
        "Adding both numbers now, carefully. STOPHERE then the rest of the sentence.\n\n<｜DSML｜ calls>\n{}</｜DSML｜ calls>\n\n\
         STRAY TEXT AFTER THE BLOCK THAT NO REPLY MAY CARRY",
        invoke("2", "3")
    )
}

/// One token per prefill or decode row from the script (every row of a verify round is the next script position: the drafts are
/// always right, so every row is committed), then the mock's own.
struct ScriptBackend {
    inner: MockBackend,
    script: Vec<u32>,
    at: usize,
}

impl ScriptBackend {
    fn scripted(&mut self, fallback: RowOutput) -> RowOutput {
        if self.at < self.script.len() {
            let t = self.script[self.at];
            self.at += 1;
            RowOutput { ids: vec![t], values: vec![30.0] }
        } else {
            fallback
        }
    }
}

impl Backend for ScriptBackend {
    gb_engine::plain_hooks!(
        set_prefill_row_limit,
        step_budget,
        graph_counters,
        take_error,
        prefix_store,
        prefix_free_pages,
        full_row
    );
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        let r = self.inner.prefill(slot, start, tokens, candidates);
        self.at = 0;
        self.scripted(r)
    }
    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        let mut step = self.inner.prefill_slice(slot, prompt, images, done, candidates);
        if let Some(row) = step.row.take() {
            self.at = 0;
            step.row = Some(self.scripted(row));
        }
        step
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        std::thread::sleep(std::time::Duration::from_millis(2));
        let outs = self.inner.step(reqs, candidates);
        outs.into_iter().map(|rows| rows.into_iter().map(|r| self.scripted(r)).collect()).collect()
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.inner.commit(slot, keep)
    }
    fn commit_path(&mut self, slot: usize, path: &[usize]) {
        self.inner.commit_path(slot, path)
    }
    fn release(&mut self, slot: usize) {
        self.inner.release(slot)
    }
}

/// Proposes the script's next tokens: the generated part of `tokens` is the longest script prefix it ends with.
struct ScriptDrafter {
    script: Vec<u32>,
}

impl Drafter for ScriptDrafter {
    fn propose(&mut self, tokens: &[u32], _: &Sampling, max: usize) -> Vec<u32> {
        let k = (1..=self.script.len().min(tokens.len())).rev().find(|&k| tokens.ends_with(&self.script[..k])).unwrap_or(0);
        self.script[k..].iter().take(max).copied().collect()
    }
}

fn script(tok: &Tok) -> Vec<u32> {
    let mut s = tok.encode(&reply_text()).unwrap();
    assert_eq!(tok.decode(&s, false), reply_text());
    s.push(EOS);
    s
}

fn scripted_server() -> (common::Server, Vec<u32>) {
    let dir = common::fixture_dir();
    let tok = Tok::from_dir(&dir).unwrap();
    let vocab = tok.vocab;
    let script = script(&tok);
    let (s1, s2) = (script.clone(), script.clone());
    let make = Arc::new(move || {
        let mm = ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1024, state_bytes_per_slot: 1 << 20, activation_reserve: 0 };
        let admission = Admission::new(1u64 << 30, 0, mm, 1).unwrap();
        let backend =
            ScriptBackend { inner: MockBackend::new(vocab, 1, gb_engine::mock::Fault::None), script: s1.clone(), at: 0 };
        let s2 = s2.clone();
        let engine = Engine::new(
            backend,
            admission,
            EngineConfig { max_rows: 64, max_drafts: 7, cost: CostModel::from_table(vec![(1, 1.0), (64, 1.05)]), drafting: true },
            Box::new(move || Box::new(ScriptDrafter { script: s2.clone() }) as Box<dyn Drafter>),
        );
        Box::new(engine) as Box<dyn ServeEngine>
    });
    let s = common::start(Opts {
        max_model_len: 4096,
        dir: Some(dir),
        slots: 1,
        engine: Some(make),
        format: Some(Arc::new(DeepseekV41Format)),
        ..Default::default()
    });
    (s, script)
}

fn body(stream: bool, draft: bool, stop: Option<Value>, tools: bool) -> Value {
    let mut b = json!({
        "model": "mock",
        "messages": [{"role": "user", "content": "Add 2 and 3."}],
        "chat_template_kwargs": {"enable_thinking": false},
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "stream": stream,
        "draft": draft,
        "return_token_ids": true,
    });
    if stream {
        b["stream_options"] = json!({"include_usage": true});
    }
    if tools {
        b["tools"] = json!([{"type": "function", "function": {"name": "add", "description": "Add two numbers.",
            "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}}}]);
    }
    if let Some(stop) = stop {
        b["stop"] = stop;
    }
    b
}

/// What a reply carried, the same way for both transports.
#[derive(Debug, PartialEq)]
struct Seen {
    content: String,
    calls: Vec<(String, Value)>,
    finish: String,
    completion_tokens: u64,
    ids: Vec<u32>,
}

/// The reply, and the request's (drafted, accepted) counters.
fn ask(s: &common::Server, b: &Value) -> (Seen, (u64, u64)) {
    let stream = b["stream"].as_bool().unwrap();
    let (st, text) = http(s.port, "POST", "/v1/chat/completions", Some(b));
    assert_eq!(st, 200, "{text}");
    let call = |c: &Value| {
        let f = &c["function"];
        (f["name"].as_str().unwrap().to_string(), serde_json::from_str::<Value>(f["arguments"].as_str().unwrap()).unwrap())
    };
    let ids_of = |v: &Value| -> Vec<u32> {
        v.as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap() as u32).collect()).unwrap_or_default()
    };
    let spec = |u: &Value| (u["spec"]["drafted"].as_u64().unwrap_or(0), u["spec"]["accepted"].as_u64().unwrap_or(0));
    if !stream {
        let v: Value = serde_json::from_str(&text).unwrap();
        let ch = &v["choices"][0];
        let m = &ch["message"];
        let seen = Seen {
            content: m["content"].as_str().unwrap_or("").to_string(),
            calls: m["tool_calls"].as_array().map(|a| a.iter().map(call).collect()).unwrap_or_default(),
            finish: ch["finish_reason"].as_str().unwrap().to_string(),
            completion_tokens: v["usage"]["completion_tokens"].as_u64().unwrap(),
            ids: ids_of(&ch["token_ids"]),
        };
        return (seen, spec(&v["usage"]));
    }
    let mut seen =
        Seen { content: String::new(), calls: Vec::new(), finish: String::new(), completion_tokens: 0, ids: Vec::new() };
    let mut counters = (0, 0);
    for c in sse(&text) {
        assert!(c.get("error").is_none(), "the stream ended in an error: {c}");
        if let Some(u) = c.get("usage").filter(|u| !u.is_null()) {
            seen.completion_tokens = u["completion_tokens"].as_u64().unwrap();
            counters = spec(u);
        }
        let Some(ch) = c["choices"].as_array().and_then(|a| a.first()) else { continue };
        let d = &ch["delta"];
        seen.content.push_str(d["content"].as_str().unwrap_or(""));
        seen.calls.extend(d["tool_calls"].as_array().into_iter().flatten().map(call));
        seen.ids.extend(ids_of(&ch["token_ids"]));
        if let Some(f) = ch["finish_reason"].as_str() {
            seen.finish = f.to_string();
        }
    }
    (seen, counters)
}

/// Tokens of the script up to and including the one whose text completes `needle`.
fn through(tok: &Tok, script: &[u32], needle: &str) -> usize {
    (1..=script.len()).find(|&n| tok.decode(&script[..n], false).contains(needle)).unwrap()
}

/// `in_flight` is refreshed at the end of each engine loop turn, after that turn has already sent the final tokens: a client can
/// hold a complete reply while the server still counts its sequence. Poll (5 ms) until it reads zero, bounded at 2 s; a slot that
/// really leaked still reads non-zero at the bound and fails with the count it is stuck at.
fn settled(s: &common::Server) {
    let t0 = Instant::now();
    loop {
        let left = s.in_flight();
        if left == 0 {
            return;
        }
        assert!(t0.elapsed() < Duration::from_secs(2), "{left} still in flight 2 s after the last reply: a slot leaked");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn check(stop: Option<Value>, tools: bool, want_content: &str, want_n: usize, want_finish: &str) {
    let (s, script) = scripted_server();
    let mut wrong = Vec::new();
    for stream in [false, true] {
        let (serial, (sd, _)) = ask(&s, &body(stream, false, stop.clone(), tools));
        let (drafted, (dd, da)) = ask(&s, &body(stream, true, stop.clone(), tools));
        assert_eq!(sd, 0, "stream={stream}: the serial reference drafted");
        assert!(dd > 0 && da > 0, "stream={stream}: the drafted request did not draft ({dd} drafted, {da} accepted)");
        let want = Seen {
            content: want_content.to_string(),
            calls: if want_finish == "tool_calls" { vec![("add".to_string(), json!({"a": 2, "b": 3}))] } else { Vec::new() },
            finish: want_finish.to_string(),
            completion_tokens: want_n as u64,
            ids: script[..want_n].to_vec(),
        };
        if serial != want {
            wrong.push(format!("stream={stream} serial: {serial:?}"));
        }
        if drafted != want {
            wrong.push(format!("stream={stream} drafted: {drafted:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "stop={stop:?} tools={tools}: want {want_content:?} in {want_n} tokens ({want_finish}), got {wrong:#?}"
    );
    settled(&s);
}

#[test]
fn a_stop_string_completed_inside_a_drafted_batch_counts_only_the_tokens_up_to_it() {
    let tok = Tok::from_dir(&common::fixture_dir()).unwrap();
    let script = script(&tok);
    let n = through(&tok, &script, "STOPHERE");
    // the stop must not end a round of eight on its own: there are tokens after it in the same batch for the old count to include
    assert!(n > 2 && n + 8 < script.len(), "the stop completes at token {n} of {}", script.len());
    check(Some(json!(["STOPHERE"])), false, "Adding both numbers now, carefully. ", n, "stop");
    // with tools offered the stop still wins: it comes before the block
    check(Some(json!(["STOPHERE"])), true, "Adding both numbers now, carefully. ", n, "stop");
}

#[test]
fn a_tool_call_block_closed_inside_a_drafted_batch_counts_only_the_tokens_up_to_its_close() {
    let tok = Tok::from_dir(&common::fixture_dir()).unwrap();
    let script = script(&tok);
    let n = through(&tok, &script, "</｜DSML｜ calls>");
    assert!(n + 8 < script.len(), "the block closes at token {n} of {}", script.len());
    let text = "Adding both numbers now, carefully. STOPHERE then the rest of the sentence.";
    check(None, true, text, n, "tool_calls");
    // a stop list that never matches holds text back; the closed block lets it out, and the count is the same
    check(Some(json!(["</end>"])), true, text, n, "tool_calls");
}
