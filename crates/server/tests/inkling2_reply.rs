//! Inkling-2-Mini replies through the HTTP server, from token ids. Every block of an Inkling reply is marked by special tokens
//! (`<|message_model|><|content_thinking|>…<|end_message|>`, `<|message_model|><|content_text|>…<|end_message|>`), which
//! `skip_special_tokens` (the default) removes before any text splitter could see them, so the format reads the reply from its ids
//! (`ChatFormat::reply_reader`, `formats::inkling2::InklingReply`): thinking goes to `reasoning_content`, the answer to `content`, and
//! `usage.completion_tokens_details.reasoning_tokens` counts the thinking blocks.
//!
//! These run in CI without a pack: the Inkling chat format is selected by a written `config.json`, the template is the upstream file
//! (`tests/fixtures/inkling2_chat_template.jinja`), and a byte-level tokenizer carrying the Inkling markers (special, as in the pack) is
//! assembled from the mock-tokenizer fixture. A scripted backend emits the reply's ids.

mod common;

use common::{http, sse, Opts};
use gb_engine::mock::MockBackend;
use gb_engine::{
    Backend, Drafter, Engine, EngineConfig, FullRow, FullRows, ImageSpan, NoDrafts, PrefillStep, RowAt, RowOutput, RowRequest,
    ServeEngine,
};
use gb_sched::{Admission, CostModel, ModelMemory};
use gb_server::chat_format::{ChatFormat, FormatRegistry, ReplyStart};
use gb_server::http::reply_stop_set;
use gb_server::reasoning::Split;
use gb_server::tokenizer::Tok;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// The fixture's ids for the Inkling markers: after the mock tokenizer's 256 byte tokens and its 16 added tokens (256..=271).
const USER: u32 = 272;
const MODEL: u32 = 273;
const SYSTEM: u32 = 274;
const TOOL: u32 = 275;
const TEXT: u32 = 276;
const END_SAMPLING: u32 = 278;
const THINKING: u32 = 279;
const END: u32 = 280;
const BEGIN: u32 = 283;
const INVOKE_JSON: u32 = 284;

const MARKERS: &[(u32, &str)] = &[
    (USER, "<|message_user|>"),
    (MODEL, "<|message_model|>"),
    (SYSTEM, "<|message_system|>"),
    (TOOL, "<|message_tool|>"),
    (TEXT, "<|content_text|>"),
    (277, "<|content_image|>"),
    (END_SAMPLING, "<|content_model_end_sampling|>"),
    (THINKING, "<|content_thinking|>"),
    (END, "<|end_message|>"),
    (281, "<|content_tool_error|>"),
    (282, "<|content_xml|>"),
    (BEGIN, "<|begin_of_text|>"),
    (INVOKE_JSON, "<|content_invoke_tool_json|>"),
    (285, "<|content_invoke_tool_text|>"),
    (286, "<|unused_200054|>"),
];

/// A model folder that selects the Inkling chat format, with the upstream template, a byte-level tokenizer carrying the Inkling markers
/// as special tokens, and a `generation_config.json` whose eos is `<|content_model_end_sampling|>`.
fn inkling_dir() -> PathBuf {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let uniq = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rexl3-inkling2-reply-{}-{uniq}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut tok: Value = serde_json::from_str(&std::fs::read_to_string(fx.join("mock_model/tokenizer.json")).unwrap()).unwrap();
    let added = tok["added_tokens"].as_array_mut().unwrap();
    for &(id, content) in MARKERS {
        added.push(json!({
            "id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
            "normalized": false, "special": true
        }));
    }
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_string(&tok).unwrap()).unwrap();
    std::fs::write(dir.join("generation_config.json"), format!("{{\"eos_token_id\": {END_SAMPLING}, \"temperature\": 1.0}}"))
        .unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop"}"#,
    )
    .unwrap();
    std::fs::copy(fx.join("inkling2_chat_template.jinja"), dir.join("chat_template.jinja")).unwrap();
    dir
}

/// ASCII text as the byte-level fixture's ids.
fn text(s: &str) -> Vec<u32> {
    s.bytes().map(u32::from).collect()
}

fn ids(parts: &[&[u32]]) -> Vec<u32> {
    parts.concat()
}

/// A thinking block, then the answer, then the eos: what the model writes at an effort above 0.
fn think_then_answer() -> Vec<u32> {
    ids(&[&[MODEL, THINKING], &text("17*20=340, 17*3=51."), &[END, MODEL, TEXT], &text("391"), &[END, END_SAMPLING]])
}

/// A backend that emits a fixed token script (see `role_stop.rs`): the first token from the prefill's final row, then one per decode
/// step, the mock's own token once the script runs out.
struct ScriptBackend {
    inner: MockBackend,
    script: Vec<u32>,
    at: usize,
    /// The row given out last, the only one the engine can ask for in full (nothing is drafted here).
    last: RowOutput,
}

impl ScriptBackend {
    fn scripted(&mut self, fallback: RowOutput) -> RowOutput {
        self.last = match self.script.get(self.at) {
            Some(&t) => RowOutput { ids: vec![t], values: vec![30.0] },
            None => fallback,
        };
        self.at += 1;
        self.last.clone()
    }
}

impl Backend for ScriptBackend {
    gb_engine::plain_hooks!(set_prefill_row_limit, step_budget, graph_counters, take_error, prefix_store, prefix_free_pages);
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn full_rows(&self) -> FullRows {
        FullRows::Readable
    }
    fn full_row(&mut self, _: RowAt) -> FullRow {
        common::whole_row(self.vocab_size(), &self.last)
    }
    fn watch_full_rows(&mut self, _slot: usize, _on: bool) {}
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        let r = self.inner.prefill(slot, start, tokens, candidates);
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
            step.row = Some(self.scripted(row));
        }
        step
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        // a decode step of a few milliseconds, as a real one is (as in dsml_stop_flush.rs and stop_in_batch.rs): at full CPU speed a
        // byte-level tool-call script of more than 64 tokens fills the request's bounded reply channel faster than a loaded test
        // machine drains it, and the request ends as backpressure
        std::thread::sleep(std::time::Duration::from_millis(4));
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

/// A server on the Inkling fixture whose engine emits `script`.
fn server_emitting(script: Vec<u32>) -> common::Server {
    let dir = inkling_dir();
    let vocab = Tok::from_dir(&dir).unwrap().vocab;
    let make = Arc::new(move || {
        let mm = ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1024, state_bytes_per_slot: 1 << 20, activation_reserve: 0 };
        let admission = Admission::new(1u64 << 30, 0, mm, 1).unwrap();
        let inner = MockBackend::new(vocab, 1, gb_engine::mock::Fault::None);
        let backend = ScriptBackend { inner, script: script.clone(), at: 0, last: RowOutput { ids: vec![], values: vec![] } };
        let engine = Engine::new(
            backend,
            admission,
            EngineConfig { max_rows: 64, max_drafts: 7, cost: CostModel::from_table(vec![(1, 1.0), (64, 2.0)]), drafting: false },
            Box::new(|| Box::new(NoDrafts) as Box<dyn Drafter>),
        );
        Box::new(engine) as Box<dyn ServeEngine>
    });
    common::start(Opts { max_model_len: 4096, dir: Some(dir), slots: 1, engine: Some(make), ..Default::default() })
}

fn body(stream: bool, extra: Value) -> Value {
    let mut b = json!({
        "model": "mock",
        "messages": [{"role": "user", "content": "What is 17*23? Answer briefly."}],
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": stream,
        "stream_options": {"include_usage": true}
    });
    for (k, v) in extra.as_object().cloned().unwrap_or_default() {
        b[k] = v;
    }
    b
}

/// A non-streaming reply as (reasoning_content, content, the whole JSON).
fn complete(script: Vec<u32>, extra: Value) -> (Option<String>, Option<String>, Value) {
    let s = server_emitting(script);
    let (st, b) = http(s.port, "POST", "/v1/chat/completions", Some(&body(false, extra)));
    assert_eq!(st, 200, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    let m = &v["choices"][0]["message"];
    (m["reasoning_content"].as_str().map(String::from), m["content"].as_str().map(String::from), v)
}

/// A streamed reply as (the reasoning deltas joined, the content deltas joined, the chunks).
fn stream(script: Vec<u32>, extra: Value) -> (String, String, Vec<Value>) {
    let s = server_emitting(script);
    let (st, b) = http(s.port, "POST", "/v1/chat/completions", Some(&body(true, extra)));
    assert_eq!(st, 200, "{b}");
    let chunks = sse(&b);
    let delta = |key: &str| -> String {
        chunks
            .iter()
            .filter_map(|c| c["choices"].as_array().and_then(|a| a.first()).and_then(|c| c["delta"][key].as_str()))
            .collect()
    };
    (delta("reasoning_content"), delta("content"), chunks)
}

fn usage_of(chunks: &[Value]) -> Value {
    chunks.iter().rev().find(|c| !c["usage"].is_null()).expect("a usage chunk")["usage"].clone()
}

fn finish_of(chunks: &[Value]) -> Value {
    chunks
        .iter()
        .filter_map(|c| c["choices"].as_array().and_then(|a| a.first()).map(|c| c["finish_reason"].clone()))
        .find(|f| !f.is_null())
        .expect("a finish reason")
}

#[test]
fn the_fixture_tokenizer_decodes_text_and_drops_the_markers() {
    let tok = Tok::from_dir(&inkling_dir()).unwrap();
    assert_eq!(tok.decode(&text("a b, 391."), true), "a b, 391.");
    assert_eq!(tok.decode(&think_then_answer(), true), "17*20=340, 17*3=51.391", "skip_special_tokens joins the blocks");
    for &(id, t) in MARKERS {
        assert_eq!(tok.token_to_id(t), Some(id), "{t}");
    }
}

#[test]
fn thinking_then_the_answer_splits_into_reasoning_and_content() {
    let script = think_then_answer();
    let (reasoning, content, v) = complete(script.clone(), json!({}));
    assert_eq!(reasoning.as_deref(), Some("17*20=340, 17*3=51."), "{v}");
    assert_eq!(content.as_deref(), Some("391"), "{v}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
    assert_eq!(v["usage"]["completion_tokens"], script.len(), "{v}");
    // <|message_model|><|content_thinking|>, the 19 thinking tokens, <|end_message|>
    assert_eq!(v["usage"]["completion_tokens_details"]["reasoning_tokens"], 22, "{v}");
}

#[test]
fn thinking_then_the_answer_splits_the_same_way_when_streamed() {
    let script = think_then_answer();
    let (reasoning, content, chunks) = stream(script.clone(), json!({}));
    assert_eq!(reasoning, "17*20=340, 17*3=51.");
    assert_eq!(content, "391");
    assert_eq!(finish_of(&chunks), "stop");
    let usage = usage_of(&chunks);
    assert_eq!(usage["completion_tokens"], script.len(), "{usage}");
    assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 22, "{usage}");
}

/// A reply held to a schema: the model may think first, as it does in any reply, and its answer is the JSON alone.
#[test]
fn a_json_reply_may_think_first_and_its_answer_is_the_json_alone() {
    const THOUGHT: &str = "17*20=340, 17*3=51.";
    const JSON: &str = "{\"product\": 391}";
    let held = |extra: Value| {
        let schema = json!({"type": "object", "properties": {"product": {"type": "integer"}}, "required": ["product"],
            "additionalProperties": false});
        let mut b = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": schema}}});
        extra.as_object().unwrap().iter().for_each(|(k, v)| b[k] = v.clone());
        b
    };
    let (thought, json) = (text(THOUGHT), text(JSON));
    let (think, answer, end): (&[u32], &[u32], &[u32]) = (&[MODEL, THINKING], &[MODEL, TEXT], &[END, END_SAMPLING]);
    for (script, reasoning) in [
        (ids(&[think, &thought, &[END], answer, &json, end]), THOUGHT),
        (ids(&[think, &thought, &[END], &json, end]), THOUGHT),
        (ids(&[answer, &json, end]), ""),
        (ids(&[&json, end]), ""),
    ] {
        let (r, c, v) = complete(script.clone(), held(json!({})));
        assert_eq!((r.as_deref().unwrap_or_default(), c.as_deref()), (reasoning, Some(JSON)), "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
        let (r, c, _) = stream(script, held(json!({})));
        assert_eq!((r.as_str(), c.as_str()), (reasoning, JSON), "streamed");
    }
    // a marker that would end the reasoning for the reader is not taken inside it, and no second block opens after it
    for script in [
        ids(&[think, &thought, &[INVOKE_JSON], &thought, &[END], answer, &json, end]),
        ids(&[think, &thought, &[MODEL], &thought, &[END], answer, &json, end]),
        ids(&[think, &thought, &[END, MODEL, THINKING], &json, end]),
    ] {
        let (_, c, v) = complete(script, held(json!({})));
        assert_eq!(c.as_deref(), Some(JSON), "{v}");
    }
    // the raw text has no reasoning field to hold a block: it is the JSON alone
    let raw = held(json!({"skip_special_tokens": false}));
    let (r, c, v) = complete(ids(&[&json, end]), raw);
    assert_eq!(r, None, "{v}");
    assert!(c.as_deref().unwrap_or_default().starts_with(JSON), "{v}");
}

#[test]
fn an_answer_without_a_thinking_block_is_all_content() {
    // effort `none`: the model is expected to write its answer block only
    let script = ids(&[&[MODEL, TEXT], &text("391"), &[END, END_SAMPLING]]);
    let (reasoning, content, v) = complete(script.clone(), json!({"chat_template_kwargs": {"reasoning_effort": "none"}}));
    assert_eq!(content.as_deref(), Some("391"), "{v}");
    assert!(reasoning.is_none_or(|r| r.is_empty()), "{v}");
    assert_eq!(v["usage"]["completion_tokens_details"]["reasoning_tokens"], 0, "{v}");
    // the OpenAI-style top-level field names the same level
    let (reasoning, content, chunks) = stream(script, json!({"reasoning_effort": "none"}));
    assert_eq!((reasoning.as_str(), content.as_str()), ("", "391"));
    assert_eq!(usage_of(&chunks)["completion_tokens_details"]["reasoning_tokens"], 0);
}

#[test]
fn several_blocks_join_in_order_and_a_header_is_never_shown() {
    // two thinking blocks around an answer block, each opened with a header: the header text is not shown anywhere
    let script = ids(&[
        &[MODEL],
        &text("hdr"),
        &[THINKING],
        &text("one "),
        &[END, MODEL, TEXT],
        &text("A"),
        &[END, MODEL, THINKING],
        &text("two"),
        &[END, MODEL, TEXT],
        &text("B"),
        &[END, END_SAMPLING],
    ]);
    let (reasoning, content, v) = complete(script.clone(), json!({}));
    assert_eq!((reasoning.as_deref(), content.as_deref()), (Some("one two"), Some("AB")), "{v}");
    // header (1 + 3), marker, 4, end; then header, marker, 3, end
    assert_eq!(v["usage"]["completion_tokens_details"]["reasoning_tokens"], 4 + 1 + 4 + 1 + 1 + 1 + 3 + 1, "{v}");
    let (reasoning, content, _) = stream(script, json!({}));
    assert_eq!((reasoning.as_str(), content.as_str()), ("one two", "AB"));
}

#[test]
fn a_reply_cut_inside_its_thinking_is_all_reasoning() {
    let script = ids(&[&[MODEL, THINKING], &text("still going")]);
    let s = server_emitting(script);
    let mut b = body(false, json!({}));
    b["max_tokens"] = json!(13);
    let (st, r) = http(s.port, "POST", "/v1/chat/completions", Some(&b));
    assert_eq!(st, 200, "{r}");
    let v: Value = serde_json::from_str(&r).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
    assert_eq!(v["choices"][0]["message"]["reasoning_content"], "still going", "{v}");
    assert!(v["choices"][0]["message"]["content"].as_str().is_none_or(str::is_empty), "{v}");
    assert_eq!(v["usage"]["completion_tokens_details"]["reasoning_tokens"], 13, "{v}");
}

#[test]
fn skip_special_tokens_false_is_the_raw_reply_with_its_markers() {
    let (reasoning, content, v) = complete(think_then_answer(), json!({"skip_special_tokens": false}));
    assert!(reasoning.is_none_or(|r| r.is_empty()), "{v}");
    assert_eq!(
        content.as_deref(),
        Some(
            "<|message_model|><|content_thinking|>17*20=340, 17*3=51.<|end_message|><|message_model|><|content_text|>391\
             <|end_message|><|content_model_end_sampling|>"
        ),
        "{v}"
    );
}

#[test]
fn a_completion_is_the_decoded_text_not_read_as_a_chat_reply() {
    // `/v1/completions` has no reply reader: the text is the decoded ids, every block joined, a header included
    let script = ids(&[&[MODEL], &text("hdr"), &[THINKING], &text("t"), &[END, MODEL, TEXT], &text("391"), &[END, END_SAMPLING]]);
    let s = server_emitting(script.clone());
    let req = json!({"model": "mock", "prompt": "17*23=", "max_tokens": 64, "temperature": 0.0});
    let (st, b) = http(s.port, "POST", "/v1/completions", Some(&req));
    assert_eq!(st, 200, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["choices"][0]["text"], "hdrt391", "{v}");
    assert_eq!(v["usage"]["completion_tokens"], script.len(), "{v}");
}

#[test]
fn the_reader_gives_the_same_split_however_the_ids_arrive() {
    let dir = inkling_dir();
    let tok = Tok::from_dir(&dir).unwrap();
    let format: Box<dyn ChatFormat> = FormatRegistry::builtin().open(&dir, None).unwrap();
    assert_eq!(format.id(), "inkling2");
    let start = ReplyStart { starts_in_reasoning: false, skip_special: true, tools: false };
    // a two-byte character split across two pushes, inside the thinking and inside the answer
    let e_acute: Vec<u32> = "\u{e9}".bytes().map(u32::from).collect();
    let script =
        ids(&[&[MODEL, THINKING], &text("caf"), &e_acute, &[END, MODEL, TEXT], &e_acute, &text("!"), &[END, END_SAMPLING]]);
    let run = |chunks: Vec<&[u32]>| {
        let mut r = format.reply_reader(&tok, start).expect("Inkling reads its reply from ids");
        let mut all = Split::default();
        for c in chunks {
            let s = r.push(&tok, c);
            all.reasoning += &s.reasoning;
            all.content += &s.content;
        }
        let s = r.finish(&tok);
        all.reasoning += &s.reasoning;
        all.content += &s.content;
        (all, r.reasoning_tokens())
    };
    let want = (Split { reasoning: "caf\u{e9}".into(), content: "\u{e9}!".into() }, 2 + 5 + 1);
    assert_eq!(run(vec![&script[..]]), want);
    assert_eq!(run(script.iter().map(std::slice::from_ref).collect()), want);
    assert_eq!(run(vec![&script[..6], &script[6..11], &script[11..]]), want);
    // a prompt that ends on the open thinking marker (a prefilled reply) starts in the reasoning
    let mut r = format.reply_reader(&tok, ReplyStart { starts_in_reasoning: true, ..start }).unwrap();
    let s = r.push(&tok, &ids(&[&text("x"), &[END, MODEL, TEXT], &text("y"), &[END]]));
    assert_eq!((s.reasoning.as_str(), s.content.as_str(), r.reasoning_tokens()), ("x", "y", 2));
    // the raw reply (`skip_special_tokens: false`) is not read
    assert!(format.reply_reader(&tok, ReplyStart { skip_special: false, ..start }).is_none());
}

#[test]
fn the_declared_reasoning_capabilities_check_ok_against_the_fixture() {
    let dir = inkling_dir();
    let tok = Tok::from_dir(&dir).unwrap();
    let format: Box<dyn ChatFormat> = FormatRegistry::builtin().open(&dir, None).unwrap();
    let s = gb_server::reasoning_caps::ReasoningSupport::for_format(&*format, &tok, false);
    assert_eq!(s.verdict.name(), "ok", "{:?}", s.findings);
    assert_eq!((s.open_id, s.close_id), (Some(THINKING), Some(END)));
    assert!(s.caps.template_thinks_by_default);
    let line = s.log_line();
    assert!(line.contains("source=declared verdict=ok"), "{line}");
}

/// The pack's own tokenizer (`REXL3_INKLING2_DIR`, the model folder; skipped without it): every marker is one special token, and a reply
/// written as the template writes an assistant turn is read back into its reasoning and its answer.
#[test]
fn the_packs_tokenizer_reads_a_reply_written_as_the_template_writes_it() {
    let Some(d) = std::env::var("REXL3_INKLING2_DIR").ok().map(PathBuf::from).filter(|p| p.join("tokenizer.json").exists())
    else {
        return eprintln!("REXL3_INKLING2_DIR not set: skipping");
    };
    let tok = Tok::from_dir(&d).unwrap();
    let format: Box<dyn ChatFormat> = FormatRegistry::builtin().open(&d, None).unwrap();
    assert_eq!(format.id(), "inkling2");
    for (t, id) in [
        ("<|message_user|>", 200_000),
        ("<|message_model|>", 200_001),
        ("<|content_text|>", 200_004),
        ("<|content_model_end_sampling|>", 200_006),
        ("<|content_thinking|>", 200_008),
        ("<|end_message|>", 200_010),
        ("<|content_invoke_tool_json|>", 200_049),
    ] {
        assert_eq!(tok.token_to_id(t), Some(id), "{t}");
    }
    let reply = "<|message_model|><|content_thinking|>The user asks 17*23. 17*20=340, 17*3=51, total 391.<|end_message|>\
                 <|message_model|><|content_text|>391<|end_message|><|content_model_end_sampling|>";
    let ids = tok.encode(reply).unwrap();
    for m in [200_001, 200_008, 200_010, 200_004, 200_006] {
        assert!(ids.contains(&m), "{m} is not one token in {ids:?}");
    }
    assert_eq!(tok.decode(&ids, true), "The user asks 17*23. 17*20=340, 17*3=51, total 391.391", "what the server showed before");
    let start = ReplyStart { starts_in_reasoning: false, skip_special: true, tools: false };
    let mut r = format.reply_reader(&tok, start).unwrap();
    let mut all = Split::default();
    for id in &ids {
        let s = r.push(&tok, std::slice::from_ref(id));
        all.reasoning += &s.reasoning;
        all.content += &s.content;
    }
    let s = r.finish(&tok);
    all.reasoning += &s.reasoning;
    all.content += &s.content;
    assert_eq!(all, Split { reasoning: "The user asks 17*23. 17*20=340, 17*3=51, total 391.".into(), content: "391".into() });
    let thinking_end = ids.iter().position(|&t| t == 200_010).unwrap();
    assert_eq!(r.reasoning_tokens(), thinking_end + 1, "the thinking block through its <|end_message|>");
    let s = gb_server::reasoning_caps::ReasoningSupport::for_format(&*format, &tok, false);
    assert_eq!(s.verdict.name(), "ok", "{:?}", s.findings);
    assert_eq!((s.open_id, s.close_id), (Some(200_008), Some(200_010)));
    // the pack stop set: the eos, then the role tokens that open a turn; never <|message_model|> or <|end_message|>
    assert_eq!(reply_stop_set(&tok, &*format), vec![200_006, 200_000, 200_002, 200_003, 200_028]);
}

#[test]
fn the_models_listing_advertises_the_templates_levels_and_its_default() {
    let s = server_emitting(Vec::new());
    let (st, b) = http(s.port, "GET", "/v1/models", None);
    assert_eq!(st, 200, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    let r = &v["data"][0]["reasoning"];
    assert_eq!(r["verdict"], "ok", "{r}");
    let levels: Vec<&str> = r["levels"].as_array().unwrap().iter().map(|l| l["name"].as_str().unwrap()).collect();
    assert_eq!(levels, ["none", "minimal", "low", "medium", "high", "xhigh", "max"], "{r}");
    assert_eq!(r["default"]["thinks"], true, "the template's 0.9 thinks: {r}");
    assert_eq!(r["budget"]["supported"], false, "{r}");
    assert_eq!(
        r["request_fields"],
        json!([
            "reasoning_effort",
            "chat_template_kwargs.reasoning_effort",
            "chat_template_kwargs.enable_thinking",
            "chat_template_kwargs.preserve_thinking"
        ]),
        "{r}"
    );
    assert_eq!(
        r["accepted_inert"],
        json!(["enable_thinking", "preserve_thinking"]),
        "accepted, noted, never advertised as controls: {r}"
    );
    // a field the model does not take is refused by name
    let (st, b) = http(s.port, "POST", "/v1/chat/completions", Some(&body(false, json!({"max_reasoning_tokens": 16}))));
    assert_eq!(st, 400, "{b}");
    assert!(b.contains("max_reasoning_tokens"), "{b}");
}

fn tools() -> Value {
    json!({"tools": [
        {"type": "function", "function": {"name": "get_weather", "description": "Weather in a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
        {"type": "function", "function": {"name": "get_time", "description": "Time in a zone",
            "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}}
    ]})
}

/// One tool call block as the model writes it: `<|message_model|>NAME<|content_invoke_tool_json|>{"name":...,"args":...}<|end_message|>`.
fn call(name: &str, args: &str) -> Vec<u32> {
    ids(&[&[MODEL], &text(name), &[INVOKE_JSON], &text(&format!("{{\"name\":\"{name}\",\"args\":{args}}}")), &[END]])
}

fn think_then_calls(calls: &[(&str, &str)]) -> Vec<u32> {
    let mut v = ids(&[&[MODEL, THINKING], &text("Need the tools."), &[END]]);
    for (n, a) in calls {
        v.extend(call(n, a));
    }
    v.push(END_SAMPLING);
    v
}

/// The streamed calls, by index: (name, arguments).
fn streamed_calls(chunks: &[Value]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for c in chunks {
        let Some(tcs) = c["choices"].as_array().and_then(|a| a.first()).and_then(|c| c["delta"]["tool_calls"].as_array()) else {
            continue;
        };
        for tc in tcs {
            let i = tc["index"].as_u64().unwrap() as usize;
            if out.len() <= i {
                out.resize(i + 1, (String::new(), String::new()));
            }
            out[i].0 += tc["function"]["name"].as_str().unwrap_or("");
            out[i].1 += tc["function"]["arguments"].as_str().unwrap_or("");
        }
    }
    out
}

#[test]
fn thinking_then_a_tool_call_is_a_call_and_its_name_never_reaches_the_content() {
    let script = think_then_calls(&[("get_weather", r#"{"city":"Paris"}"#)]);
    let (reasoning, content, v) = complete(script.clone(), tools());
    assert_eq!(reasoning.as_deref(), Some("Need the tools."), "{v}");
    assert!(content.is_none_or(|c| c.is_empty()), "the header leaked: {v}");
    let tc = &v["choices"][0]["message"]["tool_calls"];
    assert_eq!(tc.as_array().map(Vec::len), Some(1), "{v}");
    assert_eq!(tc[0]["function"]["name"], "get_weather", "{v}");
    assert_eq!(tc[0]["function"]["arguments"], r#"{"city":"Paris"}"#, "{v}");
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
    assert_eq!(v["usage"]["completion_tokens"], script.len(), "{v}");
    let (reasoning, content, chunks) = stream(script, tools());
    assert_eq!(reasoning, "Need the tools.");
    assert_eq!(content, "", "the header leaked into the stream");
    assert_eq!(streamed_calls(&chunks), vec![("get_weather".to_string(), r#"{"city":"Paris"}"#.to_string())]);
    assert_eq!(finish_of(&chunks), "tool_calls");
}

#[test]
fn two_parallel_tool_calls_are_two_calls_streamed_and_not() {
    let script = think_then_calls(&[("get_weather", r#"{"city":"Paris"}"#), ("get_time", r#"{"tz":"CET"}"#)]);
    let want = vec![
        ("get_weather".to_string(), r#"{"city":"Paris"}"#.to_string()),
        ("get_time".to_string(), r#"{"tz":"CET"}"#.to_string()),
    ];
    let (_, content, v) = complete(script.clone(), tools());
    assert!(content.is_none_or(|c| c.is_empty()), "{v}");
    let got: Vec<(String, String)> = v["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| (t["function"]["name"].as_str().unwrap().into(), t["function"]["arguments"].as_str().unwrap().into()))
        .collect();
    assert_eq!(got, want, "{v}");
    let (_, content, chunks) = stream(script.clone(), tools());
    assert_eq!(content, "");
    assert_eq!(streamed_calls(&chunks), want);
    // `parallel_tool_calls: false` ends the reply at the first call
    let mut one = tools();
    one["parallel_tool_calls"] = json!(false);
    let (_, _, v) = complete(script, one);
    assert_eq!(v["choices"][0]["message"]["tool_calls"].as_array().map(Vec::len), Some(1), "{v}");
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather", "{v}");
}

#[test]
fn text_before_a_call_stays_and_the_name_in_the_json_wins_over_the_header() {
    // an answer block, then a call whose header disagrees with its JSON: the JSON's name is the call's
    let script = ids(&[
        &[MODEL, TEXT],
        &text("Checking."),
        &[END, MODEL],
        &text("weather"),
        &[INVOKE_JSON],
        &text(r#"{"name":"get_weather","args":{"city":"Oslo"}}"#),
        &[END, END_SAMPLING],
    ]);
    let (_, content, v) = complete(script.clone(), tools());
    assert_eq!(content.as_deref(), Some("Checking."), "{v}");
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather", "{v}");
    let (_, content, chunks) = stream(script, tools());
    assert_eq!(content, "Checking.");
    assert_eq!(streamed_calls(&chunks), vec![("get_weather".to_string(), r#"{"city":"Oslo"}"#.to_string())]);
}

#[test]
fn a_call_block_without_tools_in_the_request_is_its_json_as_content() {
    let script = think_then_calls(&[("get_weather", r#"{"city":"Paris"}"#)]);
    let (_, content, v) = complete(script, json!({}));
    assert_eq!(content.as_deref(), Some(r#"{"name":"get_weather","args":{"city":"Paris"}}"#), "{v}");
    assert!(v["choices"][0]["message"]["tool_calls"].is_null(), "{v}");
}

#[test]
fn the_stop_set_is_the_eos_and_the_role_tokens_that_open_a_turn() {
    let dir = inkling_dir();
    let tok = Tok::from_dir(&dir).unwrap();
    let format: Box<dyn ChatFormat> = FormatRegistry::builtin().open(&dir, None).unwrap();
    assert_eq!(tok.eos, vec![END_SAMPLING]);
    let stop = reply_stop_set(&tok, &*format);
    assert_eq!(stop, vec![END_SAMPLING, USER, SYSTEM, TOOL, BEGIN]);
    for t in [MODEL, END, THINKING, TEXT, INVOKE_JSON] {
        assert!(!stop.contains(&t), "{t} would end the reply inside its own blocks");
    }
}

#[test]
fn a_second_model_block_does_not_end_the_reply_and_a_role_token_does() {
    // the second <|message_model|> (thinking, then the answer) is part of the reply: every scripted token is generated
    let script = think_then_answer();
    let (_, content, v) = complete(script.clone(), json!({}));
    assert_eq!(content.as_deref(), Some("391"), "{v}");
    assert_eq!(v["usage"]["completion_tokens"], script.len(), "{v}");
    // a role token after the answer opens a second turn: the reply ends there, the role token counted, nothing after it shown
    for role in [USER, SYSTEM, TOOL, BEGIN] {
        let mut script = think_then_answer();
        script.pop(); // no eos: the model runs on into a new turn
        let at = script.len() + 1;
        script.extend(ids(&[&[role, TEXT], &text("again"), &[END]]));
        let (reasoning, content, v) = complete(script.clone(), json!({}));
        assert_eq!(v["choices"][0]["finish_reason"], "stop", "{role}: {v}");
        assert_eq!(v["usage"]["completion_tokens"], at, "{role}: the reply ran past the role token: {v}");
        assert_eq!((reasoning.as_deref(), content.as_deref()), (Some("17*20=340, 17*3=51."), Some("391")), "{role}: {v}");
        let (_, content, chunks) = stream(script, json!({}));
        assert_eq!(content, "391", "{role}");
        assert_eq!(usage_of(&chunks)["completion_tokens"], at, "{role}");
        assert_eq!(finish_of(&chunks), "stop", "{role}");
    }
}

#[test]
fn enable_and_preserve_thinking_are_accepted_and_noted_streamed_and_not() {
    use gb_server::formats::inkling2::{ENABLE_THINKING_NOTE, PRESERVE_THINKING_NOTE};
    let s = server_emitting(Vec::new());
    for (var, note) in [("enable_thinking", ENABLE_THINKING_NOTE), ("preserve_thinking", PRESERVE_THINKING_NOTE)] {
        for v in [true, false] {
            for streamed in [false, true] {
                let mut b = body(streamed, json!({"chat_template_kwargs": {var: v}}));
                b["max_tokens"] = json!(4);
                let r =
                    common::http_timeout(s.port, "POST", "/v1/chat/completions", Some(&b), std::time::Duration::from_secs(60));
                assert_eq!(r.status, 200, "{var}={v} stream={streamed}: {}", r.body);
                assert_eq!(r.header("x-rexl3-note"), Some(note), "{var}={v} stream={streamed}: {:?}", r.headers);
            }
        }
    }
    // a request without them carries no note
    let r = common::http_timeout(
        s.port,
        "POST",
        "/v1/chat/completions",
        Some(&body(false, json!({}))),
        std::time::Duration::from_secs(60),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(r.header("x-rexl3-note").is_none(), "{:?}", r.headers);
}
