//! MiniCPM5 smartness: special-tokenized tool markup survives `skip_special_tokens`, generated `<|im_start|>`
//! terminates a reply, reasoning capabilities verify against the real template, multi-turn reasoning is preserved,
//! and the hardened XML-ish tool parser is CDATA/entity/quote aware. These tests use the byte-level mock tokenizer
//! plus MiniCPM5's committed template/config; no model or GPU is needed.

mod common;

use common::{http, sse, Opts};
use gb_engine::mock::MockBackend;
use gb_engine::{Backend, Drafter, Engine, EngineConfig, ImageSpan, NoDrafts, PrefillStep, RowOutput, RowRequest, ServeEngine};
use gb_sched::{Admission, CostModel, ModelMemory};
use gb_server::chat_format::{ChatFormat, FormatRegistry};
use gb_server::reasoning_caps::Verdict;
use gb_server::tokenizer::Tok;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// The fixture tokenizer already carries `<|im_start|>`/`<|im_end|>`/`<think>`/`</think>` at these ids. The MiniCPM5
// tool markup specials are appended contiguously after it (their numeric values do not matter here; being special does).
const ENDOFTEXT: u32 = 256;
const IM_START: u32 = 257;
const IM_END: u32 = 258;
const THINK_CLOSE: u32 = 264;
const FUNCTION_OPEN: u32 = 272;
const FUNCTION_CLOSE: u32 = 273;
const PARAM_OPEN: u32 = 274;
const PARAM_CLOSE: u32 = 275;

fn minicpm_mock_dir() -> PathBuf {
    let fx = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/minicpm5_moe");
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let uniq = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rexl3-minicpm5-smart-{}-{uniq}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let mut tok: Value = serde_json::from_str(&std::fs::read_to_string(fx.join("mock_model/tokenizer.json")).unwrap()).unwrap();
    let added = tok["added_tokens"].as_array_mut().unwrap();
    for (id, content) in
        [(FUNCTION_OPEN, "<function"), (FUNCTION_CLOSE, "</function>"), (PARAM_OPEN, "<param"), (PARAM_CLOSE, "</param>")]
    {
        added.push(json!({
            "id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
            "normalized": false, "special": true
        }));
    }
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_string(&tok).unwrap()).unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        format!("{{\"eos_token_id\": [{IM_END}, {ENDOFTEXT}], \"temperature\": 1.0}}"),
    )
    .unwrap();
    std::fs::copy(testdata.join("chat_template.jinja"), dir.join("chat_template.jinja")).unwrap();
    std::fs::copy(testdata.join("config.json"), dir.join("config.json")).unwrap();
    dir
}

/// A backend that emits a fixed token script, exactly as the role-stop tests do: the mock keeps the KV/state machine
/// valid and the scripted high-logit candidate is the greedy token.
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
        // Keep the scripted CPU engine at a small decode-step cadence; at full speed a hundred one-token messages can fill
        // the bounded reply channel before the non-streaming response task drains it (see parallel_tool_calls_field.rs).
        std::thread::sleep(std::time::Duration::from_millis(1));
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

fn server_emitting(script: Vec<u32>) -> common::Server {
    let dir = minicpm_mock_dir();
    let vocab = Tok::from_dir(&dir).unwrap().vocab;
    let make = Arc::new(move || {
        let mm = ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1024, state_bytes_per_slot: 1 << 20, activation_reserve: 0 };
        let admission = Admission::new(1u64 << 30, 0, mm, 1).unwrap();
        let backend =
            ScriptBackend { inner: MockBackend::new(vocab, 1, gb_engine::mock::Fault::None), script: script.clone(), at: 0 };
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

fn encode_into(tok: &Tok, out: &mut Vec<u32>, text: &str) {
    out.extend(tok.encode(text).unwrap());
}

/// Close the prompt's open think block, say a few reasoning words, then emit a MiniCPM5 tool call in which every
/// structural angle bracket is one of the special added tokens. The CDATA value deliberately contains both closing
/// markers; the outer call must not close at either one. Single quotes and whitespace exercise the tolerant parser.
fn tool_call_script(tok: &Tok) -> Vec<u32> {
    let mut out = Vec::new();
    encode_into(tok, &mut out, "I will inspect the file.");
    out.push(THINK_CLOSE);
    encode_into(tok, &mut out, "\n");
    out.push(FUNCTION_OPEN);
    encode_into(tok, &mut out, " name = 'read_file'>");
    out.push(PARAM_OPEN);
    encode_into(tok, &mut out, " name = 'path'>\n<![CDATA[first </param> second </function> third]]>\n");
    out.push(PARAM_CLOSE);
    out.push(PARAM_OPEN);
    encode_into(tok, &mut out, " name=\"limit\">");
    encode_into(tok, &mut out, "5");
    out.push(PARAM_CLOSE);
    out.push(FUNCTION_CLOSE);
    out.push(IM_END);
    out
}

fn tool_body(stream: bool) -> Value {
    json!({
        "model": "mock",
        "messages": [{"role": "user", "content": "Read the file"}],
        "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "limit": {"type": "integer"}
        }}}}],
        "max_tokens": 256,
        "temperature": 0.0,
        "skip_special_tokens": true,
        "chat_template_kwargs": {"enable_thinking": true},
        "stream": stream,
        "stream_options": {"include_usage": true}
    })
}

fn assert_preserved_tool_call(v: &Value) {
    let msg = &v["choices"][0]["message"];
    let calls = msg["tool_calls"].as_array().expect("the special-tokenized markup must parse as a tool call");
    assert_eq!(calls.len(), 1, "{v}");
    assert_eq!(calls[0]["function"]["name"], "read_file");
    let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["path"], "first </param> second </function> third", "CDATA closing markers truncated the value: {args}");
    assert_eq!(args["limit"], 5);
    let content = msg["content"].as_str().unwrap_or("");
    for marker in ["<function", "</function>", "<param", "</param>", "<|im_end|>"] {
        assert!(!content.contains(marker), "{marker} leaked into content: {content:?}");
    }
    assert_eq!(msg["reasoning_content"], "I will inspect the file.", "{msg}");
}

#[test]
fn special_tool_tokens_survive_skip_special_and_parse_end_to_end_non_streaming() {
    let dir = minicpm_mock_dir();
    let tok = Tok::from_dir(&dir).unwrap();
    // The fixture models the real tokenizer's relevant property: these four pieces of markup are special added tokens.
    for (id, text) in
        [(FUNCTION_OPEN, "<function"), (FUNCTION_CLOSE, "</function>"), (PARAM_OPEN, "<param"), (PARAM_CLOSE, "</param>")]
    {
        assert_eq!(tok.token_to_id(text), Some(id));
        assert_eq!(tok.decode(&[id], true), "", "{text} is not special");
    }

    let s = server_emitting(tool_call_script(&tok));
    let (st, b) = http(s.port, "POST", "/v1/chat/completions", Some(&tool_body(false)));
    assert_eq!(st, 200, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_preserved_tool_call(&v);
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
}

#[test]
fn special_tool_tokens_survive_skip_special_and_parse_end_to_end_streaming() {
    let dir = minicpm_mock_dir();
    let tok = Tok::from_dir(&dir).unwrap();
    let s = server_emitting(tool_call_script(&tok));
    let (st, b) = http(s.port, "POST", "/v1/chat/completions", Some(&tool_body(true)));
    assert_eq!(st, 200, "{b}");
    let chunks = sse(&b);
    let calls: Vec<&Value> = chunks
        .iter()
        .filter_map(|c| c["choices"].as_array()?.first()?.as_object()?.get("delta"))
        .filter_map(|d| d["tool_calls"].as_array())
        .flatten()
        .collect();
    assert_eq!(calls.len(), 1, "stream chunks: {chunks:?}");
    assert_eq!(calls[0]["function"]["name"], "read_file");
    let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["path"], "first </param> second </function> third");
    let content: String = chunks
        .iter()
        .filter_map(|c| c["choices"].as_array().and_then(|a| a.first()).and_then(|c| c["delta"]["content"].as_str()))
        .collect();
    assert!(!content.contains("<function") && !content.contains("</function>"), "{content:?}");
}

#[test]
fn a_generated_im_start_terminates_the_reply() {
    let script = vec![THINK_CLOSE, b'4' as u32, IM_START, THINK_CLOSE, b'4' as u32, IM_END];
    let s = server_emitting(script);
    let (st, b) = http(
        s.port,
        "POST",
        "/v1/chat/completions",
        Some(&json!({
            "model": "mock", "messages": [{"role": "user", "content": "2+2?"}],
            "max_tokens": 16, "temperature": 0.0, "stream": false,
            "chat_template_kwargs": {"enable_thinking": true}
        })),
    );
    assert_eq!(st, 200, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
    assert_eq!(v["usage"]["completion_tokens"], 3, "the reply ran into the next role turn: {v}");
    let content = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
    assert_eq!(content.matches('4').count(), 1, "the second role turn was emitted: {content:?}");
    assert!(!content.contains("<|im_start|>"), "the role token leaked: {content:?}");
    // The stop set itself is eos plus exactly the MiniCPM5 role-open token.
    let dir = minicpm_mock_dir();
    let tok = Tok::from_dir(&dir).unwrap();
    let format: Box<dyn ChatFormat> = FormatRegistry::builtin().open(&dir, None).unwrap();
    assert_eq!(format.reply_role_stops(&tok), vec![IM_START]);
    assert_eq!(gb_server::http::reply_stop_set(&tok, &*format), vec![IM_END, ENDOFTEXT, IM_START]);
}

#[test]
fn reasoning_capabilities_verify_and_reasoning_round_trips_into_the_template() {
    let dir = minicpm_mock_dir();
    let tok = Tok::from_dir(&dir).unwrap();
    let format: Box<dyn ChatFormat> = FormatRegistry::builtin().open(&dir, None).unwrap();
    assert_eq!(format.id(), "minicpm5");
    let support = gb_server::reasoning_caps::ReasoningSupport::for_format(&*format, &tok, false);
    assert_eq!(support.verdict, Verdict::Ok, "findings: {:?}", support.findings);
    assert!(support.caps.budget, "the one-token </think> marker enables max_reasoning_tokens");
    assert_eq!(support.close_id, Some(THINK_CLOSE));
    assert!(support.caps.aliases.iter().flat_map(|t| t.aliases.iter()).any(|a| a.name == "reasoning_effort"));

    let messages = json!([
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer", "reasoning": "because the facts imply it"},
        {"role": "user", "content": "next"}
    ]);
    let original = messages.clone();
    let mut kwargs = Map::new();
    kwargs.insert("add_generation_prompt".into(), json!(true));
    let rendered = format.render(&messages, &kwargs).unwrap();
    assert!(
        rendered.text.contains("<|im_start|>assistant\n<think>\nbecause the facts imply it\n</think>\n\nanswer<|im_end|>"),
        "the reasoning field did not round-trip as reasoning_content: {}",
        rendered.text
    );
    assert_eq!(messages, original, "render normalization must clone, not mutate the request");

    // An explicit reasoning_content field wins over the compatibility alias.
    let messages = json!([
        {"role": "assistant", "content": "answer", "reasoning": "alias", "reasoning_content": "canonical"},
        {"role": "user", "content": "next"}
    ]);
    let rendered = format.render(&messages, &kwargs).unwrap();
    assert!(rendered.text.contains("canonical"), "{}", rendered.text);
    assert!(!rendered.text.contains("alias"), "{}", rendered.text);
}

#[test]
fn the_hardened_minicpm5_parser_handles_cdata_entities_quotes_and_stream_splits() {
    let schemas = gb_server::tools::ToolSchemas::from_request(&json!({
        "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "limit": {"type": "integer"}
        }}}}]
    }))
    .unwrap();
    let raw = concat!(
        "before\n",
        "<function name = 'read_file'>",
        "<param name = 'path'>  \n<![CDATA[x</param>y</function>z]]>\t\n</param>",
        "<param name=\"limit\">&#x35;</param>",
        "</function>",
        "<function name=\"read_file\"><param name='path'>a&lt;&amp;&#65;&#x42;&quot;q&quot;&apos;</param></function>"
    );
    for step in [1usize, 2, 3, 7, 16, raw.len()] {
        let mut sp = gb_server::tools::ToolSplitter::with_syntax(schemas.clone(), gb_server::tools::MINICPM5_TOOL_SYNTAX);
        let (mut text, mut calls) = (String::new(), Vec::new());
        for piece in raw.as_bytes().chunks(step) {
            let (t, c) = sp.push(std::str::from_utf8(piece).unwrap());
            text.push_str(&t);
            calls.extend(c);
        }
        let (tail, c) = sp.finish();
        text.push_str(&tail);
        calls.extend(c);
        assert_eq!(text, "before", "step {step}: {text:?}");
        assert_eq!(calls.len(), 2, "step {step}: {calls:?}");
        let first: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(first["path"], "x</param>y</function>z", "step {step}");
        assert_eq!(first["limit"], 5, "step {step}");
        let second: Value = serde_json::from_str(&calls[1].arguments).unwrap();
        assert_eq!(second["path"], "a<&AB\"q\"'", "step {step}");
    }
}

#[test]
fn non_tool_function_identifier_does_not_stall_streaming_and_split_cdata_decodes_cleanly() {
    let schemas = gb_server::tools::ToolSchemas::from_request(&json!({
        "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}
        }}}}]
    }))
    .unwrap();

    // Non-call prose starting with `<function` without whitespace must stream immediately instead of buffering until EOS.
    let mut sp = gb_server::tools::ToolSplitter::with_syntax(schemas.clone(), gb_server::tools::MINICPM5_TOOL_SYNTAX);
    let (t1, c1) = sp.push("use <function_name(a, b) now");
    assert!(c1.is_empty());
    assert_eq!(t1, "use <function_name(a, b) now");
    let (t2, c2) = sp.finish();
    assert!(t2.is_empty() && c2.is_empty());

    // XML-escaped `]]>` split across adjacent CDATA sections must decode to literal `]]>`.
    let escaped = r#"<function name="read_file"><param name="path"><![CDATA[foo]]]]><![CDATA[>bar]]></param></function>"#;
    let mut sp = gb_server::tools::ToolSplitter::with_syntax(schemas, gb_server::tools::MINICPM5_TOOL_SYNTAX);
    let (t, mut calls) = sp.push(escaped);
    let (tail, more) = sp.finish();
    calls.extend(more);
    assert!(t.is_empty() && tail.is_empty());
    assert_eq!(calls.len(), 1);
    let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
    assert_eq!(args["path"], "foo]]>bar");
}
