//! The Mistral v15 chat format against the reference (`mistral_common`, unmodified, on a model's own `tekken.json`): the token ids
//! of every conversation must be equal, id for id, and a conversation the reference refuses must be refused.
//!
//! Needs `REXL3_TEKKEN_REF_DIR`: a folder with `tekken.json` and the reference's vectors in `chat-*.jsonl`, one JSON object per line:
//! `{"name", "mode", "request", "ids"}`, or `{..., "error": {"type", "message"}}` where the reference refuses the request. `mode` is
//! `prompt` (a serving prompt) or `finished` (a whole conversation ending with an assistant turn and its end token). An image part
//! carries `"_size": [width, height]`. The tests are `#[ignore]` (run them with `--ignored`) and print `not run:` without it. CPU only. The vectors are made by a script kept with the reference
//! environment: the model's tokenizer file is not part of this repository.
//!
//! The replies are also read back in CI, without the model's file, on a small tokenizer (`common/toy_tekken.rs`): there the ids of a
//! conversation are this encoder's own, which the reference checks above hold to the reference on the real file.

#[path = "common/toy_tekken.rs"]
mod toy_tekken;

use gb_server::chat_format::{ChatFormat, ReplyStart};
use gb_server::formats::mistral::{self, Mode, Request};
use gb_server::tekken::Tekken;
use gb_server::tokenizer::Tok;
use gb_server::tools::ToolSchemas;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

fn dir() -> Option<PathBuf> {
    let Ok(dir) = std::env::var("REXL3_TEKKEN_REF_DIR") else {
        eprintln!("not run: REXL3_TEKKEN_REF_DIR is not set");
        return None;
    };
    Some(PathBuf::from(dir))
}

fn files(dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("the reference folder")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix) && n.ends_with(".jsonl")))
        .collect();
    out.sort();
    out
}

fn rows(path: &Path) -> Vec<Value> {
    let text = std::fs::read_to_string(path).expect("a vector file");
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).expect("a JSON row")).collect()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().expect("an id list").iter().map(|x| x.as_u64().expect("an id") as u32).collect()
}

fn name(p: &Path) -> String {
    p.file_name().unwrap().to_string_lossy().into_owned()
}

/// The `[width, height]` of every image part of the request's messages, in the order the prompt has the images.
fn image_sizes(request: &Value) -> Result<Vec<(usize, usize)>, String> {
    let size = |at: &mistral::ImageAt| {
        let s = request["messages"][at.message]["content"][at.part]["_size"].as_array().expect("an image part's `_size`");
        (s[0].as_u64().unwrap() as usize, s[1].as_u64().unwrap() as usize)
    };
    Ok(mistral::image_order(&request["messages"])?.iter().map(size).collect())
}

/// The reference checks a schema against the JSON Schema Draft 7 meta-schema; this engine does not (the module's stated difference).
fn draft7_refusal(error: &Value) -> bool {
    let (ty, msg) = (error["type"].as_str().unwrap_or(""), error["message"].as_str().unwrap_or(""));
    ty == "InvalidToolSchemaException" || msg.contains("Draft 7")
}

fn encode(tekken: &Tekken, r: &Value) -> Result<Vec<u32>, String> {
    let mode = if r["mode"] == "finished" { Mode::Finished } else { Mode::Prompt };
    let ids = mistral::encode_request(tekken, &Request::from_object(&r["request"]), mode)?;
    let sizes = image_sizes(&r["request"])?;
    if sizes.is_empty() {
        return Ok(ids);
    }
    let cfg = tekken.settings.image.ok_or("tekken.json declares no image settings")?;
    let grids = sizes.iter().map(|&(w, h)| mistral::image_grid(&cfg, w, h)).collect::<Result<Vec<_>, _>>()?;
    let id = |s: &str| tekken.special_id(s).ok_or_else(|| format!("no {s}"));
    Ok(mistral::expand_images(&ids, &grids, id("[IMG]")?, id("[IMG_BREAK]")?, id("[IMG_END]")?)?.0)
}

#[test]
#[ignore = "needs REXL3_TEKKEN_REF_DIR: a folder with tekken.json and the reference's chat-*.jsonl vectors"]
fn chat_ids_and_refusals_equal_the_reference() {
    let Some(dir) = dir() else { return };
    let tekken = Tekken::from_file(&dir.join("tekken.json")).expect("tekken.json");
    let files = files(&dir, "chat-");
    assert!(!files.is_empty(), "no chat-*.jsonl in the reference folder");
    let mut bad = Vec::new();
    for f in &files {
        let (mut equal, mut refused, mut tokens, mut draft7) = (0, 0, 0, 0);
        for r in rows(f) {
            let label = format!("{} `{}`", name(f), r["name"].as_str().unwrap_or("?"));
            match (encode(&tekken, &r), r.get("ids"), r.get("error")) {
                (Ok(got), Some(want), _) => {
                    let want = ids(want);
                    if got == want {
                        equal += 1;
                        tokens += want.len();
                    } else {
                        let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                        let near = |v: &[u32]| tekken.decode(&v[at.saturating_sub(8)..v.len().min(at + 8)], false);
                        bad.push(format!("{label}: differs at token {at}: got {:?}, reference {:?}", near(&got), near(&want)));
                    }
                }
                (Err(_), None, Some(_)) => refused += 1,
                (Ok(_), None, Some(e)) if draft7_refusal(e) => draft7 += 1,
                (Ok(_), None, Some(e)) => bad.push(format!("{label}: rendered, but the reference refuses it: {}", e["message"])),
                (Err(e), Some(_), _) => bad.push(format!("{label}: refused ({e}), but the reference renders it")),
                (_, None, None) => panic!("{label}: a record with neither ids nor error"),
            }
        }
        eprintln!("{}: {equal} equal ({tokens} tokens), {refused} refused by both, {draft7} refused by the reference's schema check only", name(f));
    }
    assert!(bad.is_empty(), "{} conversations differ:\n{}", bad.len(), bad[..bad.len().min(25)].join("\n"));
}

/// The same prompts through the server's types: the pack's tokenizer (`Tok`) and the registered format.
#[test]
#[ignore = "needs REXL3_TEKKEN_REF_DIR: a folder with tekken.json and the reference's chat-*.jsonl vectors"]
fn the_server_path_gives_the_same_prompt_ids() {
    let Some(dir) = dir() else { return };
    let tok = Tok::from_dir_tekken(&dir).expect("the tokenizer of a folder with tekken.json");
    let format = (mistral::ENTRY.open)(&dir).expect("the format");
    let stops = gb_server::http::reply_stop_set(&tok, &*format);
    assert_eq!(stops, [2, 1, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 17, 18, 36, 37]);
    let caps = format.reasoning_capabilities().expect("declared capabilities");
    assert_eq!(caps.levels.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["low", "high", "max"]);
    // the boot check: the format has no template to check the declared controls against (they are checked by the format's own tests,
    // which render every level), and the markers are the tokenizer's
    let support = gb_server::reasoning_caps::ReasoningSupport::for_format(&*format, &tok, false);
    eprintln!("{}", support.log_line());
    assert_eq!(support.verdict, gb_server::reasoning_caps::Verdict::Unchecked, "{:?}", support.findings);
    assert!(support.findings.is_empty() && support.unread.is_empty());
    assert_eq!((support.open_id, support.close_id), (Some(34), Some(35)));
    assert_eq!(support.caps.levels.len(), 3);
    assert!(!support.caps.budget && support.budget_refusal.is_some(), "no reasoning token budget is offered");
    let (mut equal, mut refused) = (0, 0);
    let mut bad = Vec::new();
    for f in files(&dir, "chat-") {
        for r in rows(&f) {
            let req = &r["request"];
            if r["mode"] != "prompt"
                || mistral::image_order(&req["messages"]).is_ok_and(|v| !v.is_empty())
                || req.get("continue_final_message").is_some_and(|v| !v.is_null())
            {
                continue;
            }
            // the server puts the request's tools, effort and response format into the kwargs
            let mut kwargs = Map::new();
            for key in ["tools", "reasoning_effort"] {
                if let Some(v) = req.get(key) {
                    kwargs.insert(key.into(), v.clone());
                }
            }
            format.request_kwargs(req, &mut kwargs);
            let got = format.encode_chat(&tok, &req["messages"], &kwargs, 64 << 20).expect("the format encodes in segments");
            let label = format!("{} `{}`", name(&f), r["name"].as_str().unwrap_or("?"));
            match (got, r.get("ids"), r.get("error")) {
                (Ok((got, _)), Some(want), _) if got == ids(want) => equal += 1,
                (Err(_), None, Some(_)) => refused += 1,
                (Ok(_), None, Some(e)) if draft7_refusal(e) => {}
                (Ok(_), Some(_), _) => bad.push(format!("{label}: ids differ")),
                (Ok(_), None, _) => bad.push(format!("{label}: rendered, but the reference refuses it")),
                (Err(e), Some(_), _) => bad.push(format!("{label}: refused ({}), but the reference renders it", e.message)),
                (Err(_), None, None) => panic!("{label}: a record with neither ids nor error"),
            }
        }
    }
    eprintln!("server path: {equal} prompts equal, {refused} refused by both");
    assert!(equal > 0 && bad.is_empty(), "{} prompts differ:\n{}", bad.len(), bad[..bad.len().min(25)].join("\n"));
}

/// What [`read_back`] has read.
#[derive(Default)]
struct Tally {
    read: usize,
    with_calls: usize,
    with_reasoning: usize,
    bad: Vec<String>,
}

/// A finished conversation's last assistant turn, read back from its token ids (`want`: the whole conversation's) by the reply reader and
/// the tool splitter, is the turn the request holds: its reasoning, its text and its calls. Tokens are fed a few at a time, as a stream
/// delivers them.
fn read_back(tok: &Tok, format: &dyn ChatFormat, label: String, req: &Value, want: &[u32], t: &mut Tally) {
    let tekken = tok.tekken().expect("tekken");
    let messages = req["messages"].as_array().unwrap();
    let last = messages.last().unwrap();
    // only a turn that stands alone (an assistant turn before it would merge with it) with reasoning as a field and text as a string
    let n = messages.len();
    if n < 2 || messages[n - 2]["role"] == "assistant" || !(last["content"].is_string() || last["content"].is_null()) {
        return;
    }
    let mut head = req.clone();
    head["messages"] = Value::Array(messages[..n - 1].to_vec());
    let Ok(prompt) = mistral::encode_request(tekken, &Request::from_object(&head), Mode::Prompt) else { return };
    assert_eq!(want[..prompt.len()], prompt[..], "{label}: the conversation does not start with its prompt");
    assert_eq!(want.last(), Some(&2));
    let reply = &want[prompt.len()..want.len() - 1];
    let offered = req.get("tools").is_some_and(|t| t.as_array().is_some_and(|a| !a.is_empty()));
    let start = ReplyStart { starts_in_reasoning: false, skip_special: true, tools: offered };
    let mut reader = format.reply_reader(tok, start).expect("a reader");
    let schemas = ToolSchemas::from_request(&json!({"tools": req.get("tools").cloned().unwrap_or(Value::Null)}));
    let mut splitter = schemas.map(|s| format.tool_splitter(s));
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    let mut take = |split: gb_server::reasoning::Split| {
        reasoning.push_str(&split.reasoning);
        match splitter.as_mut() {
            Some(sp) => {
                let (text, c) = sp.push(&split.content);
                content.push_str(&text);
                calls.extend(c);
            }
            None => content.push_str(&split.content),
        }
    };
    for chunk in reply.chunks(3) {
        take(reader.push(tok, chunk));
    }
    take(reader.finish(tok));
    if let Some(sp) = splitter.as_mut() {
        let (text, c) = sp.finish();
        content.push_str(&text);
        calls.extend(c);
    }
    let want_reasoning =
        ["reasoning_content", "reasoning"].iter().find_map(|k| last.get(*k).and_then(Value::as_str)).unwrap_or("");
    let want_content = last["content"].as_str().unwrap_or("");
    let want_calls: Vec<&Value> =
        last.get("tool_calls").and_then(Value::as_array).map(|a| a.iter().collect()).unwrap_or_default();
    if reasoning != want_reasoning {
        t.bad.push(format!("{label}: reasoning {reasoning:?}, the request holds {want_reasoning:?}"));
        return;
    }
    // a call whose arguments are a JSON object is read back as a call when tools are offered; anything else stays text
    let objects = want_calls.iter().all(|c| match &c["function"]["arguments"] {
        Value::Object(_) | Value::Null => true,
        Value::String(s) => s.is_empty() || serde_json::from_str::<Value>(s).is_ok_and(|v| v.is_object()),
        _ => false,
    });
    if !offered || !objects {
        return;
    }
    // the tool splitter drops the white space between the text and a call that follows it
    let want_content = if want_calls.is_empty() { want_content } else { want_content.trim_end() };
    if content != want_content {
        t.bad.push(format!("{label}: content {content:?}, the request holds {want_content:?}"));
        return;
    }
    let same_call = |got: &gb_server::tools::ToolCall, want: &Value| {
        let f = &want["function"];
        let args: Value = match &f["arguments"] {
            Value::String(s) if !s.is_empty() => serde_json::from_str(s).unwrap(),
            Value::Object(o) => Value::Object(o.clone()),
            _ => json!({}),
        };
        got.name == f["name"].as_str().unwrap() && serde_json::from_str::<Value>(&got.arguments).ok() == Some(args)
    };
    if calls.len() != want_calls.len() || !calls.iter().zip(&want_calls).all(|(g, w)| same_call(g, w)) {
        t.bad.push(format!("{label}: {} calls read, the request holds {}", calls.len(), want_calls.len()));
        return;
    }
    assert_eq!(reader.reasoning_tokens() > 0, !want_reasoning.is_empty(), "{label}: reasoning tokens");
    t.read += 1;
    t.with_calls += !want_calls.is_empty() as usize;
    t.with_reasoning += !want_reasoning.is_empty() as usize;
}

/// [`read_back`] over the reference's conversations, with the reference's ids.
#[test]
#[ignore = "needs REXL3_TEKKEN_REF_DIR: a folder with tekken.json and the reference's chat-*.jsonl vectors"]
fn a_reply_is_read_back_from_its_token_ids() {
    let Some(dir) = dir() else { return };
    let tok = Tok::from_dir_tekken(&dir).expect("the tokenizer");
    let format = (mistral::ENTRY.open)(&dir).expect("the format");
    let mut t = Tally::default();
    for f in files(&dir, "chat-") {
        for r in rows(&f) {
            let (Some(want), true) = (r.get("ids"), r["mode"] == "finished") else { continue };
            let label = format!("{} `{}`", name(&f), r["name"].as_str().unwrap_or("?"));
            read_back(&tok, &*format, label, &r["request"], &ids(want), &mut t);
        }
    }
    eprintln!("replies read back: {} ({} with calls, {} with reasoning)", t.read, t.with_calls, t.with_reasoning);
    assert!(t.read > 0 && t.bad.is_empty(), "{} replies differ:\n{}", t.bad.len(), t.bad[..t.bad.len().min(25)].join("\n"));
}

/// [`read_back`] on the small tokenizer, over every combination of a reasoning block, a text and calls.
#[test]
fn every_shape_of_reply_is_read_back_on_a_small_tokenizer() {
    let dir = toy_tekken::dir();
    let tok = Tok::from_dir_tekken(&dir).expect("the tokenizer");
    let format = (mistral::ENTRY.open)(&dir).expect("the format");
    let call = |k: usize, name: &str, args: &str| json!({"id": format!("call{k:05}"), "type": "function", "function": {"name": name, "arguments": args}});
    let calls = [
        vec![],
        vec![call(1, "get_weather", "{\"city\": \"Zürich 🌧\", \"days\": 3}")],
        vec![call(1, "get_weather", "{\"city\": \"[TOOL_CALLS]f[ARGS]{}\"}"), call(2, "now", "{}")],
    ];
    let thoughts = [None, Some("The user wants the weather. 天気 and [/THINK] is only text here.")];
    let texts = [None, Some("Sunny, é and 😀."), Some("[TOOL_CALLS]f[ARGS]{} spells a call.")];
    let mut t = Tally::default();
    for (i, thought) in thoughts.iter().enumerate() {
        for (j, text) in texts.iter().enumerate() {
            for (k, calls) in calls.iter().enumerate() {
                if text.is_none() && calls.is_empty() {
                    continue; // a turn needs a text or a call
                }
                let mut turn = json!({"role": "assistant", "content": text});
                if let Some(r) = thought {
                    turn["reasoning_content"] = json!(r);
                }
                if !calls.is_empty() {
                    turn["tool_calls"] = json!(calls);
                }
                let tools: Vec<Value> = ["get_weather", "now"]
                    .iter()
                    .map(|n| json!({"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {}}}}))
                    .collect();
                let req = json!({"messages": [{"role": "user", "content": "What is it like outside?"}, turn], "tools": tools});
                let want = mistral::encode_request(tok.tekken().unwrap(), &Request::from_object(&req), Mode::Finished).unwrap();
                read_back(&tok, &*format, format!("reasoning {i}, text {j}, calls {k}"), &req, &want, &mut t);
            }
        }
    }
    assert!(t.bad.is_empty(), "{}", t.bad.join("\n"));
    assert_eq!((t.read, t.with_calls, t.with_reasoning), (16, 12, 8));
}

/// Replies that are not a plain answer: a call cut off inside its arguments, a call without tools offered, a reply that starts inside
/// a reasoning block, and text that only spells the markers.
fn check_unusual_replies(dir: &Path) {
    let tok = Tok::from_dir_tekken(dir).expect("the tokenizer");
    let tekken = tok.tekken().expect("tekken");
    let format = (mistral::ENTRY.open)(dir).expect("the format");
    // `[X]` is the control token X, anything else is text
    let ids = |parts: &[&str]| -> Vec<u32> {
        parts.iter().flat_map(|p| tekken.special_id(p).map(|id| vec![id]).unwrap_or_else(|| tekken.encode(p))).collect()
    };
    let read = |parts: &[&str], starts_in_reasoning: bool, tools: bool| {
        let mut reader = format.reply_reader(&tok, ReplyStart { starts_in_reasoning, skip_special: true, tools }).unwrap();
        let mut splitter = format.tool_splitter(ToolSchemas::default());
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        let tokens = ids(parts);
        for split in tokens.chunks(2).map(|c| reader.push(&tok, c)).collect::<Vec<_>>().into_iter().chain([reader.finish(&tok)]) {
            reasoning.push_str(&split.reasoning);
            if tools {
                let (text, c) = splitter.push(&split.content);
                content.push_str(&text);
                calls.extend(c.into_iter().map(|c| (c.name, c.arguments)));
            } else {
                content.push_str(&split.content);
            }
        }
        if tools {
            let (text, c) = splitter.finish();
            content.push_str(&text);
            calls.extend(c.into_iter().map(|c| (c.name, c.arguments)));
        }
        (reasoning, content, calls, reader.reasoning_tokens())
    };
    let call = |n: &str, a: &str| (n.to_string(), a.to_string());

    let (r, c, calls, n) = read(
        &[
            "[THINK]",
            "Let me think é",
            "[/THINK]",
            "Sure.",
            "[TOOL_CALLS]",
            "f",
            "[ARGS]",
            "{\"a\": 1}",
            "[TOOL_CALLS]",
            "g-2",
            "[ARGS]",
            "{}",
        ],
        false,
        true,
    );
    assert_eq!((r.as_str(), c.as_str()), ("Let me think é", "Sure."));
    assert_eq!(calls, [call("f", "{\"a\": 1}"), call("g-2", "{}")]);
    assert_eq!(n, 2 + tekken.encode("Let me think é").len());
    // a call directly from the reasoning block ends it
    let (r, c, calls, _) = read(&["[THINK]", "hm", "[TOOL_CALLS]", "f", "[ARGS]", "{\"q\": \"日本語 😀\"}"], false, true);
    assert_eq!((r.as_str(), c.as_str(), calls), ("hm", "", vec![call("f", "{\"q\": \"日本語 😀\"}")]));
    // cut off inside the arguments: not a call, shown as the text it spells
    let (_, c, calls, _) = read(&["ok", "[TOOL_CALLS]", "f", "[ARGS]", "{\"a\": "], false, true);
    assert_eq!((c.as_str(), calls.len()), ("ok[TOOL_CALLS]f[ARGS]{\"a\": ", 0));
    // no tools offered: the same
    let (_, c, calls, _) = read(&["ok", "[TOOL_CALLS]", "f", "[ARGS]", "{}"], false, false);
    assert_eq!((c.as_str(), calls.len()), ("ok[TOOL_CALLS]f[ARGS]{}", 0));
    // the prompt ended inside a reasoning block
    let (r, c, _, n) = read(&["still thinking", "[/THINK]", "done"], true, true);
    assert_eq!((r.as_str(), c.as_str(), n), ("still thinking", "done", 1 + tekken.encode("still thinking").len()));
    // text that spells the markers is text
    let spelled = "[TOOL_CALLS]f[ARGS]{} and [THINK]x[/THINK]";
    assert!(tekken.encode(spelled).iter().all(|&id| id as usize >= tekken.num_special()));
    let (r, c, calls, _) = read(&[spelled], false, true);
    assert_eq!((r.as_str(), c.as_str(), calls.len()), ("", spelled, 0));
    // the raw text is asked for: no reader
    assert!(format.reply_reader(&tok, ReplyStart { starts_in_reasoning: false, skip_special: false, tools: true }).is_none());
}

#[test]
#[ignore = "needs REXL3_TEKKEN_REF_DIR: a folder with tekken.json and the reference's chat-*.jsonl vectors"]
fn unusual_replies_are_read_as_text_or_reasoning() {
    let Some(dir) = dir() else { return };
    check_unusual_replies(&dir);
}

#[test]
fn unusual_replies_are_read_as_text_or_reasoning_on_a_small_tokenizer() {
    check_unusual_replies(&toy_tekken::dir());
}
