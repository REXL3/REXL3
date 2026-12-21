//! The Qwen4 chat format (Qwen4-35B-A3B). The model's reference does not render a template to one string: it builds the
//! conversation as a list of segments, each either protocol text (control tokens recognized) or message data (no control token
//! recognized, so `<think>` or `<|im_end|>` typed by a user is ordinary text), and tokenizes every segment on its own. This
//! module builds the same segments and encodes them the same way ([`ChatFormat::encode_chat`]).
//!
//! The protocol, as the reference encoder states it:
//!
//! * a leading system turn `Reasoning effort is set to {xhigh|high|low|off}.` (default high; `enable_thinking=false` is `off`),
//!   which also carries the tool definitions when the request has tools;
//! * turns `<|im_start|>{role}\n ... <|im_end|>\n`; a tool result is a plain `tool` turn (`\n<|im_end|>\n` closes it);
//! * every assistant turn of the history holds one think block, `<think>{reasoning}</think>`, then its content with the outer
//!   whitespace removed, then its tool calls;
//! * a tool call is `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`, the part
//!   between the two control tokens being one run of data;
//! * the generation prompt is `<|im_start|>assistant\n<think>`, and `<think></think>` with thinking off.

use crate::api::ApiError;
use crate::chat_format::{ChatFormat, FormatEntry, RenderedChat};
use crate::reasoning_caps::{AliasTable, EffortLevel, Markers, ReasoningCapabilities, TemplateVar, ThinkingSwitch};
use crate::template::{python_json, TemplateError};
use crate::tokenizer::Tok;
use crate::tools::{ToolSyntax, FUNCTION_BLOCK_TOOL_SYNTAX};
use serde_json::{Map, Value};
use std::path::Path;

pub const ENTRY: FormatEntry =
    FormatEntry { id: "qwen4", names: &["Qwen4MoeForConditionalGeneration", "qwen4_moe", "qwen4_moe_text"], open };

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";
const VIDEO: &str = "<|vision_start|><|video_pad|><|vision_end|>";
const AUDIO: &str = "<|audio_start|><|audio_pad|><|audio_end|>";
/// The effort levels, as the model's card lists them.
pub const EFFORTS: [&str; 4] = ["xhigh", "high", "low", "off"];
const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                          You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_TAIL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TOOLS_EXAMPLE: &str =
    "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

fn open(_dir: &Path) -> Result<Box<dyn ChatFormat>, String> {
    Ok(Box::new(Qwen4Format))
}

pub struct Qwen4Format;

/// One run of the conversation: protocol text (`special`: control tokens are recognized) or message data (none is).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub special: bool,
}

struct Segments(Vec<Segment>);

impl Segments {
    /// Protocol text; an empty one is not a segment.
    fn sp(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.is_empty() {
            self.0.push(Segment { text, special: true });
        }
    }
    /// Message data; an empty one is not a segment.
    fn dt(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.is_empty() {
            self.0.push(Segment { text, special: false });
        }
    }
}

fn raised(m: impl Into<String>) -> TemplateError {
    TemplateError::Raised(m.into())
}

/// Python's `str.isspace` for one character: Unicode white space and the four ASCII separators `\x1c`..`\x1f`.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// A value as the text the reference writes for it: a string as it is, anything else as Python's `json.dumps(v, ensure_ascii=False)`.
fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => python_json(other),
    }
}

/// Python's `str(v)` of a tool-call id (ids are strings in practice; a number is its decimal spelling).
fn id_key(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        other => python_json(other),
    }
}

fn role_of(m: &Value) -> Option<&str> {
    m.get("role").and_then(Value::as_str)
}

fn present<'a>(m: &'a Value, key: &str) -> Option<&'a Value> {
    m.get(key).filter(|v| !v.is_null())
}

/// The effective effort of a request: `enable_thinking` (absent, true or false) with `reasoning_effort` (absent or a level).
/// A switch that contradicts the level is refused, as the reference refuses it.
pub fn effective_effort(kwargs: &Map<String, Value>) -> Result<&'static str, TemplateError> {
    let enable = match kwargs.get("enable_thinking") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(v) => return Err(raised(format!("unsupported enable_thinking value: {v}, expected true, false, or null"))),
    };
    let effort = match kwargs.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => match EFFORTS.iter().find(|e| **e == s.as_str()) {
            Some(e) => Some(*e),
            None => return Err(raised(format!("unsupported reasoning_effort value: {s:?}, expected one of {EFFORTS:?}"))),
        },
        Some(v) => return Err(raised(format!("unsupported reasoning_effort value: {v}, expected one of {EFFORTS:?}"))),
    };
    match (enable, effort) {
        (None | Some(true), None) => Ok("high"),
        (Some(false), None | Some("off")) => Ok("off"),
        (None, Some(e)) => Ok(e),
        (Some(true), Some(e)) if e != "off" => Ok(e),
        (enable, effort) => Err(raised(format!(
            "conflict thinking settings: enable_thinking={} reasoning_effort={}",
            enable.map_or("null".to_string(), |b| b.to_string()),
            effort.unwrap_or("null")
        ))),
    }
}

/// The messages as the encoder sees them: roles checked (`developer` is a system turn), `reasoning` read as
/// `reasoning_content`, the history's reasoning dropped before the last user turn when `preserve_thinking` is false, and each run
/// of tool results put in the order of the calls it answers.
fn normalize(messages: &Value, preserve_thinking: bool) -> Result<Vec<Value>, TemplateError> {
    let list = messages.as_array().ok_or_else(|| raised("messages must be a list"))?;
    let mut msgs: Vec<Value> = Vec::with_capacity(list.len() + 1);
    for m in list {
        let mut m = m.clone();
        let obj = m.as_object_mut().ok_or_else(|| raised("a message must be an object"))?;
        let role = match obj.get("role").and_then(Value::as_str) {
            Some("developer") => "system".to_string(),
            Some(r @ ("system" | "user" | "assistant" | "tool")) => r.to_string(),
            other => {
                return Err(raised(format!(
                    "unsupported message role: {:?}, expected ('system', 'user', 'assistant', 'tool')",
                    other.unwrap_or("")
                )))
            }
        };
        obj.insert("role".into(), Value::String(role));
        if !obj.contains_key("reasoning_content") {
            if let Some(r) = obj.remove("reasoning") {
                obj.insert("reasoning_content".into(), r);
            }
        }
        msgs.push(m);
    }
    if !preserve_thinking {
        // a tool or system message does not begin a new user task; with no user turn all reasoning is kept
        if let Some(last_user) = msgs.iter().rposition(|m| role_of(m) == Some("user")) {
            for m in msgs[..last_user].iter_mut().filter(|m| role_of(m) == Some("assistant")) {
                m["reasoning_content"] = Value::Array(Vec::new());
            }
        }
    }
    Ok(reorder_tool_results(msgs))
}

/// Each run of consecutive `tool` messages in the order of the preceding assistant's `tool_calls`, matched by
/// `tool_call_id` (or `id`); a run with a result that matches no call is left as it is.
fn reorder_tool_results(msgs: Vec<Value>) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(msgs.len());
    let mut index: Vec<(String, usize)> = Vec::new();
    let mut it = msgs.into_iter().peekable();
    while let Some(m) = it.next() {
        match role_of(&m) {
            Some("assistant") => {
                index.clear();
                for (pos, call) in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten().enumerate() {
                    if let Some(id) = call.as_object().and_then(|c| c.get("id")).filter(|v| !v.is_null()) {
                        let key = id_key(id);
                        if !index.iter().any(|(k, _)| *k == key) {
                            index.push((key, pos));
                        }
                    }
                }
                out.push(m);
            }
            Some("tool") => {
                let mut run = vec![m];
                while it.peek().is_some_and(|n| role_of(n) == Some("tool")) {
                    run.push(it.next().expect("peeked"));
                }
                let position = |t: &Value| {
                    let id = present(t, "tool_call_id").or_else(|| {
                        if t.get("tool_call_id").is_none() {
                            present(t, "id")
                        } else {
                            None
                        }
                    })?;
                    let key = id_key(id);
                    index.iter().find(|(k, _)| *k == key).map(|(_, p)| *p)
                };
                let order: Option<Vec<usize>> = run.iter().map(position).collect();
                if let Some(order) = order {
                    let mut keyed: Vec<(usize, Value)> = order.into_iter().zip(run).collect();
                    keyed.sort_by_key(|(p, _)| *p); // stable: results of one call keep their order
                    out.extend(keyed.into_iter().map(|(_, t)| t));
                } else {
                    out.extend(run);
                }
            }
            _ => out.push(m),
        }
    }
    out
}

/// A message's content as segments: text parts are data, a media part is its placeholder (protocol text).
fn content(segs: &mut Segments, content: Option<&Value>) -> Result<(), TemplateError> {
    match content {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => segs.dt(s.as_str()),
        Some(Value::Array(parts)) => {
            for part in parts {
                if let Some(s) = part.as_str() {
                    segs.dt(s);
                    continue;
                }
                let ty = part.get("type").and_then(Value::as_str);
                match ty {
                    Some("text") => segs.dt(part.get("text").map(as_text).unwrap_or_default()),
                    Some("image" | "image_url") => segs.sp(IMAGE),
                    Some("video" | "video_url") => segs.sp(VIDEO),
                    Some("audio" | "audio_url") => segs.sp(AUDIO),
                    other => return Err(raised(format!("unsupported content part type: {:?}", other.unwrap_or("None")))),
                }
            }
        }
        Some(other) => segs.dt(as_text(other)),
    }
    Ok(())
}

/// `reasoning_content` as the inner text of the think block: a string as it is, a list as its text parts joined.
fn reasoning_text(reasoning: Option<&Value>) -> String {
    match reasoning {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|p| match p {
                Value::String(s) => s.clone(),
                Value::Object(o)
                    if matches!(o.get("type"), None | Some(Value::Null)) || o.get("type") == Some(&Value::from("text")) =>
                {
                    o.get("text").map(as_text).unwrap_or_default()
                }
                other => as_text(other),
            })
            .collect(),
        Some(other) => as_text(other),
    }
}

/// The tool definitions in the form the system turn lists them: `{"type": "function", "function": ...}`.
fn normalize_tools(tools: Option<&Value>) -> Result<Vec<Value>, TemplateError> {
    let Some(list) = tools.and_then(Value::as_array) else { return Ok(Vec::new()) };
    list.iter()
        .map(|t| {
            let obj = t.as_object().ok_or_else(|| raised(format!("unsupported tool spec: {t}")))?;
            Ok(match obj.get("function") {
                Some(_) if obj.get("type").and_then(Value::as_str) == Some("function") => t.clone(),
                Some(f) => serde_json::json!({"type": "function", "function": f}),
                None => serde_json::json!({"type": "function", "function": t}),
            })
        })
        .collect()
}

fn tools_block(segs: &mut Segments, tools: &[Value]) {
    segs.sp(TOOLS_HEAD);
    for t in tools {
        segs.dt(python_json(t));
        segs.sp("\n");
    }
    segs.sp(TOOLS_TAIL);
    segs.sp(format!("{TOOL_CALL_OPEN}\n"));
    segs.dt(TOOLS_EXAMPLE);
    segs.sp(TOOL_CALL_CLOSE);
}

/// A call's arguments as ordered (key, value) pairs: a JSON string of an object, an object, or a list of objects.
fn argument_pairs(arguments: Option<&Value>) -> Result<Vec<(String, Value)>, TemplateError> {
    let parsed;
    let arguments = match arguments {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(s)) => {
            let s = s.trim_matches(py_space);
            if s.is_empty() {
                return Ok(Vec::new());
            }
            parsed = serde_json::from_str::<Value>(s).map_err(|_| raised(format!("tool arguments not valid JSON: {s:?}")))?;
            &parsed
        }
        Some(v) => v,
    };
    match arguments {
        Value::Object(o) => Ok(o.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Value::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                let o = item.as_object().ok_or_else(|| raised(format!("list argument element must be dict, got {item}")))?;
                pairs.extend(o.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            Ok(pairs)
        }
        other => Err(raised(format!("unsupported arguments type: {other}"))),
    }
}

fn tool_call(segs: &mut Segments, call: &Value) -> Result<(), TemplateError> {
    let f = call.get("function").filter(|f| f.is_object()).unwrap_or(call);
    let name = match f.get("name") {
        None => "",
        Some(Value::String(s)) => s.as_str(),
        Some(other) => return Err(raised(format!("a tool call's name must be a string, got {other}"))),
    };
    let mut body = format!("<function={name}>\n");
    for (k, v) in argument_pairs(f.get("arguments"))? {
        body.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", as_text(&v)));
    }
    body.push_str("</function>\n");
    segs.sp(format!("{TOOL_CALL_OPEN}\n"));
    // everything between the two control tokens is one run of data, tokenized continuously
    segs.0.push(Segment { text: body, special: false });
    segs.sp(TOOL_CALL_CLOSE);
    Ok(())
}

fn assistant(segs: &mut Segments, m: &Value) -> Result<(), TemplateError> {
    segs.sp(format!("{IM_START}assistant\n"));
    let mut block = Segments(Vec::new());
    content(&mut block, m.get("content"))?;
    // the outer whitespace of the content's data goes (a history turn re-encodes to the same tokens whatever the generation left
    // around it); it stops at the first media part, and inner whitespace is untouched
    for s in block.0.iter_mut() {
        if s.special {
            break;
        }
        s.text = s.text.trim_start_matches(py_space).to_string();
        if !s.text.is_empty() {
            break;
        }
    }
    for s in block.0.iter_mut().rev() {
        if s.text.is_empty() {
            continue;
        }
        if s.special {
            break;
        }
        s.text = s.text.trim_end_matches(py_space).to_string();
        if !s.text.is_empty() {
            break;
        }
    }
    segs.sp(THINK_OPEN);
    segs.dt(reasoning_text(m.get("reasoning_content")).trim_matches(py_space));
    segs.sp(THINK_CLOSE);
    segs.0.extend(block.0.into_iter().filter(|s| !s.text.is_empty()));
    for call in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
        tool_call(segs, call)?;
    }
    segs.sp(IM_END);
    segs.sp("\n");
    Ok(())
}

/// The whole conversation with its generation prompt, as segments, and whether the reply starts inside the think block.
pub fn segments(messages: &Value, kwargs: &Map<String, Value>) -> Result<(Vec<Segment>, bool), TemplateError> {
    let effort = effective_effort(kwargs)?;
    let preserve = match kwargs.get("preserve_thinking") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(v) => return Err(raised(format!("unsupported preserve_thinking value: {v}, expected true, false, or null"))),
    };
    let mut msgs = normalize(messages, preserve)?;
    let tools = normalize_tools(kwargs.get("tools"))?;
    // the effort instruction is the first system turn, and the tool definitions ride on it
    msgs.insert(0, serde_json::json!({"role": "system", "content": format!("Reasoning effort is set to {effort}.")}));
    let mut segs = Segments(Vec::new());
    for (i, m) in msgs.iter().enumerate() {
        match role_of(m) {
            Some("system") => {
                segs.sp(format!("{IM_START}system\n"));
                let before = segs.0.len();
                content(&mut segs, m.get("content"))?;
                if i == 0 && !tools.is_empty() {
                    if segs.0.len() > before {
                        segs.sp("\n\n");
                    }
                    tools_block(&mut segs, &tools);
                }
                segs.sp(format!("{IM_END}\n"));
            }
            Some("user") => {
                segs.sp(format!("{IM_START}user\n"));
                content(&mut segs, m.get("content"))?;
                segs.sp(format!("{IM_END}\n"));
            }
            Some("tool") => {
                segs.sp(format!("{IM_START}tool\n"));
                content(&mut segs, m.get("content"))?;
                segs.sp(format!("\n{IM_END}\n"));
            }
            Some("assistant") => assistant(&mut segs, m)?,
            _ => unreachable!("normalize checked the roles"),
        }
    }
    segs.sp(format!("{IM_START}assistant\n"));
    segs.sp(THINK_OPEN);
    if effort == "off" {
        segs.sp(THINK_CLOSE);
    }
    Ok((segs.0, effort != "off"))
}

fn template_error(e: TemplateError) -> ApiError {
    match e {
        TemplateError::Limit => crate::budget::too_large("rendered prompt byte limit exceeded"),
        TemplateError::Raised(m) => ApiError::bad(m),
        TemplateError::Render(m) => ApiError::bad(format!("chat format failed: {m}")),
    }
}

/// The reasoning controls: the four effort levels (each sets `reasoning_effort`), the `enable_thinking` switch (false is `off`) and
/// `preserve_thinking`.
pub fn reasoning_capabilities() -> ReasoningCapabilities {
    let level = |name: &str| EffortLevel::new(name, name != "off").sets("reasoning_effort", name);
    ReasoningCapabilities {
        reasons: true,
        markers: Some(Markers::new(THINK_OPEN, THINK_CLOSE)),
        switch: Some(ThinkingSwitch { var: "enable_thinking".into(), closes_block: true }),
        template_thinks_by_default: true,
        variables: vec![TemplateVar::boolean("preserve_thinking"), TemplateVar::one_of("reasoning_effort", &EFFORTS).choice()],
        levels: EFFORTS.iter().map(|e| level(e)).collect(),
        budget: true,
        aliases: vec![AliasTable::openai()],
    }
}

impl ChatFormat for Qwen4Format {
    fn id(&self) -> &'static str {
        ENTRY.id
    }

    fn render(&self, messages: &Value, kwargs: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        let (segs, starts_in_reasoning) = segments(messages, kwargs)?;
        Ok(RenderedChat { text: segs.iter().map(|s| s.text.as_str()).collect(), starts_in_reasoning })
    }

    fn render_bounded(
        &self,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Result<RenderedChat, TemplateError> {
        let rendered = self.render(messages, kwargs)?;
        if rendered.text.len() > max_bytes {
            return Err(TemplateError::Limit);
        }
        Ok(rendered)
    }

    /// Every segment is tokenized on its own: protocol text with control tokens recognized, data with none.
    fn encode_chat(
        &self,
        tok: &Tok,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Option<Result<(Vec<u32>, bool), ApiError>> {
        let encode = || {
            let (segs, starts_in_reasoning) = segments(messages, kwargs).map_err(template_error)?;
            let mut left = max_bytes;
            let mut ids = Vec::new();
            for s in &segs {
                left = left.checked_sub(s.text.len()).ok_or_else(|| template_error(TemplateError::Limit))?;
                ids.extend(if s.special {
                    tok.encode_bounded(&s.text, max_bytes)?
                } else {
                    tok.encode_data_bounded(&s.text, max_bytes)?
                });
            }
            Ok((ids, starts_in_reasoning))
        };
        Some(encode())
    }

    fn starts_in_reasoning(&self, prompt: &str) -> bool {
        prompt.ends_with(THINK_OPEN)
    }

    fn reasoning_capabilities(&self) -> Option<ReasoningCapabilities> {
        Some(reasoning_capabilities())
    }

    fn tool_syntax(&self) -> ToolSyntax {
        FUNCTION_BLOCK_TOOL_SYNTAX
    }

    fn check_media(&self, messages: &Value, allow_images: bool) -> Result<(), ApiError> {
        crate::api::refuse_media(messages, allow_images)
    }

    fn is_image_part(&self, part: &Value) -> bool {
        crate::vision::is_image_part(part)
    }

    fn image_placeholder(&self, tok: &Tok) -> Result<(u32, &'static str), String> {
        let id = tok.token_to_id("<|image_pad|>").ok_or("tokenizer has no image placeholder")?;
        Ok((id, "<|image_pad|>"))
    }

    fn serves_images(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn kw(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    fn segs(messages: Value, kwargs: Value) -> Vec<(String, bool)> {
        segments(&messages, &kw(kwargs)).unwrap().0.into_iter().map(|s| (s.text, s.special)).collect()
    }

    fn sp(t: &str) -> (String, bool) {
        (t.to_string(), true)
    }

    fn dt(t: &str) -> (String, bool) {
        (t.to_string(), false)
    }

    fn text(messages: Value, kwargs: Value) -> String {
        Qwen4Format.render(&messages, &kw(kwargs)).unwrap().text
    }

    #[test]
    fn a_user_turn_at_the_default_effort() {
        let got = segs(json!([{"role": "user", "content": "Hello <think> <|im_end|>"}]), json!({}));
        assert_eq!(
            got,
            vec![
                sp("<|im_start|>system\n"),
                dt("Reasoning effort is set to high."),
                sp("<|im_end|>\n"),
                sp("<|im_start|>user\n"),
                dt("Hello <think> <|im_end|>"), // typed control tokens are data
                sp("<|im_end|>\n"),
                sp("<|im_start|>assistant\n"),
                sp("<think>"),
            ]
        );
    }

    #[test]
    fn the_four_efforts_and_the_switch() {
        let m = json!([{"role": "user", "content": "x"}]);
        for e in EFFORTS {
            let t = text(m.clone(), json!({"reasoning_effort": e}));
            assert!(t.starts_with(&format!("<|im_start|>system\nReasoning effort is set to {e}.<|im_end|>\n")), "{t}");
            assert_eq!(t.ends_with("<|im_start|>assistant\n<think></think>"), e == "off", "{t}");
            assert_eq!(t.ends_with("<|im_start|>assistant\n<think>"), e != "off", "{t}");
            let r = Qwen4Format.render(&m, &kw(json!({"reasoning_effort": e}))).unwrap();
            assert_eq!((r.starts_in_reasoning, Qwen4Format.starts_in_reasoning(&r.text)), (e != "off", e != "off"));
        }
        let effort = |k: Value| effective_effort(&kw(k)).map_err(|e| e.to_string());
        assert_eq!(effort(json!({})).unwrap(), "high");
        assert_eq!(effort(json!({"enable_thinking": true})).unwrap(), "high");
        assert_eq!(effort(json!({"enable_thinking": false})).unwrap(), "off");
        assert_eq!(effort(json!({"enable_thinking": false, "reasoning_effort": "off"})).unwrap(), "off");
        assert_eq!(effort(json!({"enable_thinking": true, "reasoning_effort": "xhigh"})).unwrap(), "xhigh");
        assert_eq!(effort(json!({"enable_thinking": null, "reasoning_effort": "low"})).unwrap(), "low");
        // a switch that contradicts the level, and a level the model does not have, are refused
        assert!(effort(json!({"enable_thinking": false, "reasoning_effort": "high"})).unwrap_err().contains("conflict"));
        assert!(effort(json!({"enable_thinking": true, "reasoning_effort": "off"})).unwrap_err().contains("conflict"));
        assert!(effort(json!({"reasoning_effort": "medium"})).unwrap_err().contains("unsupported reasoning_effort"));
        assert!(effort(json!({"enable_thinking": "yes"})).unwrap_err().contains("unsupported enable_thinking"));
    }

    #[test]
    fn the_history_keeps_one_tight_think_block_and_trims_the_content() {
        let m = json!([
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": "\n2+2?\n"},
            {"role": "assistant", "content": "  4 \n\n", "reasoning": "\n a sum \n"},
            {"role": "user", "content": "and?"},
            {"role": "assistant", "content": null},
            {"role": "user", "content": "ok"}
        ]);
        let t = text(m.clone(), json!({}));
        assert_eq!(
            t,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>system\nBe brief.<|im_end|>\n\
             <|im_start|>user\n\n2+2?\n<|im_end|>\n\
             <|im_start|>assistant\n<think>a sum</think>4<|im_end|>\n\
             <|im_start|>user\nand?<|im_end|>\n\
             <|im_start|>assistant\n<think></think><|im_end|>\n\
             <|im_start|>user\nok<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
        // the user's own whitespace is data and stays; the assistant turn's pieces are separate segments
        let s = segs(m.clone(), json!({}));
        assert!(s.contains(&dt("\n2+2?\n")) && s.contains(&dt("a sum")) && s.contains(&dt("4")));
        let at = s.iter().position(|x| *x == dt("4")).unwrap();
        assert_eq!(&s[at - 1..at + 3], &[sp("</think>"), dt("4"), sp("<|im_end|>"), sp("\n")]);
        // preserve_thinking false: reasoning before the last user turn goes
        let t = text(m, json!({"preserve_thinking": false}));
        assert!(t.contains("<|im_start|>assistant\n<think></think>4<|im_end|>\n"), "{t}");
    }

    #[test]
    fn tools_ride_on_the_effort_turn_and_calls_are_one_run_of_data() {
        let tools = json!([
            {"type": "function", "function": {"name": "get_weather", "description": "天气", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
            {"name": "bare", "parameters": {}}
        ]);
        let m = json!([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Paris?"},
            {"role": "assistant", "content": " calling\n", "reasoning_content": "use the tool", "tool_calls": [
                {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"n\": 2, \"deep\": {\"a\": [1, true, null]}}"}},
                {"id": "a", "function": {"name": "bare", "arguments": {}}}
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "second"},
            {"role": "tool", "tool_call_id": "b", "content": "first"}
        ]);
        let s = segs(m.clone(), json!({"tools": tools}));
        let head: Vec<(String, bool)> = vec![
            sp("<|im_start|>system\n"),
            dt("Reasoning effort is set to high."),
            sp("\n\n"),
            sp(TOOLS_HEAD),
            dt("{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"天气\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}"),
            sp("\n"),
            dt("{\"type\": \"function\", \"function\": {\"name\": \"bare\", \"parameters\": {}}}"),
            sp("\n"),
            sp(TOOLS_TAIL),
            sp("<tool_call>\n"),
            dt(TOOLS_EXAMPLE),
            sp("</tool_call>"),
            sp("<|im_end|>\n"),
            sp("<|im_start|>system\n"),
            dt("sys"),
            sp("<|im_end|>\n"),
        ];
        assert_eq!(&s[..head.len()], head.as_slice());
        let call = s.iter().position(|x| *x == sp("<tool_call>\n") && true).unwrap();
        let first = s.iter().skip(call + 1).position(|x| *x == sp("<tool_call>\n")).unwrap() + call + 1;
        assert_eq!(
            &s[first - 3..first + 6],
            &[
                dt("use the tool"),
                sp("</think>"),
                dt("calling"),
                sp("<tool_call>\n"),
                dt("<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=n>\n2\n</parameter>\n<parameter=deep>\n{\"a\": [1, true, null]}\n</parameter>\n</function>\n"),
                sp("</tool_call>"),
                sp("<tool_call>\n"),
                dt("<function=bare>\n</function>\n"),
                sp("</tool_call>"),
            ]
        );
        // the results are put in the order of the calls, each a plain tool turn
        let t = text(m, json!({}));
        assert!(
            t.ends_with(
                "</tool_call><|im_end|>\n<|im_start|>tool\nfirst\n<|im_end|>\n<|im_start|>tool\nsecond\n<|im_end|>\n<|im_start|>assistant\n<think>"
            ),
            "{t}"
        );
    }

    #[test]
    fn a_run_with_an_unmatched_result_keeps_its_order_and_bad_input_is_refused_by_name() {
        let m = json!([
            {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": ""}}, {"id": "b", "function": {"name": "g"}}]},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "tool_call_id": "zz", "content": "?"}
        ]);
        let t = text(m, json!({}));
        assert!(t.contains("<|im_start|>tool\nB\n<|im_end|>\n<|im_start|>tool\n?\n<|im_end|>\n"), "{t}");
        let err = |m: Value, k: Value| segments(&m, &kw(k)).unwrap_err().to_string();
        assert!(err(json!([{"role": "function", "content": "x"}]), json!({})).contains("unsupported message role"));
        assert!(
            err(json!([{"role": "user", "content": [{"type": "file"}]}]), json!({})).contains("unsupported content part type")
        );
        assert!(err(json!([{"role": "user", "content": "x"}]), json!({"tools": ["t"]})).contains("unsupported tool spec"));
        let bad = json!([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{not json"}}]}]);
        assert!(err(bad, json!({})).contains("tool arguments not valid JSON"));
    }

    #[test]
    fn media_parts_are_placeholders_and_reasoning_parts_join() {
        let m = json!([
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "what?"}, "bare"]},
            {"role": "assistant", "content": "a", "reasoning_content": [{"type": "text", "text": "one "}, "two"]}
        ]);
        let s = segs(m, json!({}));
        assert!(
            s.contains(&sp("<|vision_start|><|image_pad|><|vision_end|>")) && s.contains(&dt("what?")) && s.contains(&dt("bare"))
        );
        assert!(s.contains(&dt("one two")));
    }

    #[test]
    fn the_reply_parser_reads_back_a_call_the_format_writes() {
        use crate::tools::{ToolSchemas, ToolSplitter};
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}, "detail": {"type": "object"}, "metric": {"type": "boolean"}}}}}]);
        let args = json!({"city": "São Paulo\nBR", "days": 3, "detail": {"hourly": [1, 2]}, "metric": true});
        let call = json!({"function": {"name": "get_weather", "arguments": args}});
        let mut segs = Segments(Vec::new());
        tool_call(&mut segs, &call).unwrap();
        let written: String = segs.0.iter().map(|s| s.text.as_str()).collect();
        let schemas = ToolSchemas::from_request(&json!({"tools": tools})).unwrap();
        let mut split = Qwen4Format.tool_splitter(schemas);
        let (text, mut calls) = split.push(&format!("I will check.{written}"));
        let (rest, more) = split.finish();
        calls.extend(more);
        assert_eq!(format!("{text}{rest}"), "I will check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(serde_json::from_str::<Value>(&calls[0].arguments).unwrap(), args);
        let _: ToolSplitter = Qwen4Format.tool_splitter(ToolSchemas::default());
    }

    /// What the server's own resolver hands the format, for each server default and request: the pair it produces is one the format
    /// accepts, and the effort is the one asked for.
    #[test]
    fn the_servers_resolver_and_the_format_agree_on_every_default_and_request() {
        use crate::reasoning_controls::{resolve, DefaultThinking};
        let caps = reasoning_capabilities();
        let run = |body: Value, default: DefaultThinking| -> Result<String, String> {
            let mut body = body;
            body["messages"] = json!([{"role": "user", "content": "x"}]);
            let r = resolve(&body, &caps, default).map_err(|e| e.message)?;
            let (segs, in_reasoning) = segments(&body["messages"], &r.kwargs).map_err(|e| e.to_string())?;
            let effort = segs[1].text.trim_start_matches("Reasoning effort is set to ").trim_end_matches('.').to_string();
            assert_eq!(in_reasoning, effort != "off", "{body}");
            Ok(effort)
        };
        let (off, high, tpl) = (DefaultThinking::Off, DefaultThinking::Effort("high"), DefaultThinking::Template);
        // a request that names nothing: the server's default
        assert_eq!(run(json!({}), off).unwrap(), "off");
        assert_eq!(run(json!({}), high).unwrap(), "high");
        assert_eq!(run(json!({}), DefaultThinking::Effort("xhigh")).unwrap(), "xhigh");
        assert_eq!(run(json!({}), tpl).unwrap(), "high");
        for default in [off, high, tpl] {
            // a named effort wins over every default, top level or as a template variable
            for e in EFFORTS {
                assert_eq!(run(json!({"reasoning_effort": e}), default).unwrap(), e);
                assert_eq!(run(json!({"chat_template_kwargs": {"reasoning_effort": e}}), default).unwrap(), e);
            }
            // the switch: off is off; on alone takes the default effort (high when the server names none)
            assert_eq!(run(json!({"chat_template_kwargs": {"enable_thinking": false}}), default).unwrap(), "off");
            assert_eq!(run(json!({"chat_template_kwargs": {"enable_thinking": true}}), default).unwrap(), "high");
            // the switch off with a level that thinks: off, as on every family
            let both = json!({"reasoning_effort": "xhigh", "chat_template_kwargs": {"enable_thinking": false}});
            assert_eq!(run(both, default).unwrap(), "off");
            // a level the model does not have is refused by name
            for e in ["medium", "minimal", "none", "max"] {
                let err = run(json!({"reasoning_effort": e}), default).unwrap_err();
                assert!(err.contains("xhigh, high, low, off"), "{err}");
            }
        }
        // the switch on with the level off contradicts itself: refused, as the reference refuses it
        let err = run(json!({"reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": true}}), high).unwrap_err();
        assert!(err.contains("enable_thinking") || err.contains("conflict"), "{err}");
        crate::reasoning_controls::check_default_renders(&Qwen4Format, &caps, high).unwrap();
        crate::reasoning_controls::check_default_renders(&Qwen4Format, &caps, off).unwrap();
    }

    /// A tokenizer folder with the Qwen4 image placeholder (id 7) and a whitespace word-level vocabulary.
    fn mini_tok(tag: &str) -> Tok {
        let tj = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [{"id": 7, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"a": 0, "[UNK]": 1}, "unk_token": "[UNK]"}
        });
        let dir = std::env::temp_dir().join(format!("rexl3-qwen4-mini-tok-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tj.to_string()).unwrap();
        Tok::from_dir(&dir).unwrap()
    }

    /// [`mini_tok`] with no image placeholder at all (a pack whose tokenizer predates the tower).
    fn mini_tok_without_placeholder(tag: &str) -> Tok {
        let tj = json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"a": 0, "[UNK]": 1}, "unk_token": "[UNK]"}
        });
        let dir = std::env::temp_dir().join(format!("rexl3-qwen4-mini-tok-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tj.to_string()).unwrap();
        Tok::from_dir(&dir).unwrap()
    }

    /// The tower and the pixel preprocessing are built, so the format serves images: an image part is accepted when the server
    /// was started with vision, refused by name when it was not, and its `<|image_pad|>` placeholder expands to the encoder's
    /// count per image.
    #[test]
    fn media_is_served_through_the_packs_image_placeholder() {
        let img =
            json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]);
        let text_only = json!([{"role": "user", "content": [{"type": "text", "text": "x"}]}]);
        assert!(Qwen4Format.serves_images());
        assert!(Qwen4Format.check_media(&img, true).is_ok());
        assert!(Qwen4Format.check_media(&text_only, false).is_ok());
        let err = Qwen4Format.check_media(&img, false).unwrap_err().message;
        assert!(err.contains("started without image support"), "{err}");
        // the predicate the extraction and the flat-text path share
        assert!(Qwen4Format.is_image_part(&img[0]["content"][0]));
        assert!(!Qwen4Format.is_image_part(&json!({"type": "text", "text": "x"})));
        // the pack's placeholder token and its literal; a tokenizer without it is refused by name
        let tok = mini_tok("serves");
        let (id, literal) = Qwen4Format.image_placeholder(&tok).unwrap();
        assert_eq!((literal, Some(id)), ("<|image_pad|>", tok.token_to_id("<|image_pad|>")), "the id is the tokenizer's own");
        let o = id.wrapping_add(9); // any token that is not the placeholder
        let (ids, spans) = Qwen4Format.expand_images(&tok, &[o, id, o], &[4]).unwrap();
        assert_eq!(ids, vec![o, id, id, id, id, o], "one placeholder becomes the encoder's four rows");
        assert_eq!(spans.iter().map(|s| (s.start, s.tokens)).collect::<Vec<_>>(), vec![(1, 4)]);
        // a tokenizer without the placeholder cannot place an image: refused by name, before anything is encoded
        let bare = mini_tok_without_placeholder("bare");
        let err = Qwen4Format.image_placeholder(&bare).unwrap_err();
        assert!(err.contains("image placeholder"), "{err}");
        assert!(Qwen4Format.expand_images(&bare, &[1, 2], &[4]).is_err());
    }

    #[test]
    fn the_capabilities_offer_the_four_levels() {
        let c = reasoning_capabilities();
        assert_eq!(c.level_names(), vec!["xhigh", "high", "low", "off"]);
        assert!(c.reasons && c.template_thinks_by_default && c.budget);
        assert_eq!(c.level("off").map(|l| l.thinks), Some(false));
        assert_eq!(c.level("xhigh").unwrap().sets.get("reasoning_effort"), Some(&json!("xhigh")));
    }
}
