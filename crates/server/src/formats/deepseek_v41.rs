//! DeepSeek-V4.1-Flash chat format: `<｜begin▁of▁sentence｜>`, `<｜System｜>`, `<｜User｜>`, `<｜Assistant｜>`,
//! `<think>` / `</think>`, `Reasoning Effort: N`, and `<｜DSML｜ calls>` tool calling.

use crate::api::{self, ApiError};
use crate::chat_data::ControlText;
use crate::chat_format::{ChatFormat, EncodedRef, FormatEntry, Placed, RenderedChat};
use crate::reasoning_caps::{AliasTable, EffortLevel, Markers, ReasoningCapabilities, TemplateVar, ThinkingSwitch};
use crate::template::{python_json, TemplateError};
use crate::tokenizer::Tok;
use crate::tools::{ToolSyntax, DSML_TOOL_SYNTAX};
use gb_model::families::deepseek_v41::vision::num_image_tokens;
use serde_json::{Map, Value};
use std::path::Path;

pub const ENTRY: FormatEntry = FormatEntry {
    id: "deepseek_v41",
    names: &[
        "DeepseekV4ForCausalLM",
        "DeepseekV41ForCausalLM",
        "DeepseekV41ForConditionalGeneration",
        "deepseek_v4",
        "deepseek_v41",
        "deepseek_v41_text",
    ],
    open,
};

pub const BUNDLED_CHAT_TEMPLATE: &str = include_str!("../../../../testdata/deepseek_v41/chat_template.jinja");

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const THINK_OPEN: &str = "<think>";
const THINK_END: &str = "</think>";
const DSML: &str = "｜DSML｜";
const SYSTEM: &str = "<｜System｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const REMINDER: &str = "<｜latest_reminder｜>";
/// The grounding markers: control tokens in assistant content, reasoning and tool-call arguments (the model writes them and a client
/// sends them back), data everywhere else (the 1214 reference's `_assistant_content`).
const GROUNDING: [&str; 8] =
    ["<｜ref｜>", "<｜/ref｜>", "<｜box｜>", "<｜/box｜>", "<｜point｜>", "<｜/point｜>", "<｜polygon｜>", "<｜/polygon｜>"];

fn open(_dir: &Path) -> Result<Box<dyn ChatFormat>, String> {
    Ok(Box::new(DeepseekV41Format))
}

pub struct DeepseekV41Format;

pub fn reasoning_capabilities() -> ReasoningCapabilities {
    let think = |name: &str| EffortLevel::new(name, true).sets("enable_thinking", true).sets("reasoning_effort", name);
    ReasoningCapabilities {
        reasons: true,
        markers: Some(Markers::new(THINK_OPEN, THINK_END)),
        switch: Some(ThinkingSwitch { var: "enable_thinking".into(), closes_block: true }),
        template_thinks_by_default: false,
        variables: vec![
            TemplateVar::boolean("preserve_thinking").inert(),
            TemplateVar::one_of("reasoning_effort", &["none", "off", "minimal", "low", "medium", "high", "max", "xhigh"])
                .choice(),
        ],
        levels: vec![
            EffortLevel::new("none", false).sets("enable_thinking", false),
            EffortLevel::new("off", false).sets("enable_thinking", false),
            think("minimal"),
            think("low"),
            think("medium"),
            think("high"),
            think("max"),
            think("xhigh"),
        ],
        budget: true,
        aliases: vec![AliasTable::openai()],
    }
}

fn effort_value(kwargs: &Map<String, Value>) -> i64 {
    match kwargs.get("reasoning_effort") {
        Some(Value::Number(n)) => n.as_i64().unwrap_or(75).clamp(1, 100),
        Some(Value::String(s)) => match s.as_str() {
            "minimal" | "low" => 50,
            "medium" => 65,
            "high" => 75,
            "max" | "xhigh" => 100,
            _ => 75,
        },
        _ => 75,
    }
}

/// The one token an image part renders as (`encoding.py`'s `IMAGE_PLACEHOLDER`; the pack's tokenizer carries it at 129264).
const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";

/// `encoding.py`'s `_is_image_block`: a part that renders as one image placeholder.
fn part_is_image(obj: &Map<String, Value>) -> bool {
    let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
    matches!(ty, "image_url" | "image" | "input_image") || obj.get("image_url").is_some() || obj.get("image").is_some()
}

/// Message text as data: grounding markers are control tokens when `assistant` (content and reasoning of an assistant message).
fn message_text(text: &str, assistant: bool) -> ControlText {
    let mut out = ControlText::new();
    if assistant {
        out.data_with_controls(text, &GROUNDING);
    } else {
        out.data(text);
    }
    out
}

/// The text of a message's content: its text parts as data (see [`message_text`]), an image part as the image placeholder (a
/// control token), parts joined by a blank line.
fn extract_text(content: Option<&Value>, assistant: bool) -> Result<ControlText, TemplateError> {
    match content {
        None | Some(Value::Null) => Ok(ControlText::new()),
        Some(Value::String(s)) => Ok(message_text(s, assistant)),
        Some(Value::Array(parts)) => {
            let mut out = Vec::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push(message_text(s, assistant));
                } else if let Some(obj) = p.as_object() {
                    let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
                    if matches!(ty, "text" | "input_text" | "output_text") {
                        let text = obj.get("text").and_then(Value::as_str).unwrap_or("");
                        if text.contains(IMAGE_PLACEHOLDER) {
                            // the reference raises: images are separate blocks, never typed into text
                            return Err(TemplateError::Raised(format!(
                                "text part contains the image placeholder '{IMAGE_PLACEHOLDER}': images are separate content parts"
                            )));
                        }
                        out.push(message_text(text, assistant));
                    } else if part_is_image(obj) {
                        let mut image = ControlText::new();
                        image.control(IMAGE_PLACEHOLDER);
                        out.push(image);
                    } else {
                        return Err(TemplateError::Raised(format!("unsupported content part type: {ty}")));
                    }
                }
            }
            let mut joined = ControlText::new();
            joined.join(&out, "\n\n");
            Ok(joined)
        }
        Some(other) => Ok(message_text(&other.to_string(), assistant)),
    }
}

fn tool_name(tool: &Map<String, Value>) -> String {
    let mut ns = tool
        .get("namespace")
        .and_then(|v| v.as_str().map(String::from).or_else(|| v.get("name").and_then(Value::as_str).map(String::from)));
    let raw_name = tool.get("name").and_then(Value::as_str).unwrap_or("");
    let name = if let Some((pre, bare)) = raw_name.split_once("::") {
        ns = Some(pre.to_string());
        bare
    } else {
        raw_name
    };
    match ns {
        Some(n) if !n.is_empty() => format!("{n}::{name}"),
        _ => name.to_string(),
    }
}

/// The tool block of the system prompt: the instructions (their DSML and reasoning markers are control tokens) and the tool schemas
/// (data, in Python's JSON spelling: the reference writes them, and the argument values below, with `json.dumps`).
fn render_tools(tools: &[Value]) -> ControlText {
    let mut schemas = Vec::with_capacity(tools.len());
    for t in tools {
        let mut fn_obj =
            t.get("function").and_then(Value::as_object).cloned().or_else(|| t.as_object().cloned()).unwrap_or_default();
        if let Some(ns) = t.get("namespace") {
            fn_obj.insert("namespace".into(), ns.clone());
        }
        let name = tool_name(&fn_obj);
        if let Some(ns_desc) =
            fn_obj.get("namespace").and_then(Value::as_object).and_then(|o| o.get("description")).and_then(Value::as_str)
        {
            let cur = fn_obj.get("description").and_then(Value::as_str).unwrap_or("");
            fn_obj.insert("description".into(), Value::String(format!("{ns_desc}\n{cur}")));
        }
        fn_obj.remove("namespace");
        fn_obj.insert("name".into(), Value::String(name));
        schemas.push(python_json(&Value::Object(fn_obj)));
    }
    let schemas_str = schemas.join("\n");
    let mut out = ControlText::new();
    out.data_with_controls(&format!(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{DSML} calls>\" block like the following:\n\n<{DSML} calls>\n<{DSML} invoke name=\"$TOOL_NAME\">\n<{DSML} parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML} parameter>\n...\n</{DSML} invoke>\n<{DSML} invoke name=\"$TOOL_NAME2\">\n...\n</{DSML} invoke>\n</{DSML} calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by {THINK_OPEN}), you MUST output your complete reasoning inside {THINK_OPEN}...{THINK_END} BEFORE any tool calls or final response.\n\nOtherwise, output directly after {THINK_END} with tool calls or final response.\n\n### Available Tool Schemas\n\n"
    ), &[DSML, THINK_OPEN, THINK_END]);
    out.data(&schemas_str);
    out.data("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
    out
}

fn parse_args_map(args: Option<&Value>) -> Map<String, Value> {
    let Some(mut cur) = args.cloned() else { return Map::new() };
    for _ in 0..2 {
        if let Value::String(s) = &cur {
            if s.trim().is_empty() {
                return Map::new();
            }
            if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                cur = parsed;
            } else {
                break;
            }
        }
    }
    match cur {
        Value::Object(m) => m,
        other => {
            let mut m = Map::new();
            m.insert("arguments".into(), other);
            m
        }
    }
}

/// An assistant turn's tool calls: the DSML markup is control tokens, the tool name data, argument keys and values data with the
/// grounding markers as control tokens.
fn render_calls(calls: &[Value]) -> ControlText {
    let mut invokes = Vec::with_capacity(calls.len());
    for c in calls {
        let f = c.get("function").and_then(Value::as_object).or_else(|| c.as_object());
        let Some(f) = f else { continue };
        let name = tool_name(f);
        let args = parse_args_map(f.get("arguments"));
        let mut params = Vec::with_capacity(args.len());
        for (k, v) in &args {
            let (is_str, val_str) = match v {
                Value::String(s) => ("true", s.clone()),
                other => ("false", python_json(other)),
            };
            let mut p = ControlText::new();
            p.data("<");
            p.control(DSML);
            p.data(" parameter name=\"");
            p.data_with_controls(k, &GROUNDING);
            p.data(&format!("\" string=\"{is_str}\">"));
            p.data_with_controls(&val_str, &GROUNDING);
            p.data("</");
            p.control(DSML);
            p.data(" parameter>");
            params.push(p);
        }
        let mut invoke = ControlText::new();
        invoke.data("<");
        invoke.control(DSML);
        invoke.data(&format!(" invoke name=\"{name}\">\n"));
        invoke.join(&params, "\n");
        invoke.data("\n</");
        invoke.control(DSML);
        invoke.data(" invoke>");
        invokes.push(invoke);
    }
    let mut out = ControlText::new();
    out.data("\n\n<");
    out.control(DSML);
    out.data(" calls>\n");
    out.join(&invokes, "\n");
    out.data("\n</");
    out.control(DSML);
    out.data(" calls>");
    out
}

#[derive(Clone)]
struct UserBlock {
    is_tool: bool,
    text: ControlText,
    rank: usize,
}

#[derive(Clone)]
struct NormMsg {
    role: String,
    content: ControlText,
    reasoning_content: Option<ControlText>,
    tool_call_id: String,
    tool_calls: Vec<Value>,
    tools: Vec<Value>,
    blocks: Vec<UserBlock>,
    has_order: bool,
}

fn render_deepseek_v41(messages: &Value, kwargs: &Map<String, Value>) -> Result<(ControlText, bool), TemplateError> {
    let raw_msgs = messages.as_array().ok_or_else(|| TemplateError::Raised("messages must be an array".into()))?;
    let thinking = kwargs
        .get("enable_thinking")
        .and_then(Value::as_bool)
        .unwrap_or_else(|| kwargs.get("reasoning_effort").and_then(Value::as_str).is_some_and(|s| !matches!(s, "none" | "off")));
    let effort = effort_value(kwargs);
    let req_tools = kwargs.get("tools").and_then(Value::as_array).cloned().unwrap_or_default();

    let mut norm: Vec<NormMsg> = Vec::with_capacity(raw_msgs.len() + 1);
    for m in raw_msgs {
        let obj = m.as_object().ok_or_else(|| TemplateError::Raised("message must be an object".into()))?;
        let mut role = obj.get("role").and_then(Value::as_str).unwrap_or("user").to_string();
        if role == "developer" {
            role = "system".into();
        }
        let assistant = role == "assistant";
        let content = extract_text(obj.get("content"), assistant)?;
        let rc = obj
            .get("reasoning_content")
            .or_else(|| obj.get("reasoning"))
            .and_then(|v| if v.is_null() { None } else { Some(extract_text(Some(v), assistant)) })
            .transpose()?;
        let tcs = obj.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
        let tc_id = obj.get("tool_call_id").and_then(Value::as_str).unwrap_or("").to_string();
        norm.push(NormMsg {
            role,
            content,
            reasoning_content: rc,
            tool_calls: tcs,
            tool_call_id: tc_id,
            tools: Vec::new(),
            blocks: Vec::new(),
            has_order: false,
        });
    }

    if !req_tools.is_empty() {
        if norm.is_empty() || norm[0].role != "system" {
            norm.insert(
                0,
                NormMsg {
                    role: "system".into(),
                    content: ControlText::new(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: String::new(),
                    tools: req_tools.clone(),
                    blocks: Vec::new(),
                    has_order: false,
                },
            );
        } else {
            norm[0].tools = req_tools.clone();
        }
    }

    // Merge consecutive user and tool messages into user turns with ordered <tool_result> blocks
    let mut merged: Vec<NormMsg> = Vec::with_capacity(norm.len());
    let mut order: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for m in norm {
        if m.role == "assistant" && !m.tool_calls.is_empty() {
            order.clear();
            for (k, tc) in m.tool_calls.iter().enumerate() {
                let id =
                    tc.get("id").or_else(|| tc.get("function").and_then(|f| f.get("id"))).and_then(Value::as_str).unwrap_or("");
                if !id.is_empty() {
                    order.insert(id.to_string(), k);
                }
            }
        }
        if m.role == "tool" || m.role == "user" {
            let is_tool = m.role == "tool";
            let rank = if is_tool { order.get(m.tool_call_id.as_str()).copied().unwrap_or(0) } else { 0 };
            let blk = UserBlock { is_tool, text: m.content.clone(), rank };
            if let Some(last) = merged.last_mut().filter(|l| l.role == "user") {
                last.blocks.push(blk);
            } else {
                merged.push(NormMsg {
                    role: "user".into(),
                    content: ControlText::new(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: String::new(),
                    tools: Vec::new(),
                    blocks: vec![blk],
                    has_order: !order.is_empty(),
                });
            }
        } else {
            merged.push(m);
        }
    }

    for m in &mut merged {
        if m.role == "user" && m.has_order {
            let mut tool_blks: Vec<UserBlock> = m.blocks.iter().filter(|b| b.is_tool).cloned().collect();
            if tool_blks.len() > 1 {
                tool_blks.sort_by_key(|b| b.rank);
                let mut it = tool_blks.into_iter();
                for b in &mut m.blocks {
                    if b.is_tool {
                        if let Some(next_t) = it.next() {
                            *b = next_t;
                        }
                    }
                }
            }
        }
    }

    let has_tools = merged.iter().any(|m| !m.tools.is_empty());
    let drop_thinking = !has_tools;
    let last_user: isize = merged
        .iter()
        .enumerate()
        .rev()
        .find(|&(idx, m)| m.role == "user" || (m.role == "system" && idx > 0))
        .map(|(idx, _)| idx as isize)
        .unwrap_or(-1);

    let mut out = ControlText::new();
    out.control(BOS);
    for (idx, m) in merged.iter().enumerate() {
        let idx_isize = idx as isize;
        let effort_text = if idx == 0 && thinking {
            format!("Reasoning Effort: {effort} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
        } else {
            String::new()
        };
        if idx == 0 && (!effort_text.is_empty() || m.role == "system") {
            out.control(SYSTEM);
        }
        out.data(&effort_text);
        match m.role.as_str() {
            "system" => {
                if idx > 0 {
                    out.control(SYSTEM);
                }
                out.append(&m.content);
                if !m.tools.is_empty() {
                    out.data("\n\n");
                    out.append(&render_tools(&m.tools));
                }
            }
            "user" => {
                out.control(USER);
                let parts: Vec<ControlText> = m
                    .blocks
                    .iter()
                    .map(|b| {
                        if b.is_tool {
                            let mut t = ControlText::new();
                            t.data("<tool_result>");
                            t.append(&b.text);
                            t.data("</tool_result>");
                            t
                        } else {
                            b.text.clone()
                        }
                    })
                    .collect();
                out.join(&parts, "\n\n");
            }
            "latest_reminder" => {
                out.control(REMINDER);
                out.append(&m.content);
            }
            "assistant" => {
                if thinking && (!drop_thinking || idx_isize > last_user) {
                    if let Some(rc) = &m.reasoning_content {
                        out.append(rc);
                    }
                    out.control(THINK_END);
                }
                out.append(&m.content);
                if !m.tool_calls.is_empty() {
                    out.append(&render_calls(&m.tool_calls));
                }
                out.control(EOS);
            }
            _ => {}
        }
        let nxt = merged.get(idx + 1).map(|n| n.role.as_str());
        if let Some(nr) = nxt {
            if nr != "assistant" && nr != "latest_reminder" {
                continue;
            }
        }
        if m.role == "user" || (m.role == "system" && idx > 0) {
            out.control(ASSISTANT);
            if thinking && (!drop_thinking || idx_isize >= last_user) {
                out.control(THINK_OPEN);
            } else {
                out.control(THINK_END);
            }
        }
    }
    let starts_in_reasoning = out.text().ends_with(THINK_OPEN);
    Ok((out, starts_in_reasoning))
}

/// The prompt with its control tokens marked: what [`ChatFormat::encode_chat`] encodes and `render` returns as text.
pub fn control_text(messages: &Value, kwargs: &Map<String, Value>) -> Result<(ControlText, bool), TemplateError> {
    render_deepseek_v41(messages, kwargs)
}

impl ChatFormat for DeepseekV41Format {
    fn id(&self) -> &'static str {
        ENTRY.id
    }

    fn render(&self, messages: &Value, kwargs: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        let (text, starts_in_reasoning) = render_deepseek_v41(messages, kwargs)?;
        Ok(RenderedChat { text: text.into_text(), starts_in_reasoning })
    }

    fn render_bounded(
        &self,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Result<RenderedChat, TemplateError> {
        let res = self.render(messages, kwargs)?;
        if res.text.len() > max_bytes {
            // the limit, not a template failure: the server answers 413 as it does for every other format
            return Err(TemplateError::Limit);
        }
        Ok(res)
    }

    fn starts_in_reasoning(&self, prompt: &str) -> bool {
        prompt.ends_with(THINK_OPEN)
    }

    /// The 1214 reference's `tokenize_prompt`: the control tokens the format writes become their ids, and the text between two of them
    /// (message data included) is encoded with no added token recognized.
    fn encode_chat(
        &self,
        tok: &Tok,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Option<Result<(Vec<u32>, bool), ApiError>> {
        let encode = || {
            let (text, starts_in_reasoning) = render_deepseek_v41(messages, kwargs).map_err(crate::chat_data::template_error)?;
            if text.text().len() > max_bytes {
                return Err(crate::chat_data::template_error(TemplateError::Limit));
            }
            Ok((crate::chat_data::encode(tok, &text, max_bytes)?, starts_in_reasoning))
        };
        Some(encode())
    }

    fn reasoning_capabilities(&self) -> Option<ReasoningCapabilities> {
        Some(reasoning_capabilities())
    }

    fn tool_syntax(&self) -> ToolSyntax {
        DSML_TOOL_SYNTAX
    }

    fn check_media(&self, messages: &Value, allow_images: bool) -> Result<(), ApiError> {
        api::refuse_media(messages, allow_images)
    }

    fn is_image_part(&self, part: &Value) -> bool {
        part.as_object().is_some_and(part_is_image)
    }

    fn image_placeholder(&self, tok: &Tok) -> Result<(u32, &'static str), String> {
        let id = tok.token_to_id(IMAGE_PLACEHOLDER).ok_or("the tokenizer has no <｜deepseek_image｜> image placeholder")?;
        Ok((id, IMAGE_PLACEHOLDER))
    }

    /// The span is the family's own, `num_image_tokens` = `n_llm_h * (n_llm_w + 1) + 2` positions: IMAGE_START, then each row's `n_llm_w`
    /// image slots and a row separator, then IMAGE_END, every one of them the placeholder id. The splice writes all of them over the prompt,
    /// so the prompt must hold all of them. The encoder's row count (`n_llm_h * n_llm_w`) is short by `n_llm_h + 2`, and a span of that
    /// length would overwrite the chat tokens after the placeholder.
    fn place_images(&self, tok: &Tok, ids: &[u32], encoded: &[EncodedRef<'_>]) -> Result<(Vec<u32>, Vec<Placed>), ApiError> {
        let mut counts = Vec::with_capacity(encoded.len());
        for e in encoded {
            if e.tokens != e.merged.0 * e.merged.1 {
                return Err(ApiError::status(
                    500,
                    "server_error",
                    format!(
                        "the image encoder returned {} rows for a {}x{} grid (one row per cell)",
                        e.tokens, e.merged.0, e.merged.1
                    ),
                ));
            }
            counts.push(num_image_tokens(e.merged.0, e.merged.1));
        }
        let (ids, spans) = self.expand_images(tok, ids, &counts)?;
        let placed =
            spans.iter().zip(encoded).map(|(sp, e)| Placed { start: sp.start, tokens: sp.tokens, merged: e.merged }).collect();
        Ok((ids, placed))
    }

    /// The span's token count comes with the pixel preprocessing (the aligner grid), not the size alone.
    fn image_tokens(&self, _height: usize, _width: usize) -> Option<Result<usize, String>> {
        None
    }

    fn serves_images(&self) -> bool {
        true
    }
}
