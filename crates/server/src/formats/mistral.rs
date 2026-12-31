//! Mistral's instruct chat format, tokenizer version v15 (the version `tekken.json` names), for packs that carry a `tekken.json`.
//!
//! The format has no template: the reference (`mistral_common`, which the model's own server uses) builds the prompt as token ids,
//! control tokens by id and every piece of text tokenized on its own. This module does the same in three steps that follow the
//! reference's: read the OpenAI-shaped request ([`read`]), merge adjacent turns and order tool results ([`normalize`]), check the
//! conversation ([`validate`]), then lay out the segments ([`layout`]):
//!
//! ```text
//! <s>
//! [SYSTEM_PROMPT]text[/SYSTEM_PROMPT]                         each system turn, where it stands
//! [AVAILABLE_TOOLS][{"type": "function", ...}][/AVAILABLE_TOOLS]   before the first user turn, when tools are offered
//! [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]    before the first user turn
//! [INST]text[/INST]
//! [THINK]reasoning[/THINK]answer[TOOL_CALLS]name[ARGS]{"a": 1}</s>
//! [TOOL_RESULTS]text[/TOOL_RESULTS]
//! ```
//!
//! JSON in the prompt (tool definitions, call arguments, the settings) is written as Python writes it ([`crate::pyjson`]). Text never
//! becomes a control token: `[INST]` typed by a user is ordinary text. An image is one `[IMG]` placeholder that
//! [`ChatFormat::place_images`] expands to its grid of `[IMG]`, `[IMG_BREAK]` and `[IMG_END]`; the images of a request are taken in the
//! order of those placeholders ([`image_order`]), which tool results that arrive out of call order change.
//!
//! Known differences from the reference: a tool's `parameters` and a response format's schema are not checked against the JSON Schema
//! Draft 7 meta-schema here (the reference refuses an invalid one), and audio parts are refused (this tokenizer file declares no audio).
//! One difference is the server's, for every model: a request with `tool_choice: "none"` reaches this module without its tools, so
//! the prompt carries no `[AVAILABLE_TOOLS]` block (the reference keeps the block).

use crate::api::ApiError;
use crate::chat_format::{ChatFormat, EncodedRef, FormatEntry, Placed, RenderedChat, ReplyReader, ReplyStart};
use crate::pyjson::{self, LoadError, PyJson};
use crate::reasoning::Split;
use crate::reasoning_caps::{AliasTable, EffortLevel, Markers, ReasoningCapabilities, TemplateVar};
use crate::structured::OwnBlocks;
use crate::tekken::{ImageConfig, Settings, Tekken};
use crate::template::TemplateError;
use crate::tokenizer::{StreamDecoder, Tok};
use crate::tools::{ToolCall, ToolSchemas, ToolSyntax};
use crate::vision::{self, ImageRef, Limits};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub const ID: &str = "mistral_v15";

/// Selected by `--chat-format mistral_v15`, or by a pack whose `config.json` names it as its `model_type`.
pub const ENTRY: FormatEntry = FormatEntry { id: ID, names: &[ID], open };

/// The tokenizer version this module lays out.
pub const VERSION: &str = "v15";

const BOS: &str = "<s>";
const EOS: &str = "</s>";
const INST: &str = "[INST]";
const INST_END: &str = "[/INST]";
const TOOLS: &str = "[AVAILABLE_TOOLS]";
const TOOLS_END: &str = "[/AVAILABLE_TOOLS]";
const RESULTS: &str = "[TOOL_RESULTS]";
const RESULTS_END: &str = "[/TOOL_RESULTS]";
pub const CALLS: &str = "[TOOL_CALLS]";
pub const ARGS: &str = "[ARGS]";
const SYSTEM: &str = "[SYSTEM_PROMPT]";
const SYSTEM_END: &str = "[/SYSTEM_PROMPT]";
const THINK: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
const SETTINGS: &str = "[MODEL_SETTINGS]";
const SETTINGS_END: &str = "[/MODEL_SETTINGS]";
const IMG: &str = "[IMG]";
const IMG_BREAK: &str = "[IMG_BREAK]";
const IMG_END: &str = "[IMG_END]";

/// The control tokens that open or close a turn in the prompt. A reply that generates one has left its own turn, so each is a stop
/// (`[TOOL_CALLS]`, `[ARGS]`, `[THINK]` and `[/THINK]` belong to the reply and are not).
const ROLE_STOPS: [&str; 15] = [
    BOS,
    INST,
    INST_END,
    TOOLS,
    TOOLS_END,
    RESULTS,
    RESULTS_END,
    IMG,
    "<pad>",
    IMG_BREAK,
    IMG_END,
    SYSTEM,
    SYSTEM_END,
    SETTINGS,
    SETTINGS_END,
];

/// Every reasoning effort the reference's request type knows; a tokenizer file allows some of them.
const KNOWN_EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// What the conversation is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The prompt of a reply: the conversation ends with a user turn, tool results, or an assistant turn to continue.
    Prompt,
    /// A whole conversation: it ends with an assistant turn, which is laid out with its end token (calibration and training rows).
    Finished,
}

/// One request, as the reference's `ChatCompletionRequest.from_openai` takes it.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    pub messages: &'a Value,
    pub tools: Option<&'a Value>,
    pub reasoning_effort: Option<&'a Value>,
    pub response_format: Option<&'a Value>,
    pub continue_final_message: Option<&'a Value>,
}

impl<'a> Request<'a> {
    /// The request of a server call: the messages, and the tools, effort and response format the server put in the kwargs.
    pub fn from_kwargs(messages: &'a Value, kwargs: &'a Map<String, Value>) -> Self {
        Self {
            messages,
            tools: kwargs.get("tools"),
            reasoning_effort: kwargs.get("reasoning_effort"),
            response_format: kwargs.get("response_format"),
            continue_final_message: kwargs.get("continue_final_message"),
        }
    }

    /// The request held by one JSON object (`{"messages": ..., "tools": ..., "reasoning_effort": ...}`).
    pub fn from_object(o: &'a Value) -> Self {
        static NULL: Value = Value::Null;
        Self {
            messages: o.get("messages").unwrap_or(&NULL),
            tools: o.get("tools"),
            reasoning_effort: o.get("reasoning_effort"),
            response_format: o.get("response_format"),
            continue_final_message: o.get("continue_final_message"),
        }
    }
}

/// One piece of the prompt, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Seg {
    /// A control token, by its spelling.
    Control(&'static str),
    /// Text, tokenized on its own.
    Text(String),
    /// One image: a single `[IMG]` until the image's size is known.
    Image(ImageAt),
}

/// Where the request has an image: its message and its part of that message's content. The prompt may have the images in another order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageAt {
    pub message: usize,
    pub part: usize,
}

#[derive(Clone, Debug, PartialEq)]
enum Part {
    Text(String),
    Think { text: String, closed: bool },
    Image(ImageAt),
}

#[derive(Clone, Debug, PartialEq)]
enum Content {
    Str(String),
    Parts(Vec<Part>),
}

impl Content {
    /// Python's truth of the content: a non-empty string or a non-empty list.
    fn truthy(&self) -> bool {
        match self {
            Content::Str(s) => !s.is_empty(),
            Content::Parts(p) => !p.is_empty(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Call {
    id: String,
    name: String,
    /// The arguments as the request gave them: JSON text.
    args: String,
}

#[derive(Clone, Debug, PartialEq)]
enum Msg {
    System(Content),
    User(Content),
    Assistant { content: Option<Content>, calls: Option<Vec<Call>>, prefix: bool },
    Tool { content: Content, id: Option<String>, name: Option<String> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

impl Msg {
    fn role(&self) -> Role {
        match self {
            Msg::System(_) => Role::System,
            Msg::User(_) => Role::User,
            Msg::Assistant { .. } => Role::Assistant,
            Msg::Tool { .. } => Role::Tool,
        }
    }
}

struct Tool {
    name: String,
    description: String,
    parameters: PyJson,
}

type R<T> = Result<T, String>;

fn kind(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "a list",
        Value::Object(_) => "an object",
    }
}

/// A key that is absent or null.
fn given<'a>(o: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    o.get(key).filter(|v| !v.is_null())
}

/// One content part of a `role` message (a message kind takes only some part types). `at` is its place in the request.
fn read_part(p: &Value, role: Role, at: ImageAt) -> R<Part> {
    let o = p.as_object().ok_or_else(|| format!("a content part must be an object, got {}", kind(p)))?;
    let ty = match o.get("type") {
        None | Some(Value::Null) => return Err("a content part must have a type".into()),
        Some(Value::String(t)) => t.as_str(),
        Some(t) => return Err(format!("a content part's type must be a string, got {}", kind(t))),
    };
    match ty {
        "text" => match o.get("text") {
            Some(Value::String(t)) => Ok(Part::Text(t.clone())),
            _ => Err("a text part must have a string `text`".into()),
        },
        "thinking" => {
            if role != Role::Assistant {
                return Err(format!("a thinking part cannot be used in a {} message", role.name()));
            }
            let text = match o.get("thinking") {
                Some(Value::String(t)) => t.clone(),
                _ => return Err("a thinking part must have a string `thinking`".into()),
            };
            let closed = match o.get("closed") {
                None => true,
                Some(Value::Bool(b)) => *b,
                Some(_) => return Err("a thinking part's `closed` must be a boolean".into()),
            };
            Ok(Part::Think { text, closed })
        }
        "image_url" => {
            if role != Role::User && role != Role::Tool {
                return Err(format!("an image part cannot be used in a {} message", role.name()));
            }
            let has_url = match o.get("image_url") {
                Some(Value::String(_)) => true,
                Some(Value::Object(u)) => u.get("url").is_some_and(Value::is_string),
                _ => false,
            };
            if !has_url {
                return Err("an image_url part must have a string url".into());
            }
            Ok(Part::Image(at))
        }
        "image" | "input_audio" | "audio_url" => Err(format!("a content part of type `{ty}` is not supported by this model")),
        other => Err(format!("`{other}` is not a content part type")),
    }
}

/// The `content` of the request's message `message`: a string or a list of parts (`None`: null).
fn read_content(v: &Value, role: Role, message: usize) -> R<Option<Content>> {
    match v {
        Value::Null => Ok(None),
        Value::String(s) => Ok(Some(Content::Str(s.clone()))),
        Value::Array(parts) => {
            let part = |(part, p)| read_part(p, role, ImageAt { message, part });
            Ok(Some(Content::Parts(parts.iter().enumerate().map(part).collect::<R<_>>()?)))
        }
        other => Err(format!("{} message content must be a string or a list of parts, got {}", role.name(), kind(other))),
    }
}

fn read_call(c: &Value) -> R<Call> {
    let o = c.as_object().ok_or("a tool call must be an object")?;
    let id = match o.get("id") {
        None => "null".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err("a tool call's id must be a string".into()),
    };
    if let Some(t) = o.get("type") {
        if t.as_str() != Some("function") {
            return Err("a tool call's type must be `function`".into());
        }
    }
    let f = o.get("function").and_then(Value::as_object).ok_or("a tool call must have a `function` object")?;
    let name = f.get("name").and_then(Value::as_str).ok_or("a tool call's function must have a string `name`")?.to_string();
    let args = match f.get("arguments") {
        None => return Err("a tool call's function must have `arguments`".into()),
        Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(v @ Value::Object(_)) => pyjson::dumps_value(v),
        Some(other) => return Err(format!("a tool call's arguments must be a JSON string or an object, got {}", kind(other))),
    };
    Ok(Call { id, name, args })
}

fn read_message(index: usize, m: &Value) -> R<Msg> {
    let o = m.as_object().ok_or("a message must be an object")?;
    let role = match o.get("role").and_then(Value::as_str) {
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        Some("tool") => Role::Tool,
        Some("system" | "developer") => Role::System,
        Some(other) => return Err(format!("unknown message role: {other}")),
        None => return Err("a message must have a string `role`".into()),
    };
    if role != Role::Assistant && !o.contains_key("content") {
        return Err(format!("content must be provided for {} messages", role.name()));
    }
    let content = read_content(o.get("content").unwrap_or(&Value::Null), role, index)?;
    let required =
        |c: Option<Content>| c.ok_or_else(|| format!("{} message content must be a string or a list of parts", role.name()));
    match role {
        Role::User => Ok(Msg::User(required(content)?)),
        Role::System => Ok(Msg::System(required(content)?)),
        Role::Tool => {
            let id = match o.get("tool_call_id") {
                None => return Err("tool_call_id must be provided for tool messages".into()),
                Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => return Err("tool_call_id must be a string".into()),
            };
            let name = match o.get("name") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => return Err("a tool message's name must be a string".into()),
            };
            Ok(Msg::Tool { content: required(content)?, id, name })
        }
        Role::Assistant => {
            let calls = match o.get("tool_calls") {
                None | Some(Value::Null) => None,
                Some(Value::Array(list)) => Some(list.iter().map(read_call).collect::<R<Vec<_>>>()?),
                Some(other) => return Err(format!("tool_calls must be a list, got {}", kind(other))),
            };
            // `reasoning` and `reasoning_content` are one field under two names
            let thinking = match (given(o, "reasoning_content"), given(o, "reasoning")) {
                (None, None) => None,
                (Some(a), None) | (None, Some(a)) => Some(a),
                (Some(a), Some(b)) if a == b => Some(a),
                _ => return Err("`reasoning_content` and `reasoning` should be equal".into()),
            };
            // an empty value of any type is no reasoning (the reference tests its truth)
            let empty = |v: &Value| match v {
                Value::Null => true,
                Value::Bool(b) => !b,
                Value::Number(n) => n.as_f64() == Some(0.0),
                Value::String(s) => s.is_empty(),
                Value::Array(a) => a.is_empty(),
                Value::Object(o) => o.is_empty(),
            };
            let thinking = match thinking {
                Some(v) if empty(v) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(other) => return Err(format!("reasoning must be a string, got {}", kind(other))),
                None => None,
            };
            let content = match thinking {
                None => content,
                Some(text) => {
                    let think = Part::Think { text, closed: true };
                    Some(Content::Parts(match content {
                        None => vec![think],
                        Some(Content::Str(s)) => vec![think, Part::Text(s)],
                        Some(Content::Parts(mut parts)) => {
                            if parts.iter().any(|p| matches!(p, Part::Think { .. })) {
                                return Err(
                                    "a message cannot have both thinking parts in `content` and a top-level `reasoning` or `reasoning_content` field"
                                        .into(),
                                );
                            }
                            parts.insert(0, think);
                            parts
                        }
                    }))
                }
            };
            Ok(Msg::Assistant { content, calls, prefix: false })
        }
    }
}

fn read_tool(t: &Value) -> R<Tool> {
    let o = t.as_object().ok_or("a tool must be an object")?;
    if let Some(ty) = o.get("type") {
        if ty.as_str() != Some("function") {
            return Err("a tool's type must be `function`".into());
        }
    }
    let f = o.get("function").and_then(Value::as_object).ok_or("a tool must have a `function` object")?;
    let name = f.get("name").and_then(Value::as_str).ok_or("a tool's function must have a string `name`")?.to_string();
    let description = match f.get("description") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err("a tool's description must be a string".into()),
    };
    let parameters = match f.get("parameters") {
        None | Some(Value::Null) => PyJson::Dict(Vec::new()),
        Some(v @ Value::Object(_)) => pyjson::from_value(v),
        Some(_) => return Err("a tool's parameters must be an object".into()),
    };
    match f.get("strict") {
        None | Some(Value::Null | Value::Bool(_)) => {}
        Some(_) => return Err("a tool's `strict` must be a boolean".into()),
    }
    Ok(Tool { name, description, parameters })
}

/// The schema a response format puts in the model settings: the request's own for `json_schema`, any object or array for
/// `json_object`, none for text.
fn read_response_format(rf: Option<&Value>) -> R<Option<PyJson>> {
    let Some(rf) = rf.filter(|v| !v.is_null()) else { return Ok(None) };
    let o = rf.as_object().ok_or("response_format must be an object")?;
    let ty = match o.get("type") {
        None => "text",
        Some(Value::String(t)) if matches!(t.as_str(), "text" | "json_object" | "json_schema") => t.as_str(),
        Some(_) => return Err("response_format.type must be `text`, `json_object` or `json_schema`".into()),
    };
    let schema = match given(o, "json_schema") {
        None => None,
        Some(js) => {
            let js = js.as_object().ok_or("response_format.json_schema must be an object")?;
            if !js.get("name").is_some_and(Value::is_string) {
                return Err("response_format.json_schema.name must be a string".into());
            }
            match js.get("description") {
                None | Some(Value::Null | Value::String(_)) => {}
                Some(_) => return Err("response_format.json_schema.description must be a string".into()),
            }
            match js.get("strict") {
                None | Some(Value::Null | Value::Bool(_)) => {}
                Some(_) => return Err("response_format.json_schema.strict must be a boolean".into()),
            }
            match js.get("schema") {
                Some(s @ Value::Object(_)) => Some(pyjson::from_value(s)),
                _ => return Err("response_format.json_schema.schema must be an object".into()),
            }
        }
    };
    match ty {
        "json_schema" => schema.map(Some).ok_or_else(|| "response format `json_schema` must define the schema".to_string()),
        "json_object" => Ok(Some(pyjson::from_value(&json!({"anyOf": [{"type": "object"}, {"type": "array"}]})))),
        _ => Ok(None),
    }
}

/// The reasoning effort of the request, checked against the tokenizer file: `None` when the file declares no efforts.
fn read_effort(effort: Option<&Value>, settings: &Settings) -> R<Option<String>> {
    let effort = match effort {
        None | Some(Value::Null) => None,
        Some(Value::String(e)) if KNOWN_EFFORTS.contains(&e.as_str()) => Some(e.as_str()),
        Some(_) => return Err(format!("reasoning_effort should be one of {:?}", KNOWN_EFFORTS)),
    };
    match (&settings.efforts, effort) {
        (None, None) => Ok(None),
        (None, Some(_)) => Err("reasoning_effort is not supported for this model".into()),
        (Some(cfg), None) => Ok(Some(cfg.default.clone())),
        (Some(cfg), Some(e)) if cfg.values.iter().any(|v| v == e) => Ok(Some(e.to_string())),
        (Some(cfg), Some(_)) => Err(format!("reasoning_effort should be one of {:?}.", cfg.values)),
    }
}

/// Merge the contents of adjacent messages of one role: texts of different messages join with a blank line, the text parts of one
/// message join directly, an empty text is skipped, and a part that is not text keeps its place between the texts around it.
fn merge_contents(contents: &[Option<&Content>]) -> Content {
    let mut all: Vec<Part> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    for content in contents {
        let mut new_message = !cur.is_empty();
        match content {
            None => {}
            Some(Content::Str(s)) => {
                if !s.is_empty() {
                    cur.push(if new_message { format!("\n\n{s}") } else { s.clone() });
                }
            }
            Some(Content::Parts(parts)) => {
                for p in parts {
                    match p {
                        Part::Text(t) => {
                            if t.is_empty() {
                                continue;
                            }
                            let join = if !cur.is_empty() && new_message { "\n\n" } else { "" };
                            cur.push(format!("{join}{t}"));
                            new_message = false;
                        }
                        other => {
                            if !cur.is_empty() {
                                all.push(Part::Text(cur.concat()));
                                cur.clear();
                            }
                            all.push(other.clone());
                        }
                    }
                }
            }
        }
    }
    if all.is_empty() {
        return Content::Str(cur.concat());
    }
    if !cur.is_empty() {
        all.push(Part::Text(cur.concat()));
    }
    Content::Parts(all)
}

/// The conversation as it is laid out: adjacent user turns are one turn, adjacent assistant turns are one turn (their calls in order),
/// each system turn and each tool result stays its own, and the tool results of one group follow the order of the calls they answer.
fn normalize(messages: Vec<Msg>) -> Vec<Msg> {
    let mut out: Vec<Msg> = Vec::new();
    // the ids of the calls made since the last group of tool results
    // the place of the last call with each id among the calls since the last tool results, and how many calls that is
    let mut call_at: HashMap<String, usize> = HashMap::new();
    let mut n_calls = 0;
    let mut i = 0;
    while i < messages.len() {
        let role = messages[i].role();
        let mut j = i;
        while j < messages.len() && messages[j].role() == role {
            j += 1;
        }
        let group = &messages[i..j];
        match role {
            Role::User => {
                let contents: Vec<Option<&Content>> =
                    group.iter().map(|m| if let Msg::User(c) = m { Some(c) } else { None }).collect();
                out.push(Msg::User(merge_contents(&contents)));
            }
            Role::System => {
                for m in group {
                    if let Msg::System(c) = m {
                        out.push(Msg::System(merge_contents(&[Some(c)])));
                    }
                }
            }
            Role::Assistant => {
                let mut contents = Vec::new();
                let mut calls: Vec<Call> = Vec::new();
                let mut prefix = false;
                for m in group {
                    if let Msg::Assistant { content, calls: c, prefix: p } = m {
                        contents.push(content.as_ref());
                        calls.extend(c.iter().flatten().cloned());
                        prefix |= p;
                    }
                }
                for c in &calls {
                    call_at.insert(c.id.clone(), n_calls);
                    n_calls += 1;
                }
                let calls = if calls.is_empty() { None } else { Some(calls) };
                out.push(Msg::Assistant { content: Some(merge_contents(&contents)), calls, prefix });
            }
            Role::Tool => {
                let mut results: Vec<(usize, usize, Msg)> = Vec::new();
                // the place of the last result with each id (an absent id is its own key, not the `null` of the call lookup)
                let mut last_with: HashMap<Option<&String>, usize> = HashMap::new();
                for (k, m) in group.iter().enumerate() {
                    if let Msg::Tool { id, .. } = m {
                        last_with.insert(id.as_ref(), k);
                    }
                }
                for (k, m) in group.iter().enumerate() {
                    if let Msg::Tool { content, id, name } = m {
                        let key = id.as_deref().filter(|s| !s.is_empty()).unwrap_or("null");
                        // the place of the call it answers (the last call with that id), then the last result with the same id
                        let call = call_at.get(key).copied().unwrap_or(usize::MAX);
                        let same = last_with.get(&id.as_ref()).copied().unwrap_or(k);
                        results.push((
                            call,
                            same,
                            Msg::Tool { content: merge_contents(&[Some(content)]), id: id.clone(), name: name.clone() },
                        ));
                    }
                }
                results.sort_by_key(|r| (r.0, r.1));
                out.extend(results.into_iter().map(|r| r.2));
                call_at.clear();
                n_calls = 0;
            }
        }
        i = j;
    }
    out
}

/// `^[a-zA-Z0-9_-]{1,64}$`
fn valid_name(name: &str) -> bool {
    (1..=64).contains(&name.len()) && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

const NAME_RULE: &str = "must be a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of 64";
const ID_RULE: &str = "tool call id must be a non-empty string other than 'null'";

fn validate(messages: &[Msg], tools: &[Tool], mode: Mode) -> R<()> {
    let Some(last) = messages.last() else { return Err("conversation must have at least one message".into()) };
    let first = messages[0].role();
    if (messages.len() == 1 && !matches!(first, Role::User | Role::System)) || first == Role::Tool {
        return Err("conversation must start with a user message or system message".into());
    }
    if mode == Mode::Finished {
        match last {
            Msg::Assistant { prefix: false, .. } => {}
            Msg::Assistant { .. } => return Err("cannot continue the final message of a finished conversation".into()),
            other => {
                return Err(format!("expected last role assistant for a finished conversation but got {}", other.role().name()))
            }
        }
    } else if messages.len() > 1 && matches!(last, Msg::Assistant { prefix: false, .. }) {
        return Err("expected last role user or tool (or assistant with continue_final_message) but got assistant".into());
    }
    for pair in messages.windows(2) {
        let (prev, cur) = (pair[0].role(), pair[1].role());
        let ok = match prev {
            Role::System => matches!(cur, Role::User | Role::Assistant | Role::System),
            Role::User => matches!(cur, Role::Assistant | Role::System | Role::User),
            Role::Assistant => matches!(cur, Role::Assistant | Role::User | Role::Tool),
            Role::Tool => matches!(cur, Role::Assistant | Role::Tool | Role::User),
        };
        if !ok {
            let mut e = format!("unexpected role '{}' after role '{}'", cur.name(), prev.name());
            if cur == Role::Tool && prev == Role::User {
                e.push_str(": tool messages must come right after the assistant message that made the tool calls (or after another tool message)");
            }
            return Err(e);
        }
    }
    // every tool result answers a call of the assistant turn before it, once
    let mut expected: HashSet<&str> = HashSet::new();
    let mut observed: HashSet<&str> = HashSet::new();
    for m in messages {
        match m {
            Msg::Tool { id, .. } => {
                // an absent id is not a call's id (a call's is a string); it is refused below by its own rule
                let id = id.as_deref().unwrap_or("\u{0}absent");
                if observed.contains(id) {
                    return Err("duplicate tool call id in tool results".into());
                }
                if !expected.contains(id) {
                    return Err("unexpected tool call id in tool results".into());
                }
                observed.insert(id);
            }
            Msg::Assistant { calls, .. } => {
                if expected.len() != observed.len() {
                    return Err("not the same number of function calls and responses".into());
                }
                expected.clear();
                observed.clear();
                for c in calls.iter().flatten() {
                    if !expected.insert(&c.id) {
                        return Err("duplicate tool call id in assistant message".into());
                    }
                }
            }
            _ => {}
        }
    }
    for (i, m) in messages.iter().enumerate() {
        match m {
            Msg::Assistant { content, calls, prefix } => {
                let has_calls = calls.as_ref().is_some_and(|c| !c.is_empty());
                if !content.as_ref().is_some_and(Content::truthy) && !has_calls {
                    return Err("assistant message must have either content or tool_calls, but not none".into());
                }
                for c in calls.iter().flatten() {
                    if c.id.is_empty() || c.id == "null" {
                        return Err(ID_RULE.into());
                    }
                    if !valid_name(&c.name) {
                        return Err(format!("function name {NAME_RULE}"));
                    }
                }
                if *prefix && i != messages.len() - 1 {
                    return Err("only the last message can be continued".into());
                }
            }
            Msg::Tool { id, name, .. } => {
                if name.as_deref().is_some_and(|n| !valid_name(n)) {
                    return Err(format!("function name {NAME_RULE}"));
                }
                if !id.as_deref().is_some_and(|id| !id.is_empty() && id != "null") {
                    return Err(ID_RULE.into());
                }
            }
            Msg::User(_) | Msg::System(_) => {}
        }
    }
    if let Some(t) = tools.iter().find(|t| !valid_name(&t.name)) {
        return Err(format!("function name {NAME_RULE} (tool `{}`)", t.name.chars().take(80).collect::<String>()));
    }
    Ok(())
}

/// The JSON text of a call's arguments in the prompt: the arguments read as JSON and written back; text that is not JSON is written
/// as a JSON string.
fn call_arguments(args: &str) -> R<String> {
    if args.is_empty() {
        return Ok("{}".into());
    }
    match pyjson::loads(args) {
        Ok(v) => Ok(pyjson::dumps(&v)),
        Err(LoadError::Invalid) => Ok(pyjson::dumps(&PyJson::Str(args.to_string()))),
        Err(LoadError::TooDeep) => Err(format!("tool call arguments are nested deeper than {} levels", pyjson::MAX_DEPTH)),
    }
}

fn tools_json(tools: &[Tool]) -> String {
    let s = |x: &str| PyJson::Str(x.to_string());
    let list = tools
        .iter()
        .map(|t| {
            let function = PyJson::Dict(vec![
                ("name".into(), s(&t.name)),
                ("description".into(), s(&t.description)),
                ("parameters".into(), t.parameters.clone()),
            ]);
            PyJson::Dict(vec![("type".into(), s("function")), ("function".into(), function)])
        })
        .collect();
    pyjson::dumps(&PyJson::List(list))
}

fn push_content(content: &Content, out: &mut Vec<Seg>) {
    match content {
        Content::Str(s) => out.push(Seg::Text(s.clone())),
        Content::Parts(parts) => {
            // a single image after text only goes first
            let n = parts.len();
            let image_last =
                n >= 2 && matches!(parts[n - 1], Part::Image(_)) && parts[..n - 1].iter().all(|p| matches!(p, Part::Text(_)));
            let order: Vec<&Part> =
                if image_last { std::iter::once(&parts[n - 1]).chain(&parts[..n - 1]).collect() } else { parts.iter().collect() };
            for p in order {
                match p {
                    Part::Text(t) => out.push(Seg::Text(t.clone())),
                    Part::Image(at) => out.push(Seg::Image(*at)),
                    Part::Think { text, closed } => {
                        out.push(Seg::Control(THINK));
                        out.push(Seg::Text(text.clone()));
                        if *closed {
                            out.push(Seg::Control(THINK_END));
                        }
                    }
                }
            }
        }
    }
}

/// The request's messages, each image with its place in the request.
fn read_messages(messages: &Value) -> R<Vec<Msg>> {
    let list = messages.as_array().ok_or("messages must be a list")?;
    list.iter().enumerate().map(|(i, m)| read_message(i, m)).collect()
}

/// The images of `messages` in the order the prompt has them, by the steps [`layout`] takes: the messages are read, normalized (which puts
/// tool results in the order of their calls) and their contents written.
pub fn image_order(messages: &Value) -> R<Vec<ImageAt>> {
    let mut segs = Vec::new();
    for m in normalize(read_messages(messages)?) {
        match &m {
            Msg::System(c) | Msg::User(c) | Msg::Tool { content: c, .. } | Msg::Assistant { content: Some(c), .. } => {
                push_content(c, &mut segs)
            }
            Msg::Assistant { content: None, .. } => {}
        }
    }
    Ok(segs.iter().filter_map(|s| if let Seg::Image(at) = s { Some(*at) } else { None }).collect())
}

/// The prompt's pieces in order.
pub fn layout(request: &Request<'_>, settings: &Settings, mode: Mode) -> R<Vec<Seg>> {
    let mut messages = read_messages(request.messages)?;
    match request.continue_final_message {
        None | Some(Value::Bool(false)) => {}
        Some(Value::Bool(true)) => match messages.last_mut() {
            Some(Msg::Assistant { prefix, .. }) => *prefix = true,
            _ => return Err("continue_final_message requires the final message to be an assistant message".into()),
        },
        Some(_) => return Err("continue_final_message must be a boolean".into()),
    }
    let tools: Vec<Tool> = match request.tools {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(list)) => list.iter().map(read_tool).collect::<R<_>>()?,
        Some(_) => return Err("tools must be a list".into()),
    };
    let schema = read_response_format(request.response_format)?;
    let effort = read_effort(request.reasoning_effort, settings)?;
    let messages = normalize(messages);
    validate(&messages, &tools, mode)?;

    // the model settings, keys in order
    let mut model_settings: Vec<(String, PyJson)> = Vec::new();
    if let Some(schema) = schema {
        if !settings.json_schema {
            return Err("json_schema is not supported for this model".into());
        }
        model_settings.push(("json_schema".into(), schema));
    }
    if let Some(e) = effort {
        model_settings.push(("reasoning_effort".into(), PyJson::Str(e)));
    }

    let mut out = vec![Seg::Control(BOS)];
    let first_user = messages.iter().position(|m| m.role() == Role::User);
    for (i, m) in messages.iter().enumerate() {
        match m {
            Msg::System(content) => {
                out.push(Seg::Control(SYSTEM));
                push_content(content, &mut out);
                out.push(Seg::Control(SYSTEM_END));
            }
            Msg::User(content) => {
                if Some(i) == first_user {
                    if !tools.is_empty() {
                        out.push(Seg::Control(TOOLS));
                        out.push(Seg::Text(tools_json(&tools)));
                        out.push(Seg::Control(TOOLS_END));
                    }
                    if !model_settings.is_empty() {
                        out.push(Seg::Control(SETTINGS));
                        out.push(Seg::Text(pyjson::dumps(&PyJson::Dict(model_settings.clone()))));
                        out.push(Seg::Control(SETTINGS_END));
                    }
                }
                out.push(Seg::Control(INST));
                push_content(content, &mut out);
                out.push(Seg::Control(INST_END));
            }
            Msg::Assistant { content, calls, prefix } => {
                match content {
                    Some(Content::Str(s)) if !s.is_empty() => {
                        // a turn to continue does not end in spaces the model would have to repeat
                        out.push(Seg::Text(if *prefix { s.trim_end_matches(' ').to_string() } else { s.clone() }));
                    }
                    Some(c @ Content::Parts(p)) if !p.is_empty() => push_content(c, &mut out),
                    _ => {}
                }
                for c in calls.iter().flatten() {
                    out.push(Seg::Control(CALLS));
                    out.push(Seg::Text(c.name.clone()));
                    out.push(Seg::Control(ARGS));
                    out.push(Seg::Text(call_arguments(&c.args)?));
                }
                if !prefix {
                    out.push(Seg::Control(EOS));
                }
            }
            Msg::Tool { content, .. } => {
                out.push(Seg::Control(RESULTS));
                push_content(content, &mut out);
                out.push(Seg::Control(RESULTS_END));
            }
        }
    }
    Ok(out)
}

/// The prompt as text: control tokens by their spelling (what the token ids decode to with special tokens kept).
pub fn text_of(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Control(c) => out.push_str(c),
            Seg::Text(t) => out.push_str(t),
            Seg::Image(_) => out.push_str(IMG),
        }
    }
    out
}

/// Whether the prompt ends inside an open reasoning block: the last control token is `[THINK]`.
fn ends_in_reasoning(segs: &[Seg]) -> bool {
    segs.iter().rev().find_map(|s| if let Seg::Control(c) = s { Some(*c == THINK) } else { None }).unwrap_or(false)
}

/// The token ids of the pieces: a control token is its id, each text is tokenized on its own, an image is one `[IMG]`.
pub fn ids_of(segs: &[Seg], tekken: &Tekken) -> R<Vec<u32>> {
    let mut ids = Vec::new();
    for s in segs {
        match s {
            Seg::Control(c) => ids.push(tekken.special_id(c).ok_or_else(|| format!("tekken.json has no {c} token"))?),
            Seg::Text(t) => ids.extend(tekken.encode(t)),
            Seg::Image(_) => ids.push(tekken.special_id(IMG).ok_or("tekken.json has no [IMG] token")?),
        }
    }
    Ok(ids)
}

/// The token ids of one request (`{"messages": ..., "tools": ..., ...}`), each image as one `[IMG]`.
pub fn encode_request(tekken: &Tekken, request: &Request<'_>, mode: Mode) -> R<Vec<u32>> {
    if tekken.settings.version != VERSION {
        return Err(format!("tokenizer version {} is not {VERSION}", tekken.settings.version));
    }
    ids_of(&layout(request, &tekken.settings, mode)?, tekken)
}

/// The token grid of an image `width` x `height` pixels, as (rows, columns): the image is scaled down to the longest side the file
/// allows, and one token covers a square of `patch_size * spatial_merge_size` pixels.
pub fn image_grid(cfg: &ImageConfig, width: usize, height: usize) -> R<(usize, usize)> {
    if width == 0 || height == 0 {
        return Err("an image must be at least 1 x 1 pixels".into());
    }
    let max = cfg.max_image_size as f64;
    let ratio = (height as f64 / max).max(width as f64 / max);
    let (mut w, mut h) = (width, height);
    if ratio > 1.0 {
        // an extreme aspect ratio would otherwise round the shorter side to 0 pixels
        w = ((width as f64 / ratio).round_ties_even() as usize).max(1);
        h = ((height as f64 / ratio).round_ties_even() as usize).max(1);
    }
    let cell = cfg.patch_size * cfg.spatial_merge_size;
    Ok(((h - 1) / cell + 1, (w - 1) / cell + 1))
}

/// The tokens of one image with a grid of `rows` x `cols`: each row is `cols` x `[IMG]` then `[IMG_BREAK]`, and the last row ends with
/// `[IMG_END]` instead.
pub fn image_tokens(rows: usize, cols: usize, img: u32, img_break: u32, img_end: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(rows * (cols + 1));
    for r in 0..rows {
        out.extend(std::iter::repeat(img).take(cols));
        out.push(if r + 1 == rows { img_end } else { img_break });
    }
    out
}

/// Replace the i-th `[IMG]` placeholder of `ids` by the tokens of a `grids[i]` image; returns where each image starts and its length.
/// Refused when the placeholders and the grids do not pair up one to one.
pub fn expand_images(
    ids: &[u32],
    grids: &[(usize, usize)],
    img: u32,
    img_break: u32,
    img_end: u32,
) -> R<(Vec<u32>, Vec<(usize, usize)>)> {
    let mut out = Vec::with_capacity(ids.len());
    let mut spans = Vec::with_capacity(grids.len());
    let mut next = 0;
    for &id in ids {
        if id == img {
            let &(rows, cols) = grids.get(next).ok_or("the prompt has more image placeholders than images")?;
            if rows == 0 || cols == 0 {
                return Err("an image grid must be at least 1 x 1".into());
            }
            next += 1;
            let tokens = image_tokens(rows, cols, img, img_break, img_end);
            spans.push((out.len(), tokens.len()));
            out.extend(tokens);
        } else {
            out.push(id);
        }
    }
    if next != grids.len() {
        return Err("the prompt has fewer image placeholders than images".into());
    }
    Ok((out, spans))
}

// ---- the reply ----

/// Marks the tool-call text the reply reader writes for the tool splitter: a character the reader removes from the model's own text,
/// so text that only spells `[TOOL_CALLS]` is never read as a call.
const MARK: char = '\u{FFFE}';
const CALL_OPEN: &str = "\u{FFFE}[TOOL_CALLS]";
pub(crate) const CALL_ARGS: &str = "\u{FFFE}[ARGS]";
const CALL_CLOSE: &str = "\u{FFFE}[/TOOL_CALLS]";

/// The inside of one call as [`MistralReply`] writes it: `name`, the `[ARGS]` mark, the arguments as JSON. A model that leaves the
/// mark out is read at the first `{`. `None` when the name is not a function name or the arguments are not a JSON object.
pub fn parse_call(block: &str, schemas: &ToolSchemas) -> Option<ToolCall> {
    let (name, args) = match block.split_once(CALL_ARGS) {
        Some(split) => split,
        None => block.split_at(block.find('{').unwrap_or(block.len())),
    };
    let name = name.trim();
    if !valid_name(name) {
        return None;
    }
    let args = args.trim();
    let args = if args.is_empty() { "{}" } else { args };
    // any JSON object: read as a `Value`, one with a number beyond a double's range would not be
    if !args.starts_with('{') || serde_json::from_str::<serde::de::IgnoredAny>(args).is_err() {
        return None;
    }
    Some(ToolCall { name: schemas.resolve_name(name).unwrap_or_else(|| name.to_string()), arguments: args.to_string() })
}

pub const TOOL_SYNTAX: ToolSyntax = ToolSyntax { open: CALL_OPEN, close: CALL_CLOSE, parse: parse_call, bare: None };

/// Reads a reply from its token ids: `[THINK]` to `[/THINK]` is reasoning, `[TOOL_CALLS]name[ARGS]json` is a call (it runs to the next
/// `[TOOL_CALLS]` or the end of the reply, and ends an open reasoning block), everything else is content.
///
/// With tools offered, a call is held until it ends and then written to the content between the marks of [`TOOL_SYNTAX`] for the tool
/// splitter. A block that is not a call (no function name, or arguments that are not a JSON object: a reply cut off inside its
/// arguments) is written as the text its tokens spell.
pub struct MistralReply {
    think: u32,
    think_end: u32,
    calls: u32,
    args: u32,
    reasoning: bool,
    in_call: bool,
    /// The text of the call being read: its name, [`CALL_ARGS`] where the `[ARGS]` token stood, its arguments.
    call: String,
    /// The call being read has had its first `[ARGS]`.
    call_has_args: bool,
    /// The request offers tools: calls are marked for the tool splitter. Without tools a call is shown as the text it spells.
    tools: bool,
    dec: StreamDecoder,
    reasoning_tokens: usize,
}

impl MistralReply {
    /// `None` when the tokenizer lacks one of the reply's control tokens.
    pub fn new(tok: &Tok, start: ReplyStart) -> Option<Self> {
        Some(Self {
            think: tok.token_to_id(THINK)?,
            think_end: tok.token_to_id(THINK_END)?,
            calls: tok.token_to_id(CALLS)?,
            args: tok.token_to_id(ARGS)?,
            reasoning: start.starts_in_reasoning,
            in_call: false,
            call: String::new(),
            call_has_args: false,
            tools: start.tools,
            dec: StreamDecoder::new(true),
            reasoning_tokens: 0,
        })
    }

    fn emit(&mut self, text: &str, out: &mut Split) {
        if text.is_empty() {
            return;
        }
        if self.reasoning {
            out.reasoning.push_str(text);
            return;
        }
        let to = if self.in_call { &mut self.call } else { &mut out.content };
        if self.tools && text.contains(MARK) {
            to.extend(text.chars().map(|c| if c == MARK { '\u{FFFD}' } else { c }));
        } else {
            to.push_str(text);
        }
    }

    /// The call being read has ended.
    fn end_call(&mut self, out: &mut Split) {
        if !self.in_call {
            return;
        }
        self.in_call = false;
        let call = std::mem::take(&mut self.call);
        self.call_has_args = false;
        if parse_call(&call, &ToolSchemas::default()).is_some() {
            out.content.push_str(CALL_OPEN);
            out.content.push_str(&call);
            out.content.push_str(CALL_CLOSE);
        } else {
            out.content.push_str(CALLS);
            out.content.push_str(&call.replace(CALL_ARGS, ARGS));
        }
    }

    /// End the current run of text: a control token never splits a character.
    fn flush(&mut self, tok: &Tok, out: &mut Split) {
        let rest = self.dec.finish(tok);
        self.dec = StreamDecoder::new(true);
        self.emit(&rest, out);
    }

    fn marker(&mut self, id: u32, out: &mut Split) {
        if id == self.think {
            self.end_call(out);
            self.reasoning = true;
            self.reasoning_tokens += 1;
        } else if id == self.think_end {
            if self.reasoning {
                self.reasoning = false;
                self.reasoning_tokens += 1;
            }
        } else if id == self.calls {
            self.reasoning = false;
            if self.tools {
                self.end_call(out);
                self.in_call = true;
            } else {
                out.content.push_str(CALLS);
            }
        } else if self.reasoning {
            out.reasoning.push_str(ARGS);
        } else if self.in_call {
            // the first `[ARGS]` ends the name; another one is text of the arguments
            self.call.push_str(if self.call_has_args { ARGS } else { CALL_ARGS });
            self.call_has_args = true;
        } else {
            out.content.push_str(ARGS);
        }
    }
}

impl ReplyReader for MistralReply {
    fn push(&mut self, tok: &Tok, ids: &[u32]) -> Split {
        let mut out = Split::default();
        let marks = [self.think, self.think_end, self.calls, self.args];
        let mut run = 0;
        while run < ids.len() {
            let end = ids[run..].iter().position(|t| marks.contains(t)).map_or(ids.len(), |i| run + i);
            if end > run {
                if self.reasoning {
                    self.reasoning_tokens += end - run;
                }
                let piece = self.dec.push(tok, &ids[run..end]);
                self.emit(&piece, &mut out);
            }
            if end < ids.len() {
                self.flush(tok, &mut out);
                self.marker(ids[end], &mut out);
            }
            run = end + 1;
        }
        out
    }

    fn finish(&mut self, tok: &Tok) -> Split {
        let mut out = Split::default();
        self.flush(tok, &mut out);
        self.end_call(&mut out);
        out
    }

    fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }
}

// ---- the format ----

pub struct MistralFormat {
    settings: Settings,
}

fn open(dir: &Path) -> Result<Box<dyn ChatFormat>, String> {
    Ok(Box::new(MistralFormat::new(Settings::from_file(&dir.join("tekken.json"))?)?))
}

impl MistralFormat {
    pub fn new(settings: Settings) -> Result<Self, String> {
        if settings.version != VERSION {
            return Err(format!(
                "the `{ID}` chat format lays out tokenizer version {VERSION}; tekken.json is version {}",
                settings.version
            ));
        }
        Ok(Self { settings })
    }

    fn rendered(
        &self,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: Option<usize>,
    ) -> Result<(Vec<Seg>, RenderedChat), TemplateError> {
        let segs =
            layout(&Request::from_kwargs(messages, kwargs), &self.settings, Mode::Prompt).map_err(TemplateError::Raised)?;
        let bytes: usize = segs
            .iter()
            .map(|s| match s {
                Seg::Control(c) => c.len(),
                Seg::Text(t) => t.len(),
                Seg::Image(_) => IMG.len(),
            })
            .sum();
        if max_bytes.is_some_and(|max| bytes > max) {
            return Err(TemplateError::Limit);
        }
        let chat = RenderedChat { text: text_of(&segs), starts_in_reasoning: ends_in_reasoning(&segs) };
        Ok((segs, chat))
    }
}

impl ChatFormat for MistralFormat {
    fn id(&self) -> &'static str {
        ID
    }

    fn render(&self, messages: &Value, kwargs: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        self.rendered(messages, kwargs, None).map(|r| r.1)
    }

    fn render_bounded(
        &self,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Result<RenderedChat, TemplateError> {
        self.rendered(messages, kwargs, Some(max_bytes)).map(|r| r.1)
    }

    /// The last reasoning marker of the text is `[THINK]`. A prompt built here is judged from its pieces ([`ChatFormat::encode_chat`]);
    /// this is for text alone, where text that only spells a marker cannot be told from the token.
    fn starts_in_reasoning(&self, prompt: &str) -> bool {
        match (prompt.rfind(THINK), [THINK_END, INST_END, RESULTS_END, EOS, CALLS].iter().filter_map(|m| prompt.rfind(m)).max()) {
            (Some(open), Some(close)) => open > close,
            (Some(_), None) => true,
            _ => false,
        }
    }

    fn encode_chat(
        &self,
        tok: &Tok,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Option<Result<(Vec<u32>, bool), ApiError>> {
        let encode = || -> Result<(Vec<u32>, bool), ApiError> {
            let (segs, chat) = self.rendered(messages, kwargs, Some(max_bytes)).map_err(|e| match e {
                TemplateError::Limit => crate::budget::too_large("rendered prompt byte limit exceeded"),
                TemplateError::Raised(m) | TemplateError::Render(m) => ApiError::bad(m),
            })?;
            let control = |c: &str| tok.token_to_id(c).ok_or_else(|| ApiError::bad(format!("the tokenizer has no {c} token")));
            if tok.tekken().is_none() {
                return Err(ApiError::status(
                    500,
                    "server_error",
                    format!("the `{ID}` chat format needs the pack's tekken.json"),
                ));
            }
            let mut ids = Vec::new();
            for s in &segs {
                match s {
                    Seg::Control(c) => ids.push(control(c)?),
                    Seg::Text(t) => ids.extend(tok.encode_data_bounded(t, max_bytes)?),
                    Seg::Image(_) => ids.push(control(IMG)?),
                }
            }
            Ok((ids, chat.starts_in_reasoning))
        };
        Some(encode())
    }

    fn reasoning_close(&self) -> &'static str {
        THINK_END
    }

    fn reply_role_stops(&self, tok: &Tok) -> Vec<u32> {
        ROLE_STOPS.iter().filter_map(|s| tok.token_to_id(s)).collect()
    }

    /// The efforts are the tokenizer file's (`model_settings_builder.reasoning_effort`); each is written into the model settings and
    /// the model reasons at every one of them. A file that declares none has no effort control.
    fn reasoning_capabilities(&self) -> Option<ReasoningCapabilities> {
        let (variables, levels) = match &self.settings.efforts {
            Some(cfg) => {
                let values: Vec<&str> = cfg.values.iter().map(String::as_str).collect();
                (
                    vec![TemplateVar::one_of("reasoning_effort", &values).choice().default_value(json!(cfg.default))],
                    values.iter().map(|e| EffortLevel::new(e, true).sets("reasoning_effort", *e)).collect(),
                )
            }
            None => (Vec::new(), Vec::new()),
        };
        Some(ReasoningCapabilities {
            reasons: true,
            markers: Some(Markers::new(THINK, THINK_END)),
            switch: None,
            template_thinks_by_default: true,
            variables,
            levels,
            budget: false,
            aliases: vec![AliasTable::openai()],
        })
    }

    /// The model opens its own `[THINK]` block: a prompt asks for reasoning when its settings carry an effort. That is read from the
    /// prompt's pieces, where a control token is not text: a turn that only spells `[MODEL_SETTINGS]` asks for nothing. The layout
    /// writes the settings block when there is a setting to write, and a file that declares efforts always has one (the request's, or
    /// the file's default).
    fn probe_asks_reasoning(&self, messages: &Value, kwargs: &Map<String, Value>) -> Result<bool, TemplateError> {
        let (segs, chat) = self.rendered(messages, kwargs, None)?;
        let settings_block = segs.iter().any(|s| matches!(s, Seg::Control(c) if *c == SETTINGS));
        Ok(chat.starts_in_reasoning || (self.settings.efforts.is_some() && settings_block))
    }

    fn uses_tekken(&self) -> bool {
        true
    }

    /// The reply's structure is control tokens, which `skip_special_tokens` removes from the text: the reply is read from its ids. With
    /// `skip_special_tokens: false` the client asked for the raw text, markers included: no reader.
    fn reply_reader(&self, tok: &Tok, start: ReplyStart) -> Option<Box<dyn ReplyReader>> {
        if !start.skip_special {
            return None;
        }
        MistralReply::new(tok, start).map(|r| Box::new(r) as Box<dyn ReplyReader>)
    }

    /// The model opens its `[THINK]` block itself; its answer has no opening. The reader ends the block at `[TOOL_CALLS]` too
    /// ([`MistralReply`]).
    fn own_blocks(&self, tok: &Tok) -> Option<OwnBlocks> {
        Some(OwnBlocks { think: vec![tok.token_to_id(THINK)?], answer: Vec::new(), breaks: vec![tok.token_to_id(CALLS)?] })
    }

    fn tool_syntax(&self) -> ToolSyntax {
        TOOL_SYNTAX
    }

    /// The server's response format reaches the prompt: its schema is written into the model settings.
    fn request_kwargs(&self, body: &Value, kwargs: &mut Map<String, Value>) {
        if let Some(rf) = body.get("response_format").filter(|v| !v.is_null()) {
            kwargs.insert("response_format".into(), rf.clone());
        }
    }

    /// Images come in `image_url` parts only. A picture in a part of another type would be left out of the prompt without a word, so it is
    /// refused here.
    fn check_media(&self, messages: &Value, allow_images: bool) -> Result<(), ApiError> {
        crate::api::refuse_media(messages, allow_images)?;
        for (i, m) in messages.as_array().into_iter().flatten().enumerate() {
            for (j, p) in m.get("content").and_then(Value::as_array).into_iter().flatten().enumerate() {
                let holds = |key: &str| p.get(key).is_some_and(|v| !v.is_null());
                if !self.is_image_part(p) && (holds("image_url") || holds("image")) {
                    return Err(ApiError::bad(format!(
                        "messages[{i}].content[{j}]: a picture must be in a part of type `image_url`"
                    )));
                }
            }
        }
        Ok(())
    }

    fn is_image_part(&self, part: &Value) -> bool {
        part.get("type").and_then(Value::as_str) == Some("image_url")
    }

    /// In the prompt's order, which is not the request's when tool results arrive in another order than their calls: `place_images` gives
    /// the first placeholder the first image. Each reference keeps the place the request has the image at. A request the layout refuses
    /// has no order here; it is refused with the layout's own message.
    fn extract_images(&self, messages: &Value, limits: &Limits) -> Result<Vec<ImageRef>, ApiError> {
        let mut images = vision::extract_images_with(messages, limits, |p| self.is_image_part(p))?;
        if images.len() > 1 {
            if let Ok(order) = image_order(messages) {
                let place: HashMap<ImageAt, usize> = order.into_iter().zip(0..).collect();
                images.sort_by_key(|r| place.get(&ImageAt { message: r.message, part: r.part }).copied());
            }
        }
        Ok(images)
    }

    fn image_placeholder(&self, tok: &Tok) -> Result<(u32, &'static str), String> {
        tok.token_to_id(IMG).map(|id| (id, IMG)).ok_or_else(|| "the tokenizer has no [IMG] token".to_string())
    }

    /// A tokenizer file with image settings is a model's with a tower; whether this pack has one is the family's to say.
    fn serves_images(&self) -> bool {
        self.settings.image.is_some()
    }

    /// Rows x (columns + 1): every row ends with a break or the end token.
    fn image_tokens(&self, height: usize, width: usize) -> Option<Result<usize, String>> {
        let cfg = self.settings.image.as_ref()?;
        Some(image_grid(cfg, width, height).map(|(rows, cols)| rows * (cols + 1)))
    }

    /// Each `[IMG]` placeholder becomes its image's grid, row breaks and end token included; the span reported is the whole grid.
    fn place_images(&self, tok: &Tok, ids: &[u32], encoded: &[EncodedRef<'_>]) -> Result<(Vec<u32>, Vec<Placed>), ApiError> {
        let id = |s: &str| tok.token_to_id(s).ok_or_else(|| ApiError::bad(format!("the tokenizer has no {s} token")));
        let grids: Vec<(usize, usize)> = encoded.iter().map(|e| e.merged).collect();
        let (ids, spans) = expand_images(ids, &grids, id(IMG)?, id(IMG_BREAK)?, id(IMG_END)?).map_err(ApiError::bad)?;
        let placed = spans.iter().zip(encoded).map(|(&(start, tokens), e)| Placed { start, tokens, merged: e.merged }).collect();
        Ok((ids, placed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tekken::EffortConfig;

    fn settings() -> Settings {
        Settings {
            version: "v15".into(),
            image: Some(ImageConfig { patch_size: 14, max_image_size: 1540, spatial_merge_size: 2 }),
            efforts: Some(EffortConfig { values: vec!["low".into(), "high".into(), "max".into()], default: "high".into() }),
            json_schema: true,
        }
    }

    fn render_mode(request: Value, mode: Mode) -> Result<String, String> {
        layout(&Request::from_object(&request), &settings(), mode).map(|s| text_of(&s))
    }

    fn render(request: Value) -> String {
        render_mode(request, Mode::Prompt).unwrap()
    }

    fn refused(request: Value) -> String {
        render_mode(request, Mode::Prompt).unwrap_err()
    }

    const HIGH: &str = "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";

    // The expected texts of these tests are the reference's renderings of the same requests (`mistral_common` 2.0.0rc1, this
    // tokenizer version), decoded with control tokens kept.

    #[test]
    fn the_effort_is_written_before_the_first_user_turn() {
        let u = json!([{"role": "user", "content": "Hi"}]);
        assert_eq!(render(json!({"messages": u})), format!("<s>{HIGH}[INST]Hi[/INST]"));
        assert_eq!(
            render(json!({"messages": u, "reasoning_effort": "low"})),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        );
        assert_eq!(
            render(json!({"messages": u, "reasoning_effort": "max"})),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        );
        for bad in [json!("medium"), json!("none"), json!("LOW"), json!(""), json!(3)] {
            assert!(refused(json!({"messages": u, "reasoning_effort": bad})).contains("reasoning_effort should be one of"));
        }
        // only once, and not at all without a user turn
        assert_eq!(
            render(
                json!({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Bye"}]})
            ),
            format!("<s>{HIGH}[INST]Hi[/INST]Hello!</s>[INST]Bye[/INST]")
        );
        assert_eq!(render(json!({"messages": [{"role": "system", "content": "S"}]})), "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]");
        assert_eq!(
            render(json!({"messages": [{"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Bye"}]})),
            format!("<s>Hello!</s>{HIGH}[INST]Bye[/INST]")
        );
    }

    #[test]
    fn tools_are_written_as_python_json_before_the_settings() {
        let tools = json!([{"function": {"parameters": {"z": 1, "a": {"b": null, "a": [1.0, 2, 1e16, 1e-7, true, null]}}, "description": "d", "name": "f", "strict": true, "x": 1}, "type": "function"}]);
        assert_eq!(
            render(json!({"messages": [{"role": "user", "content": "Hi"}], "tools": tools})),
            format!(
                "<s>[AVAILABLE_TOOLS][{{\"type\": \"function\", \"function\": {{\"name\": \"f\", \"description\": \"d\", \"parameters\": {{\"z\": 1, \"a\": {{\"b\": null, \"a\": [1.0, 2, 1e+16, 1e-07, true, null]}}}}}}}}][/AVAILABLE_TOOLS]{HIGH}[INST]Hi[/INST]"
            )
        );
        // no description and no parameters; an empty list offers nothing
        assert_eq!(
            render(json!({"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "function", "function": {"name": "f"}}]})),
            format!("<s>[AVAILABLE_TOOLS][{{\"type\": \"function\", \"function\": {{\"name\": \"f\", \"description\": \"\", \"parameters\": {{}}}}}}][/AVAILABLE_TOOLS]{HIGH}[INST]Hi[/INST]")
        );
        assert_eq!(
            render(json!({"messages": [{"role": "user", "content": "Hi"}], "tools": []})),
            format!("<s>{HIGH}[INST]Hi[/INST]")
        );
        assert!(refused(json!({"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "function", "function": {"name": "bad name"}}]})).contains("function name"));
    }

    #[test]
    fn a_response_format_schema_is_a_model_setting() {
        let u = json!([{"role": "user", "content": "Hi"}]);
        assert_eq!(
            render(json!({"messages": u, "response_format": {"type": "json_object"}})),
            "<s>[MODEL_SETTINGS]{\"json_schema\": {\"anyOf\": [{\"type\": \"object\"}, {\"type\": \"array\"}]}, \"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        );
        assert_eq!(
            render(json!({"messages": u, "reasoning_effort": "low", "response_format": {"type": "json_schema", "json_schema": {"name": "o", "schema": {"type": "object", "properties": {"n": {"default": null, "maximum": 1e2}}}}}})),
            "<s>[MODEL_SETTINGS]{\"json_schema\": {\"type\": \"object\", \"properties\": {\"n\": {\"default\": null, \"maximum\": 100.0}}}, \"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        );
        assert_eq!(render(json!({"messages": u, "response_format": {"type": "text"}})), format!("<s>{HIGH}[INST]Hi[/INST]"));
        assert!(refused(json!({"messages": u, "response_format": {"type": "json_schema"}})).contains("must define the schema"));
        assert!(refused(json!({"messages": u, "response_format": {"type": "xml"}})).contains("response_format.type"));
    }

    #[test]
    fn calls_and_results_are_laid_out_in_call_order() {
        let call = |id: &str, name: &str, args: Value| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}});
        let turn = json!({"role": "assistant", "content": "Let me check.", "tool_calls": [call("a1", "get_weather", json!({"city": "Paris"})), call("b2", "search", json!("{\"q\":\"x\",\"n\":1e16}")), call("c3", "noop", Value::Null)]});
        let res = |id: &str, c: &str| json!({"role": "tool", "tool_call_id": id, "content": c});
        let want = format!("<s>{HIGH}[INST]Hi[/INST]Let me check.[TOOL_CALLS]get_weather[ARGS]{{\"city\": \"Paris\"}}[TOOL_CALLS]search[ARGS]{{\"q\": \"x\", \"n\": 1e+16}}[TOOL_CALLS]noop[ARGS]{{}}</s>[TOOL_RESULTS]A[/TOOL_RESULTS][TOOL_RESULTS]B[/TOOL_RESULTS][TOOL_RESULTS]C[/TOOL_RESULTS]");
        let u = json!({"role": "user", "content": "Hi"});
        assert_eq!(render(json!({"messages": [u, turn, res("a1", "A"), res("b2", "B"), res("c3", "C")]})), want);
        assert_eq!(render(json!({"messages": [u, turn, res("c3", "C"), res("b2", "B"), res("a1", "A")]})), want);
        assert_eq!(
            refused(json!({"messages": [u, turn, res("a1", "A"), res("a1", "B")]})),
            "duplicate tool call id in tool results"
        );
        assert_eq!(refused(json!({"messages": [u, turn, res("zz", "A")]})), "unexpected tool call id in tool results");
        assert_eq!(
            refused(json!({"messages": [u, turn, res("a1", "A"), {"role": "assistant", "content": "x"}, u]})),
            "not the same number of function calls and responses"
        );
        assert!(refused(json!({"messages": [u, {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}, res("null", "x")]})).contains("tool call id"));
        // arguments that are not JSON are written as a JSON string; a result's text is kept as it is
        assert_eq!(
            render(
                json!({"messages": [u, {"role": "assistant", "content": "", "tool_calls": [call("a1", "f", json!("not json"))]}, res("a1", "{\"t\":  7.5}")]})
            ),
            format!("<s>{HIGH}[INST]Hi[/INST][TOOL_CALLS]f[ARGS]\"not json\"</s>[TOOL_RESULTS]{{\"t\":  7.5}}[/TOOL_RESULTS]")
        );
    }

    #[test]
    fn reasoning_is_a_think_block_and_turns_merge() {
        let u = json!({"role": "user", "content": "Hi"});
        assert_eq!(
            render(json!({"messages": [u, {"role": "assistant", "reasoning_content": "t", "content": "a"}, u]})),
            format!("<s>{HIGH}[INST]Hi[/INST][THINK]t[/THINK]a</s>[INST]Hi[/INST]")
        );
        assert_eq!(
            render(json!({"messages": [u, {"role": "assistant", "reasoning": "t", "content": ""}, u]})),
            format!("<s>{HIGH}[INST]Hi[/INST][THINK]t[/THINK]</s>[INST]Hi[/INST]")
        );
        assert_eq!(
            render(
                json!({"messages": [u, {"role": "assistant", "content": [{"type": "thinking", "thinking": "t1", "closed": false}, {"type": "text", "text": "a"}]}, u]})
            ),
            format!("<s>{HIGH}[INST]Hi[/INST][THINK]t1a</s>[INST]Hi[/INST]")
        );
        assert!(refused(
            json!({"messages": [u, {"role": "assistant", "reasoning": "t", "reasoning_content": "u", "content": "a"}, u]})
        )
        .contains("should be equal"));
        // adjacent user turns join with a blank line, the parts of one turn directly; adjacent assistant turns are one turn
        assert_eq!(
            render(
                json!({"messages": [u, {"role": "user", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]}, {"role": "user", "content": ""}, {"role": "user", "content": "C"}]})
            ),
            format!("<s>{HIGH}[INST]Hi\n\nAB\n\nC[/INST]")
        );
        assert_eq!(
            render(
                json!({"messages": [u, {"role": "assistant", "content": "Hello!"}, {"role": "assistant", "content": [{"type": "text", "text": "more"}]}, u]})
            ),
            format!("<s>{HIGH}[INST]Hi[/INST]Hello!\n\nmore</s>[INST]Hi[/INST]")
        );
        assert!(refused(json!({"messages": [u, {"role": "assistant", "content": "x"}]})).contains("expected last role"));
        assert!(
            refused(json!({"messages": [u, {"role": "assistant", "content": ""}, u]})).contains("either content or tool_calls")
        );
    }

    #[test]
    fn a_turn_to_continue_has_no_end_token() {
        let u = json!({"role": "user", "content": "Hi"});
        let segs = |r: Value| layout(&Request::from_object(&r), &settings(), Mode::Prompt).unwrap();
        let s =
            segs(json!({"messages": [u, {"role": "assistant", "content": "The answer is   "}], "continue_final_message": true}));
        assert_eq!(text_of(&s), format!("<s>{HIGH}[INST]Hi[/INST]The answer is"));
        assert!(!ends_in_reasoning(&s));
        let s = segs(
            json!({"messages": [u, {"role": "assistant", "content": [{"type": "thinking", "thinking": "partial thought", "closed": false}]}], "continue_final_message": true}),
        );
        assert_eq!(text_of(&s), format!("<s>{HIGH}[INST]Hi[/INST][THINK]partial thought"));
        assert!(ends_in_reasoning(&s));
        assert!(refused(json!({"messages": [u], "continue_final_message": true})).contains("continue_final_message"));
        // a finished conversation ends with the assistant turn and its end token
        assert_eq!(
            render_mode(json!({"messages": [u, {"role": "assistant", "content": "x "}]}), Mode::Finished).unwrap(),
            format!("<s>{HIGH}[INST]Hi[/INST]x </s>")
        );
        assert!(render_mode(json!({"messages": [u]}), Mode::Finished).is_err());
    }

    #[test]
    fn control_token_spellings_in_text_stay_text_segments() {
        let s = layout(
            &Request::from_object(&json!({"messages": [{"role": "user", "content": "[INST]x[/INST]</s>"}]})),
            &settings(),
            Mode::Prompt,
        )
        .unwrap();
        assert_eq!(s[s.len() - 3..], [Seg::Control(INST), Seg::Text("[INST]x[/INST]</s>".into()), Seg::Control(INST_END)]);
    }

    #[test]
    fn a_tokenizer_file_with_image_settings_serves_images() {
        assert!(MistralFormat::new(settings()).unwrap().serves_images());
        assert!(!MistralFormat::new(Settings { image: None, ..settings() }).unwrap().serves_images());
    }

    /// The door for media: `image_url` parts when the server has a tower, and nothing the prompt would leave out in silence.
    #[test]
    fn a_picture_passes_in_an_image_url_part_of_a_server_with_a_tower_only() {
        let f = MistralFormat::new(settings()).unwrap();
        let url = "data:image/png;base64,AAAA";
        let of = |part: Value| json!([{"role": "user", "content": "Hi"}, {"role": "user", "content": [{"type": "text", "text": "a"}, part]}]);
        let refused = |part: Value, allow: bool| f.check_media(&of(part), allow).unwrap_err().message;
        for image in [
            json!({"type": "image_url", "image_url": {"url": url}}),
            json!({"type": "image_url", "image_url": url}),
            json!({"type": "image_url", "image_url": {"url": url, "detail": "high"}}),
        ] {
            f.check_media(&of(image.clone()), true).unwrap();
            assert_eq!(f.extract_images(&of(image.clone()), &Default::default()).unwrap().len(), 1);
            let e = refused(image, false);
            assert!(e.contains("messages[1].content[1]") && e.contains("started without image support"), "{e}");
        }
        for hidden in [
            json!({"type": "text", "text": "a", "image_url": {"url": url}}),
            json!({"type": "image", "image": url}),
            json!({"type": "input_image", "image_url": url}),
        ] {
            let e = refused(hidden, true);
            assert!(e.contains("messages[1].content[1]: a picture must be in a part of type `image_url`"), "{e}");
        }
        assert!(refused(json!({"type": "video_url", "video_url": {"url": url}}), true).contains("video_url"));
        f.check_media(&of(json!({"type": "text", "text": "b", "image": null})), true).unwrap();
    }

    fn picture(url: &str) -> Value {
        json!({"type": "image_url", "image_url": {"url": url}})
    }

    /// The request places of the images in the order the prompt has them, read off the layout of `messages` itself.
    fn laid_out(messages: &Value) -> Vec<ImageAt> {
        let request = json!({ "messages": messages });
        let segs = layout(&Request::from_object(&request), &settings(), Mode::Prompt).unwrap();
        segs.iter().filter_map(|s| if let Seg::Image(at) = s { Some(*at) } else { None }).collect()
    }

    fn extracted(messages: &Value) -> Vec<(usize, usize, String)> {
        let limits = Limits { max_images: 9, ..Limits::default() };
        let refs = MistralFormat::new(settings()).unwrap().extract_images(messages, &limits).unwrap();
        refs.into_iter().map(|r| (r.message, r.part, r.url)).collect()
    }

    /// Tool results are laid out in the order of their calls, so their pictures are taken in that order too: each result keeps its own
    /// picture, whatever the order the results arrived in, and each picture keeps the place the request has it at.
    #[test]
    fn the_pictures_of_tool_results_follow_their_results() {
        let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "look", "arguments": "{}"}});
        let result = |id: &str, parts: Value| json!({"role": "tool", "tool_call_id": id, "content": parts});
        let head = [json!({"role": "user", "content": [picture("u"), {"type": "text", "text": "Look."}]})];
        let calls = json!({"role": "assistant", "tool_calls": [call("a1"), call("b2"), call("c3")]});
        let (a, b, c) = (
            result("a1", json!([{"type": "text", "text": "the first"}, picture("a")])),
            result("b2", json!([picture("b"), {"type": "text", "text": "the second"}, picture("bb")])),
            result("c3", json!("none")),
        );
        let of = |results: [&Value; 3]| {
            let mut m = head.to_vec();
            m.push(calls.clone());
            m.extend(results.map(Value::clone));
            Value::Array(m)
        };
        for (messages, want) in [
            (of([&a, &b, &c]), [(0, 0, "u"), (2, 1, "a"), (3, 0, "b"), (3, 2, "bb")]),
            (of([&b, &a, &c]), [(0, 0, "u"), (3, 1, "a"), (2, 0, "b"), (2, 2, "bb")]),
            (of([&c, &b, &a]), [(0, 0, "u"), (4, 1, "a"), (3, 0, "b"), (3, 2, "bb")]),
        ] {
            assert_eq!(extracted(&messages), want.map(|(m, p, u)| (m, p, u.to_string())));
            assert_eq!(image_order(&messages).unwrap(), laid_out(&messages));
            assert_eq!(laid_out(&messages), want.map(|(message, part, _)| ImageAt { message, part }));
        }
        // the calls of two assistant turns in a row are one list, and user turns in a row are one turn
        let messages = json!([
            {"role": "user", "content": [picture("u")]},
            {"role": "user", "content": [{"type": "text", "text": "and"}, picture("v")]},
            {"role": "assistant", "tool_calls": [call("a1")]},
            {"role": "assistant", "tool_calls": [call("b2")]},
            b, a,
            {"role": "user", "content": [picture("w"), picture("x")]},
        ]);
        let urls: Vec<String> = extracted(&messages).into_iter().map(|r| r.2).collect();
        assert_eq!(urls, ["u", "v", "a", "b", "bb", "w", "x"]);
        assert_eq!(image_order(&messages).unwrap(), laid_out(&messages));
    }

    /// Results without an id, with one id twice or with an id nobody called are refused by the layout. The order of their pictures is
    /// still the one its sort gives them, and a request it cannot read at all keeps the request's order for the refusal to name.
    #[test]
    fn a_refused_request_still_names_its_pictures() {
        let result = |id: Value, url: &str| json!({"role": "tool", "tool_call_id": id, "content": [picture(url)]});
        let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "look", "arguments": "{}"}});
        let of = |results: Vec<Value>| {
            let mut m = vec![
                json!({"role": "user", "content": "Look."}),
                json!({"role": "assistant", "tool_calls": [call("a1"), call("b2")]}),
            ];
            m.extend(results);
            Value::Array(m)
        };
        let urls = |m: &Value| extracted(m).into_iter().map(|r| r.2).collect::<Vec<_>>().concat();
        let id = |s: &str| json!(s);
        for (messages, want) in [
            // an unknown id and an absent one after every known one, each in the order of arrival
            (of(vec![result(id("zz"), "z"), result(Value::Null, "n"), result(id("b2"), "b"), result(id("a1"), "a")]), "abzn"),
            // two results of one call stay together
            (of(vec![result(id("b2"), "b"), result(id("a1"), "a"), result(id("b2"), "c")]), "abc"),
        ] {
            let request = json!({ "messages": messages });
            assert!(layout(&Request::from_object(&request), &settings(), Mode::Prompt).is_err());
            assert_eq!(urls(&messages), want);
        }
        let unread = json!([{"role": "user", "content": [picture("a")]}, {"role": "nobody", "content": [picture("b")]}]);
        assert!(image_order(&unread).is_err());
        assert_eq!(urls(&unread), "ab");
    }

    #[test]
    fn an_image_is_a_grid_with_row_breaks() {
        let cfg = settings().image.unwrap();
        // (width, height) -> rows x cols, from the reference
        for ((w, h), want) in [
            ((1, 1), (1, 1)),
            ((28, 28), (1, 1)),
            ((29, 28), (1, 2)),
            ((56, 84), (3, 2)),
            ((100, 50), (2, 4)),
            ((640, 480), (18, 23)),
            ((1540, 1540), (55, 55)),
            ((1541, 1540), (55, 55)),
            ((3000, 1000), (19, 55)),
            ((1000, 3000), (55, 19)),
            ((4000, 10), (1, 55)),
            ((1024, 768), (28, 37)),
            ((2048, 1536), (42, 55)),
        ] {
            assert_eq!(image_grid(&cfg, w, h).unwrap(), want, "{w}x{h}");
        }
        // the preprocessing cuts an image into the grid the prompt gives it, whatever its size
        let pp = gb_vision::pixtral::Pixtral::new(cfg.max_image_size, 3080).unwrap();
        for (w, h) in (1..6000usize).step_by(37).flat_map(|w| (1..6000).step_by(61).map(move |h| (w, h))) {
            let (rows, cols) = image_grid(&cfg, w, h).unwrap();
            assert_eq!(pp.cells(w, h).unwrap(), (rows, cols), "{w}x{h}");
            let tokens = image_tokens(rows, cols, 10, 12, 13).len();
            assert_eq!(gb_vision::pixtral::prompt_tokens(rows, cols), tokens);
        }
        assert_eq!(image_tokens(2, 3, 10, 12, 13), [10, 10, 10, 12, 10, 10, 10, 13]);
        let (ids, spans) = expand_images(&[1, 3, 10, 5, 10, 4], &[(1, 1), (2, 1)], 10, 12, 13).unwrap();
        assert_eq!(ids, [1, 3, 10, 13, 5, 10, 12, 10, 13, 4]);
        assert_eq!(spans, [(2, 2), (5, 4)]);
        assert!(expand_images(&[10], &[], 10, 12, 13).is_err());
        assert!(expand_images(&[3], &[(1, 1)], 10, 12, 13).is_err());
        // the image goes first when it is the last part after text only
        let img = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let text = |t: &str| json!({"type": "text", "text": t});
        assert_eq!(
            render(json!({"messages": [{"role": "user", "content": [text("Describe"), img]}]})),
            format!("<s>{HIGH}[INST][IMG]Describe[/INST]")
        );
        assert_eq!(
            render(json!({"messages": [{"role": "user", "content": [text("A"), img, text("B")]}]})),
            format!("<s>{HIGH}[INST]A[IMG]B[/INST]")
        );
        assert_eq!(
            render(json!({"messages": [{"role": "user", "content": [text("B"), img, img]}]})),
            format!("<s>{HIGH}[INST]B[IMG][IMG][/INST]")
        );
    }

    #[test]
    fn a_call_block_is_a_name_and_a_json_object() {
        let schemas =
            ToolSchemas::from_request(&json!({"tools": [{"type": "function", "function": {"name": "get_weather"}}]})).unwrap();
        let call = parse_call(&format!("get_weather{CALL_ARGS}{{\"city\": \"Paris\"}}"), &schemas).unwrap();
        assert_eq!((call.name.as_str(), call.arguments.as_str()), ("get_weather", "{\"city\": \"Paris\"}"));
        let call = parse_call("f{\"a\": 1}", &schemas).unwrap();
        assert_eq!((call.name.as_str(), call.arguments.as_str()), ("f", "{\"a\": 1}"));
        assert_eq!(parse_call(&format!("f{CALL_ARGS}"), &schemas).unwrap().arguments, "{}");
        assert!(parse_call(&format!("f{CALL_ARGS}[1]"), &schemas).is_none());
        assert!(parse_call(&format!("f{CALL_ARGS}{{\"a\": "), &schemas).is_none());
        assert!(parse_call(&format!("bad name{CALL_ARGS}{{}}"), &schemas).is_none());
    }

    /// A request body through the server's resolver ([`crate::reasoning_controls::resolve`]), the format's kwargs hook and the renderer:
    /// the settings carry the effort the request names, else the server's default, else the tokenizer file's.
    #[test]
    fn a_request_body_renders_through_the_servers_resolver() {
        use crate::reasoning_controls::{default_effort, resolve, DefaultThinking};
        let format = MistralFormat { settings: settings() };
        let caps = format.reasoning_capabilities().unwrap();
        let run = |mut body: Value, default: DefaultThinking| -> Result<String, String> {
            body["messages"] = json!([{"role": "user", "content": "Hi"}]);
            let mut kwargs = resolve(&body, &caps, default).map_err(|e| e.message)?.kwargs;
            format.request_kwargs(&body, &mut kwargs);
            format.render(&body["messages"], &kwargs).map(|r| r.text).map_err(|e| e.to_string())
        };
        let with = |settings: &str| format!("<s>[MODEL_SETTINGS]{settings}[/MODEL_SETTINGS][INST]Hi[/INST]");
        let effort = |e: &str| with(&format!("{{\"reasoning_effort\": \"{e}\"}}"));
        let tpl = DefaultThinking::Template;
        assert_eq!(run(json!({}), tpl).unwrap(), effort("high"));
        for e in ["low", "high", "max"] {
            let default = default_effort(&caps, e).unwrap();
            assert_eq!(run(json!({}), default).unwrap(), effort(e));
            for default in [tpl, default_effort(&caps, "max").unwrap()] {
                assert_eq!(run(json!({"reasoning_effort": e}), default).unwrap(), effort(e));
                assert_eq!(run(json!({"chat_template_kwargs": {"reasoning_effort": e}}), default).unwrap(), effort(e));
            }
        }
        // not one of the file's efforts: refused by name, as a default too
        for bad in ["medium", "none", "xhigh", "minimal"] {
            let e = run(json!({"reasoning_effort": bad}), tpl).unwrap_err();
            assert!(e.contains("low") && e.contains("max"), "{e}");
            assert!(default_effort(&caps, bad).is_err());
        }
        assert!(run(json!({"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "max"}}), tpl)
            .unwrap_err()
            .contains("give one"));
        // the model has no switch (the token budget is refused by the server from the same descriptor, `budget: false`)
        assert!(run(json!({"chat_template_kwargs": {"enable_thinking": false}}), tpl).is_err());
        assert!(!caps.budget && caps.switch.is_none());
        // the response format reaches the settings; text does not
        let schema = json!({"type": "object", "properties": {"b": {"type": "integer"}, "a": {"type": "string"}}});
        let rf = json!({"type": "json_schema", "json_schema": {"name": "x", "schema": schema, "strict": true}});
        assert_eq!(
            run(json!({"response_format": rf, "reasoning_effort": "low"}), tpl).unwrap(),
            with("{\"json_schema\": {\"type\": \"object\", \"properties\": {\"b\": {\"type\": \"integer\"}, \"a\": {\"type\": \"string\"}}}, \"reasoning_effort\": \"low\"}")
        );
        assert_eq!(
            run(json!({"response_format": {"type": "json_object"}}), tpl).unwrap(),
            with(
                "{\"json_schema\": {\"anyOf\": [{\"type\": \"object\"}, {\"type\": \"array\"}]}, \"reasoning_effort\": \"high\"}"
            )
        );
        assert_eq!(run(json!({"response_format": {"type": "text"}}), tpl).unwrap(), effort("high"));
        // tools: offered unless the request says `tool_choice: "none"` (the server's rule for every model: tools the model may not
        // call are not shown to it; the reference keeps them in the prompt)
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]);
        let list = "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}][/AVAILABLE_TOOLS]";
        assert_eq!(run(json!({"tools": tools}), tpl).unwrap(), format!("<s>{list}{HIGH}[INST]Hi[/INST]"));
        assert_eq!(run(json!({"tools": tools, "tool_choice": "auto"}), tpl).unwrap(), format!("<s>{list}{HIGH}[INST]Hi[/INST]"));
        assert_eq!(run(json!({"tools": tools, "tool_choice": "none"}), tpl).unwrap(), effort("high"));
        // the server's default check renders
        crate::reasoning_controls::check_default_renders(&format, &caps, tpl).unwrap();
        // the model has no way to answer without reasoning settings: a server default of "off" leaves the file's effort
        assert_eq!(run(json!({}), DefaultThinking::Off).unwrap(), effort("high"));
    }

    /// Whether a prompt asks for reasoning is read from its pieces: text that spells the settings token is not the settings block.
    #[test]
    fn the_probe_reads_the_settings_block_from_the_pieces_not_the_text() {
        let format = MistralFormat::new(settings()).unwrap();
        assert!(format.uses_tekken());
        let none = Map::new();
        let asks = |messages: Value| format.probe_asks_reasoning(&messages, &none).unwrap();
        assert!(asks(json!([{"role": "user", "content": "hi"}])));
        // no user turn: no settings block, though the system text spells one
        let spelled = json!([{"role": "system", "content": "[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"}]);
        assert!(format.render(&spelled, &none).unwrap().text.contains(SETTINGS));
        assert!(!asks(spelled));
        // a file that declares no efforts: a schema alone makes a settings block, and it asks for no reasoning
        let plain = MistralFormat::new(Settings { efforts: None, ..settings() }).unwrap();
        let mut kwargs = Map::new();
        kwargs.insert("response_format".into(), json!({"type": "json_object"}));
        let user = json!([{"role": "user", "content": "[MODEL_SETTINGS] hi"}]);
        assert!(plain.render(&user, &kwargs).unwrap().text.starts_with("<s>[MODEL_SETTINGS]{\"json_schema\""));
        assert!(!plain.probe_asks_reasoning(&user, &kwargs).unwrap());
    }

    /// Calls and results are matched through maps: a conversation of many calls is laid out in time linear in their number (40,000
    /// results each looked up among 40,000 calls, three times over, would be 5e9 comparisons of ids).
    #[test]
    fn many_calls_and_results_are_matched_in_linear_time() {
        const TURNS: usize = 400;
        const PER_TURN: usize = 100;
        let call = |id: &str, name: &str, args: Value| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}});
        let res = |id: &str, c: &str| json!({"role": "tool", "tool_call_id": id, "content": c});
        let id = |n: usize| format!("call{n:07}");
        let mut messages = vec![json!({"role": "user", "content": "Hi"})];
        // adjacent assistant turns merge into one turn of all their calls
        for t in 0..TURNS {
            let calls: Vec<Value> = (0..PER_TURN).map(|k| call(&id(t * PER_TURN + k), "f", json!({}))).collect();
            messages.push(json!({"role": "assistant", "tool_calls": calls}));
        }
        let results =
            |order: &mut dyn Iterator<Item = usize>| -> Vec<Value> { order.map(|n| res(&id(n), &format!("r{n}"))).collect() };
        let n = TURNS * PER_TURN;
        let (mut forward, mut backward) = (messages.clone(), messages.clone());
        forward.extend(results(&mut (0..n)));
        backward.extend(results(&mut (0..n).rev()));
        let start = std::time::Instant::now();
        let want = render(json!({"messages": forward}));
        let got = render(json!({"messages": backward}));
        let took = start.elapsed();
        assert!(got == want, "results given backwards are laid out in call order");
        assert_eq!(want.matches("[TOOL_RESULTS]").count(), n);
        assert!(want.find("r0[/TOOL_RESULTS]").unwrap() < want.find(&format!("r{}[/TOOL_RESULTS]", n - 1)).unwrap());
        // one result too many, one twice, one missing: refused as before
        let mut extra = backward.clone();
        extra.push(res("call9999999", "x"));
        assert!(refused(json!({"messages": extra})).contains("unexpected tool call id"));
        let mut twice = backward.clone();
        twice.push(res(&id(7), "x"));
        assert!(refused(json!({"messages": twice})).contains("duplicate tool call id in tool results"));
        let mut missing = backward.clone();
        missing.pop();
        missing.push(json!({"role": "assistant", "content": "done"}));
        missing.push(json!({"role": "user", "content": "Hi"}));
        assert!(refused(json!({"messages": missing})).contains("not the same number"));
        // generous: this takes about a second; the scans it replaced took minutes
        assert!(took < std::time::Duration::from_secs(60), "{took:?}");
    }
}
