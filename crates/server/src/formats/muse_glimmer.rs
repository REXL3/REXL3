//! The Muse-Glimmer chat format (`MuseGlimmerForConditionalGeneration`, model types `muse_glimmer`, `muse_glimmer_text`).
//!
//! The protocol, as `chat_template.jinja` writes it:
//!
//! * a leading `<|start|>system<|message|>...<|eot|>` turn, built by the template from its own preamble ("You are an open source large
//!   language model trained by Meta Superintelligence Labs", the knowledge cutoff), the first `system`/`developer` message (the
//!   template's instructions, with "Reasoning effort" renamed "Reasoning strength"), the tool definitions, the reasoning strength
//!   line (`Reasoning strength: {8|32|256|512}.` for `reasoning_effort` `low|medium|high|xhigh`, default `xhigh`) and the valid
//!   recipients list;
//! * turns `<|start|>{role}<|message|>BODY<|eot|>` (`user`, `system`, `developer`, `tool {name}`);
//! * assistant blocks `<|start|>assistant to=self<|message|>{reasoning}<|eom|>` (private reasoning),
//!   `<|start|>assistant to=commentary<|message|>{update}<|eom|>` (a user-visible pre-tool update),
//!   `<|start|>assistant to={function}<|message|><atem:function_calls>...<|eom|>` (one tool call) and
//!   `<|start|>assistant to=user<|message|>{answer}<|eot|>` (the answer that ends the turn). A tool result is
//!   `<|start|>tool {name}<|message|><tool_output name="{name}">\n{result}\n</tool_output><|eot|>`;
//! * a tool call `<atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="KEY">VALUE</atem:parameter>\n...</atem:invoke>\n</atem:function_calls>`,
//!   one call per message; parameter values are written as text (booleans `true`/`false`, `null`, objects and arrays as JSON);
//! * the generation prompt is `<|start|>assistant`. The reply opens its own message header (` to=self<|message|>...` for reasoning,
//!   ` to=user<|message|>`/` to=commentary<|message|>` for answers and updates, ` to={function}<|message|>` for tool calls), and the
//!   reply's structure is carried by special tokens (`<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`), which `skip_special_tokens`
//!   removes before any text splitter would see them: the reply is read from its token ids ([`GlimmerReply`]).
//!
//! The template reads no thinking switch: `reasoning_effort` is the only reasoning variable it takes (a request that names none gets
//! the template's own `xhigh`). `enable_thinking: false` is accepted as an inert template variable and honoured by the format's own
//! prompt: the generation prompt is prefilled at `to=user<|message|>`, so the reply starts as the answer with no reasoning block.

use crate::api::{self, ApiError};
use crate::chat_format::{ChatFormat, EncodedRef, FormatEntry, Placed, RenderedChat, ReplyReader, ReplyStart};
use crate::reasoning::Split;
use crate::reasoning_caps::{AliasTable, EffortLevel, Markers, ReasoningCapabilities, TemplateVar};
use crate::template::{python_json, ChatTemplate, TemplateError};
use crate::tokenizer::{StreamDecoder, Tok};
use crate::tools::{self, ToolCall, ToolSchemas, ToolSplitter, ToolSyntax};
use serde_json::{json, Map, Value};
use std::path::Path;

pub const ENTRY: FormatEntry = FormatEntry {
    id: "muse_glimmer",
    names: &["MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM", "muse_glimmer", "muse_glimmer_text"],
    open,
};

/// The tokenizer's `bos_token` (`config.json` `bos_token_id` 200000); the template writes it first (`{{- bos_token -}}`), which is
/// what HuggingFace's `apply_chat_template` passes in the same context.
pub const BOS: &str = "<|begin_of_text|>";
pub const START: &str = "<|start|>";
pub const MESSAGE: &str = "<|message|>";
/// The marker that ends one assistant block (`to=self`, `to=commentary`, a tool call) inside a turn.
pub const EOM: &str = "<|eom|>";
/// The marker that ends a turn; also the token that ends a reply (`ChatFormat::reply_role_stops`).
pub const EOT: &str = "<|eot|>";
/// The generation prompt: a bare assistant header, whose message header the model writes itself (` to=self<|message|>...`).
pub const GENERATION_PROMPT: &str = "<|start|>assistant";
/// The generation prompt when thinking is off (`enable_thinking: false`): the answer recipient is prefilled, so the model writes the
/// answer directly instead of opening a `to=self` reasoning block.
pub const ANSWER_PREFILL: &str = "<|start|>assistant to=user<|message|>";
/// The end of a prompt that stopped at the reasoning recipient: the reply starts inside the reasoning block's body.
pub const REASONING_PROMPT: &str = "to=self<|message|>";
/// The markers the reasoning capabilities name: the reasoning block is `<|start|>assistant to=self<|message|>...<|eom|>`.
pub const REASONING_MARKER_OPEN: &str = "<|start|>assistant to=self<|message|>";

/// The multimodal placeholder token the chat template writes once per image part (`<|patch|>`, id 200_092).
pub const IMAGE_PATCH: &str = "<|patch|>";
/// The token that opens an image's run of placeholder tokens (`<|image_start|>`, id 200_080).
pub const IMAGE_START: &str = "<|image_start|>";
/// The token that closes an image's run of placeholder tokens (`<|image_end|>`, id 200_081).
pub const IMAGE_END: &str = "<|image_end|>";

/// The `<atem:function_calls>` container the template wraps one tool call in.
pub const ATEM_OPEN: &str = "<atem:function_calls>";
pub const ATEM_CLOSE: &str = "</atem:function_calls>";
pub const ATEM_INVOKE: &str = "<atem:invoke";
pub const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
pub const ATEM_PARAMETER: &str = "<atem:parameter";
pub const ATEM_PARAMETER_CLOSE: &str = "</atem:parameter>";

/// The family's tool syntax: the template's own `<atem:function_calls>` block, parsed by [`parse_atem_call`].
pub const ATEM_TOOL_SYNTAX: ToolSyntax = ToolSyntax { open: ATEM_OPEN, close: ATEM_CLOSE, parse: parse_atem_call };

/// The `reasoning_effort` levels of the template's `reasoning_effort_map`, in its order.
pub const EFFORTS: [&str; 4] = ["low", "medium", "high", "xhigh"];
/// What the template's `reasoning_effort_map` maps [`EFFORTS`] to, in the same order: `low` 8, `medium` 32, `high` 256, `xhigh` 512.
pub const EFFORT_VALUES: [u32; 4] = [8, 32, 256, 512];
/// The template's own default effort (`reasoning_effort | default('xhigh', true)`).
pub const TEMPLATE_DEFAULT_EFFORT: &str = "xhigh";
/// The strength the template's default effort (`xhigh`) writes: `reasoning_effort_map['xhigh']` 512.
pub const TEMPLATE_DEFAULT_STRENGTH: u32 = 512;
/// The line the template writes the effort in, in its system turn.
pub const REASONING_LINE: &str = "Reasoning strength: ";

/// The `X-Rexl3-Note` of a request that gives `chat_template_kwargs.enable_thinking`: the template has no thinking switch, but the
/// format honours `false` by prefilling the answer recipient.
pub const ENABLE_THINKING_NOTE: &str =
    "this model's chat template has no thinking switch: enable_thinking=false prefills the answer recipient \
     (<|start|>assistant to=user<|message|>), so the reply starts as the answer with no reasoning block; \
     reasoning_effort sets how much it thinks";

/// The generated tokens that end a reply: `<|eot|>`, which ends the assistant turn (it is not in the pack's eos list). `<|start|>`
/// is deliberately not one: an assistant turn continues after `<|eom|>` with `<|start|>assistant to=user<|message|>`.
pub const ROLE_STOP_TOKENS: [&str; 1] = [EOT];

fn open(dir: &Path) -> Result<Box<dyn ChatFormat>, String> {
    let src = std::fs::read_to_string(dir.join("chat_template.jinja")).map_err(|e| format!("chat_template.jinja: {e}"))?;
    Ok(Box::new(MuseGlimmerFormat::new(&src).map_err(|e| e.to_string())?))
}

/// Replace every `{% generation %}` and `{% endgeneration %}` tag (with or without `-` whitespace control) by a comment that keeps
/// the same whitespace control: `{#- -#}` for `{%- ... -%}`, `{# #}` for `{% ... %}`. Any other tag is left as it is. The template
/// marks its assistant turn with a `{%- generation -%}` block (an HF training-mask marker that renders its body unchanged), which
/// the engine's template engine has no such tag for.
pub fn strip_generation_tags(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(start) = rest.find("{%") {
        out.push_str(&rest[..start]);
        let after = &rest[start..];
        let Some(end) = after.find("%}") else {
            out.push_str(after);
            return out;
        };
        let tag = &after[..end + 2];
        let inner = tag.trim_start_matches("{%").trim_end_matches("%}");
        let word = inner.trim_matches(|c: char| c == '-' || c.is_whitespace());
        if word == "generation" || word == "endgeneration" {
            let lead = if inner.starts_with('-') { "-" } else { "" };
            let trail = if inner.ends_with('-') { "-" } else { "" };
            out.push_str(&format!("{{#{lead} {trail}#}}"));
        } else {
            out.push_str(tag);
        }
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    out
}

/// The format of one Muse-Glimmer model folder: its chat template, rendered by the engine's template engine.
pub struct MuseGlimmerFormat {
    template: ChatTemplate,
}

impl MuseGlimmerFormat {
    pub fn new(template_source: &str) -> Result<Self, TemplateError> {
        Ok(Self { template: ChatTemplate::new(&strip_generation_tags(template_source))? })
    }
}

/// The template's `esc` macro: `<|` is broken (every control token has the form `<|...|>`) and the bare media placeholders are
/// broken (the multimodal processor rewrites them positionally), so caller-supplied text can never spell one.
pub fn esc(value: &str) -> String {
    value.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}

/// The template's `esc_header` macro: `esc` with CR and LF folded to spaces (a message header, a tool name, a recipient).
pub fn esc_header(value: &str) -> String {
    esc(value).replace('\r', " ").replace('\n', " ")
}

/// The template's `esc_attr` macro: `esc_header` plus the five XML attribute escapes, in the template's order.
pub fn esc_attr(value: &str) -> String {
    esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// The reverse of [`esc_attr`]'s five escapes (for a tool call's name and parameter names read back from a reply).
fn unescape_attr(value: &str) -> String {
    if !value.contains('&') {
        return value.to_string();
    }
    let mut out = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        let after = &rest[at..];
        let (rep, len) = if after.starts_with("&amp;") {
            ("&", 5)
        } else if after.starts_with("&quot;") {
            ("\"", 6)
        } else if after.starts_with("&#39;") {
            ("'", 5)
        } else if after.starts_with("&lt;") {
            ("<", 4)
        } else if after.starts_with("&gt;") {
            (">", 4)
        } else {
            ("&", 1)
        };
        out.push_str(rep);
        rest = &after[len..];
    }
    out.push_str(rest);
    out
}

/// One argument value as the template's `render_atem` macro writes it: a boolean as `true`/`false`, null as `null`, an object or
/// array as its JSON (`esc`aped), anything else as its text.
fn atem_value(v: &Value) -> String {
    match v {
        Value::Bool(true) => "true".into(),
        Value::Bool(false) => "false".into(),
        Value::Null => "null".into(),
        Value::Object(_) | Value::Array(_) => esc(&python_json(v)),
        Value::String(s) => esc(s),
        other => esc(&python_json(other)),
    }
}

/// One tool call exactly as the template's `render_atem` macro writes it (one `<atem:function_calls>` block, one `<atem:invoke>`,
/// one `<atem:parameter>` per argument in the map's order).
pub fn render_atem(function_name: &str, arguments: &Map<String, Value>) -> String {
    let mut out = format!("{ATEM_OPEN}\n{ATEM_INVOKE} name=\"{}\">\n", esc_attr(function_name));
    for (k, v) in arguments {
        out.push_str(&format!("{ATEM_PARAMETER} name=\"{}\">", esc_attr(k)));
        out.push_str(&atem_value(v));
        out.push_str(ATEM_PARAMETER_CLOSE);
        out.push('\n');
    }
    out.push_str(ATEM_INVOKE_CLOSE);
    out.push('\n');
    out.push_str(ATEM_CLOSE);
    out
}

/// The value of attribute `attr` (`name="..."`) in an element header.
fn attr_value<'a>(header: &'a str, attr: &str) -> Option<&'a str> {
    let pat = format!("{attr}=\"");
    let at = header.find(&pat)?;
    let rest = &header[at + pat.len()..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// A parameter value typed from the request's tool schema, as the `<function=...>` syntax types one (`tools::ToolSchemas::typed`
/// with the schema read through the public [`ToolSchemas::param_schema`]). A parameter the schema does not know is JSON when it
/// parses to something structured, else the text as written.
fn typed_value(schemas: &ToolSchemas, function: &str, key: &str, raw: &str) -> Value {
    let ty = schemas
        .resolve_name(function)
        .and_then(|f| schemas.param_schema(&f, key))
        .and_then(|(schema, _)| schema.get("type"))
        .and_then(Value::as_str)
        .map(String::from);
    let parsed = || serde_json::from_str::<Value>(raw.trim()).ok();
    match ty.as_deref() {
        Some("string") => Value::String(raw.to_string()),
        Some("integer") => parsed().filter(|v| v.is_i64() || v.is_u64()).unwrap_or_else(|| Value::String(raw.to_string())),
        Some("number") => parsed().filter(|v| v.is_number()).unwrap_or_else(|| Value::String(raw.to_string())),
        Some("boolean") => match raw.trim().to_ascii_lowercase().as_str() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(raw.to_string()),
        },
        Some("null") => Value::Null,
        Some("object") | Some("array") => parsed().unwrap_or_else(|| Value::String(raw.to_string())),
        _ => parsed().filter(|v| !v.is_string()).unwrap_or_else(|| Value::String(raw.to_string())),
    }
}

/// Parse one `<atem:invoke name="NAME">...</atem:invoke>` block (inside a `<atem:function_calls>` wrapper or on its own) into the
/// OpenAI tool call: the function name and its `<atem:parameter name="KEY">VALUE</atem:parameter>` elements, each value typed from
/// the request's schema. `None` when the block has no `<atem:invoke>` or no name (not a call).
pub fn parse_atem_call(block: &str, schemas: &ToolSchemas) -> Option<ToolCall> {
    let at = block.find(ATEM_INVOKE)?;
    let after = &block[at + ATEM_INVOKE.len()..];
    let gt = after.find('>')?;
    let name = attr_value(&after[..gt], "name")?;
    let name = unescape_attr(name).trim().to_string();
    if name.is_empty() {
        return None;
    }
    let body = &after[gt + 1..];
    let body = body.split(ATEM_INVOKE_CLOSE).next().unwrap_or(body);
    let mut args = Map::new();
    let mut cur = body;
    while let Some(p) = cur.find(ATEM_PARAMETER) {
        let rest = &cur[p + ATEM_PARAMETER.len()..];
        let Some(g) = rest.find('>') else { break };
        let Some(k) = attr_value(&rest[..g], "name") else {
            cur = &rest[g + 1..];
            continue;
        };
        let key = unescape_attr(k).trim().to_string();
        let val_start = &rest[g + 1..];
        let (val, next) = match val_start.find(ATEM_PARAMETER_CLOSE) {
            Some(e) => (&val_start[..e], &val_start[e + ATEM_PARAMETER_CLOSE.len()..]),
            None => (val_start, ""), // an unterminated value runs to the end of the invoke
        };
        if !args.contains_key(&key) {
            args.insert(key.clone(), typed_value(schemas, &name, &key, val));
        }
        cur = next;
    }
    Some(ToolCall { name, arguments: Value::Object(args).to_string() })
}

/// Whether the request turned thinking off: `enable_thinking: false`. Any value other than a boolean or null is refused, as the
/// reference templates refuse theirs.
pub fn thinking_off(kwargs: &Map<String, Value>) -> Result<bool, TemplateError> {
    match kwargs.get("enable_thinking") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(false)) => Ok(true),
        Some(Value::Bool(true)) => Ok(false),
        Some(v) => Err(TemplateError::Raised(format!("unsupported enable_thinking value: {v}, expected true, false, or null"))),
    }
}

/// Muse-Glimmer's reasoning controls: the template's four efforts (`reasoning_effort` in `low`, `medium`, `high`, `xhigh`, each a
/// level that thinks; the template maps them to 8, 32, 256, 512 and defaults to `xhigh`), no thinking switch (the template reads
/// none: `enable_thinking` is accepted as an inert variable and noted, and `false` is honoured by the format's answer prefill), no
/// reasoning budget (the reply's reasoning is not a block the prompt opens, so the engine has nothing to close) and the OpenAI alias
/// table (top-level `reasoning_effort` and `chat_template_kwargs.reasoning_effort`).
pub fn reasoning_capabilities() -> ReasoningCapabilities {
    let levels = EFFORTS
        .iter()
        .zip(EFFORT_VALUES)
        .map(|(&name, value)| EffortLevel::new(name, true).sets("reasoning_effort", name).value(value))
        .collect();
    ReasoningCapabilities {
        reasons: true,
        markers: Some(Markers::new(REASONING_MARKER_OPEN, EOM)),
        switch: None,
        template_thinks_by_default: true,
        variables: vec![
            TemplateVar::one_of("reasoning_effort", &EFFORTS).choice().default_value(json!(TEMPLATE_DEFAULT_STRENGTH)),
            TemplateVar::boolean("enable_thinking").inert_with_note(ENABLE_THINKING_NOTE),
        ],
        levels,
        budget: false,
        aliases: vec![AliasTable::openai()],
    }
}

impl ChatFormat for MuseGlimmerFormat {
    fn id(&self) -> &'static str {
        ENTRY.id
    }

    fn render(&self, messages: &Value, kwargs: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        let mut kw = kwargs.clone();
        kw.entry("bos_token".to_string()).or_insert_with(|| Value::String(BOS.to_string()));
        let off = thinking_off(&kw)?;
        // the template renders the conversation and the model's own tool-call history; `arguments` strings become objects (its
        // `render_atem` requires a mapping) and a `developer` message becomes a `system` message
        let mut messages = messages.clone();
        tools::normalize_messages(&mut messages).map_err(TemplateError::Raised)?;
        let mut text = self.template.render(&messages, false, &kw)?;
        text.push_str(if off { ANSWER_PREFILL } else { GENERATION_PROMPT });
        let starts_in_reasoning = self.starts_in_reasoning(&text);
        Ok(RenderedChat { text, starts_in_reasoning })
    }

    fn render_bounded(
        &self,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Result<RenderedChat, TemplateError> {
        crate::template::with_render_limit(max_bytes, || self.render(messages, kwargs))
    }

    /// A prompt is inside a reasoning block only when it ends at the reasoning recipient (` to=self<|message|>`); the template's own
    /// generation prompt ends before the message header, so the reply opens its own block.
    fn starts_in_reasoning(&self, prompt: &str) -> bool {
        prompt.ends_with(REASONING_PROMPT)
    }

    /// The reasoning block of an assistant turn closes with `<|eom|>`.
    fn reasoning_close(&self) -> &'static str {
        EOM
    }

    fn reasoning_capabilities(&self) -> Option<ReasoningCapabilities> {
        Some(reasoning_capabilities())
    }

    fn chat_template(&self) -> Option<&ChatTemplate> {
        Some(&self.template)
    }

    /// Whether the prompt asks for reasoning: the template's own `Reasoning strength: N.` line is above 0 (every level's value is:
    /// 8, 32, 256, 512) and the prompt was not prefilled at the answer recipient (`enable_thinking: false`).
    fn prompt_asks_reasoning(&self, rendered: &RenderedChat) -> bool {
        if rendered.starts_in_reasoning {
            return true;
        }
        if rendered.text.ends_with(ANSWER_PREFILL) {
            return false;
        }
        // the template's own line is the last one anywhere in the prompt (user-supplied instructions could spell the words too)
        let Some(at) = rendered.text.rfind(REASONING_LINE) else { return false };
        let rest = &rendered.text[at + REASONING_LINE.len()..];
        rest.split('.').next().unwrap_or("").trim().parse::<u32>().is_ok_and(|v| v > 0)
    }

    /// Every block of the reply is marked by special tokens, which `skip_special_tokens` removes from the text: the reply is read
    /// from its ids ([`GlimmerReply`]). With `skip_special_tokens: false` the client asked for the raw text, markers included: no
    /// reader, the whole reply is content as written.
    fn reply_reader(&self, tok: &Tok, start: ReplyStart) -> Option<Box<dyn ReplyReader>> {
        if !start.skip_special {
            return None;
        }
        GlimmerReply::new(tok, start).map(|r| Box::new(r) as Box<dyn ReplyReader>)
    }

    /// `<|eot|>`, the token that ends an assistant turn, ends the reply; `<|eom|>` and `<|start|>` do not (an assistant turn goes on
    /// from a reasoning or tool-call block to the next one).
    fn reply_role_stops(&self, tok: &Tok) -> Vec<u32> {
        ROLE_STOP_TOKENS.iter().filter_map(|t| tok.token_to_id(t)).collect()
    }

    /// The template's `<atem:function_calls>` block.
    fn tool_syntax(&self) -> ToolSyntax {
        ATEM_TOOL_SYNTAX
    }

    /// Multimodal template: `image`/`input_image`/`image_url` render a `<|patch|>` placeholder (which `place_images`
    /// expands to `<|image_start|>` + `N_merged` placeholders + `<|image_end|>`), text parts render escaped text; video
    /// and any other non-text part are refused by name. A server started without image support refuses images by name.
    fn check_media(&self, messages: &Value, allow_images: bool) -> Result<(), ApiError> {
        let Some(list) = messages.as_array() else { return Ok(()) };
        for (i, m) in list.iter().enumerate() {
            let Some(parts) = m.get("content").and_then(Value::as_array) else { continue };
            for (j, part) in parts.iter().enumerate() {
                let ty = part.get("type").and_then(Value::as_str).unwrap_or("");
                let at = format!("messages[{i}].content[{j}]");
                if self.is_image_part(part) {
                    if !allow_images {
                        return Err(ApiError::bad(format!(
                            "{at}: `{}` input is not supported by this server (it was started without image support); send text only",
                            if ty.is_empty() { "image" } else { ty }
                        )));
                    }
                } else if matches!(ty, "text" | "input_text" | "output_text") || part.get("text").is_some() {
                } else {
                    return Err(ApiError::bad(format!(
                        "{at}: `{}` input is not supported by this model; send text or images",
                        if ty.is_empty() { "content" } else { ty }
                    )));
                }
            }
        }
        Ok(())
    }

    fn is_image_part(&self, part: &Value) -> bool {
        matches!(part.get("type").and_then(Value::as_str), Some("image" | "input_image" | "image_url"))
    }

    fn image_placeholder(&self, tok: &Tok) -> Result<(u32, &'static str), String> {
        tok.token_to_id(IMAGE_PATCH)
            .map(|id| (id, IMAGE_PATCH))
            .ok_or_else(|| format!("the tokenizer has no {IMAGE_PATCH} token"))
    }

    fn serves_images(&self) -> bool {
        true
    }

    /// Expand each of the template's single `<|patch|>` placeholders into `<|image_start|>` + `N_merged` placeholder
    /// tokens + `<|image_end|>`, reporting where the run of placeholder tokens starts (`start` is the first `<|patch|>`
    /// after `<|image_start|>`) and its length in merged tokens. The engine's `ImageSpan` covers exactly that run.
    fn place_images(&self, tok: &Tok, ids: &[u32], encoded: &[EncodedRef<'_>]) -> Result<(Vec<u32>, Vec<Placed>), ApiError> {
        let (pad, literal) = self.image_placeholder(tok).map_err(ApiError::bad)?;
        let pads = ids.iter().filter(|&&t| t == pad).count();
        if pads != encoded.len() {
            return Err(ApiError::bad(format!(
                "the prompt has {pads} image placeholders but {} images were sent (the literal text {literal} is not allowed in messages)",
                encoded.len()
            )));
        }
        let start_id =
            tok.token_to_id(IMAGE_START).ok_or_else(|| ApiError::bad(format!("the tokenizer has no {IMAGE_START} token")))?;
        let end_id =
            tok.token_to_id(IMAGE_END).ok_or_else(|| ApiError::bad(format!("the tokenizer has no {IMAGE_END} token")))?;
        let mut out = Vec::with_capacity(ids.len() + encoded.iter().map(|e| e.tokens + 2).sum::<usize>());
        let mut placed = Vec::with_capacity(encoded.len());
        let mut k = 0usize;
        for &t in ids {
            if t != pad {
                out.push(t);
                continue;
            }
            let e = &encoded[k];
            if e.tokens == 0 || e.tokens != e.merged.0 * e.merged.1 {
                return Err(ApiError::bad(format!(
                    "image {k}: encoder returned {} rows for a {}x{} merged grid",
                    e.tokens, e.merged.0, e.merged.1
                )));
            }
            out.push(start_id);
            let start = out.len();
            out.extend(std::iter::repeat(pad).take(e.tokens));
            out.push(end_id);
            placed.push(Placed { start, tokens: e.tokens, merged: e.merged });
            k += 1;
        }
        Ok((out, placed))
    }
}

// ------------------------------------------------------------------------------------------------------------------ the reply

/// Where the reader is in the reply's grammar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum At {
    /// Before a message: text is buffered while it could be a message header (an optional role word and ` to=RECIPIENT`).
    Header,
    /// Inside a message body: `reasoning` for a `to=self` block, content for every other recipient (`to=user`, `to=commentary`, a
    /// function name).
    Body { reasoning: bool },
    /// Plain content: after a header diverged from the grammar (an answer written straight after the answer prefill), or between
    /// blocks.
    Content,
    /// After `<|eot|>`: the rest of the reply belongs to another turn and is dropped.
    Done,
}

/// The role words a header can start with (`<|start|>assistant to=user<|message|>`); the generation prompt already writes
/// `assistant`, so a reply's first header is just ` to={recipient}`.
const ROLES: [&str; 4] = ["assistant", "system", "user", "tool"];

/// Whether `s` could still become `to=RECIPIENT`: the literal `to=`, then a recipient name (no whitespace, no control-token start).
fn recipient_is_possible(s: &str) -> bool {
    match s.strip_prefix("to=") {
        Some(name) => name.chars().all(|c| !c.is_whitespace() && c != '<' && c != '|'),
        None => "to=".starts_with(s),
    }
}

/// Whether `s` could still become a message header: an optional role word (`assistant`, `system`, `user`, `tool`) and an optional
/// ` to=RECIPIENT` (the recipient may be `self`, `user`, `commentary`, `tool` or a function name). A header that diverges is
/// content after all (a reply written straight after the answer prefill).
fn header_is_possible(s: &str) -> bool {
    let s = s.strip_prefix(' ').unwrap_or(s);
    if let Some(r) = ROLES.iter().find(|r| s.starts_with(*r)) {
        let after = &s[r.len()..];
        if after.is_empty() {
            return true;
        }
        return match after.strip_prefix(' ') {
            Some(rest) => recipient_is_possible(rest),
            None => false,
        };
    }
    if ROLES.iter().any(|r| r.len() > s.len() && r.starts_with(s)) {
        return true; // the role word is still being typed
    }
    recipient_is_possible(s)
}

/// The recipient a message header names (`assistant to=self`, ` to=user`, `self`...), when it names one.
fn recipient_of(header: &str) -> Option<&str> {
    let h = header.trim();
    let after = h.strip_prefix("assistant").unwrap_or(h).trim_start();
    after.strip_prefix("to=").map(str::trim)
}

fn recipient_is_self(header: &str) -> bool {
    recipient_of(header) == Some("self")
}

/// The structural token ids of the reply, from the tokenizer by name.
#[derive(Clone, Debug)]
struct Ids {
    start: u32,
    message: u32,
    eom: u32,
    eot: u32,
}

impl Ids {
    fn of(tok: &Tok) -> Option<Self> {
        let id = |t: &str| tok.token_to_id(t);
        Some(Self { start: id(START)?, message: id(MESSAGE)?, eom: id(EOM)?, eot: id(EOT)? })
    }
}

/// Reads a Muse-Glimmer reply from its token ids: a `to=self` block becomes `reasoning_content`, a `to=user` or `to=commentary`
/// block and any text outside a block become `content`, and a tool-call block (its `to=` names a function, or `to=user` carries
/// the call) is handed to `content` as written, where the format's tool splitter (`<atem:function_calls>`) parses it into a call.
/// The header text (the role and recipient) and the structural tokens (`<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`) are never
/// shown. Every other special token (the eos, an unrelated marker) is decoded as `skip_special_tokens` does: to nothing.
///
/// The reasoning tokens are the reasoning block's tokens: its header, `<|message|>`, its text and `<|eom|>`.
///
/// A reply whose prompt was prefilled at the answer recipient (`enable_thinking: false`) has no header to read: the text is held
/// only while it could still be a header (` to=...`), and the moment it cannot is shown as content.
pub struct GlimmerReply {
    ids: Ids,
    at: At,
    /// Decodes the current run of text tokens (a block's text never splits a character: a marker flushes it).
    dec: StreamDecoder,
    /// The text of a header not yet known to be one.
    header: String,
    /// Tokens of the current header, `<|start|>` included; counted as reasoning when the header opens `to=self`.
    header_tokens: usize,
    reasoning_tokens: usize,
}

impl GlimmerReply {
    /// `None` when the tokenizer lacks one of the structural markers (not a Muse-Glimmer tokenizer).
    pub fn new(tok: &Tok, start: ReplyStart) -> Option<Self> {
        Some(Self {
            ids: Ids::of(tok)?,
            at: if start.starts_in_reasoning { At::Body { reasoning: true } } else { At::Header },
            dec: StreamDecoder::new(true),
            header: String::new(),
            header_tokens: 0,
            reasoning_tokens: 0,
        })
    }

    fn is_structural(&self, id: u32) -> bool {
        id == self.ids.start || id == self.ids.message || id == self.ids.eom || id == self.ids.eot
    }

    /// Route decoded text to where the reader is.
    fn emit(&mut self, text: &str, out: &mut Split) {
        if text.is_empty() {
            return;
        }
        match self.at {
            At::Header => {
                self.header.push_str(text);
                if !header_is_possible(&self.header) {
                    // not a header after all: it was content (an answer written straight after the answer prefill)
                    let h = std::mem::take(&mut self.header);
                    self.header_tokens = 0;
                    self.at = At::Content;
                    out.content.push_str(&h);
                }
            }
            At::Body { reasoning: true } => out.reasoning.push_str(text),
            At::Body { reasoning: false } | At::Content => out.content.push_str(text),
            At::Done => {}
        }
    }

    /// The decoder's held-back bytes belong to the text before a marker.
    fn flush(&mut self, tok: &Tok, out: &mut Split) {
        let rest = std::mem::replace(&mut self.dec, StreamDecoder::new(true)).finish(tok);
        self.emit(&rest, out);
    }

    /// The header that never became a message was content after all.
    fn release_header(&mut self, out: &mut Split) {
        let h = std::mem::take(&mut self.header);
        self.header_tokens = 0;
        out.content.push_str(&h);
    }

    fn marker(&mut self, id: u32, out: &mut Split) {
        if self.at == At::Done {
            return; // the turn ended at `<|eot|>`: whatever follows belongs to another turn
        }
        if id == self.ids.start {
            // `<|start|>` opens a message header; in a body it ends the block (a turn goes on with `<|start|>assistant to=...`)
            self.at = At::Header;
            self.header.clear();
            self.header_tokens = 1;
        } else if id == self.ids.message {
            if self.at == At::Header {
                let reasoning = recipient_is_self(&self.header);
                let header_tokens = std::mem::take(&mut self.header_tokens);
                self.header.clear();
                if reasoning {
                    self.reasoning_tokens += header_tokens + 1;
                }
                self.at = At::Body { reasoning };
            }
        } else if id == self.ids.eom || id == self.ids.eot {
            match self.at {
                At::Header => self.release_header(out),
                At::Body { reasoning: true } => self.reasoning_tokens += 1,
                _ => {}
            }
            self.at = if id == self.ids.eot { At::Done } else { At::Content };
        }
    }
}

impl ReplyReader for GlimmerReply {
    fn push(&mut self, tok: &Tok, ids: &[u32]) -> Split {
        let mut out = Split::default();
        let mut run = 0;
        while run < ids.len() {
            if self.is_structural(ids[run]) {
                self.flush(tok, &mut out);
                self.marker(ids[run], &mut out);
                run += 1;
                continue;
            }
            let end = ids[run..].iter().position(|&t| self.is_structural(t)).map_or(ids.len(), |i| run + i);
            let text_ids = &ids[run..end];
            match self.at {
                At::Body { reasoning: true } => self.reasoning_tokens += text_ids.len(),
                At::Header => self.header_tokens += text_ids.len(),
                _ => {}
            }
            let piece = self.dec.push(tok, text_ids);
            self.emit(&piece, &mut out);
            run = end;
        }
        out
    }

    fn finish(&mut self, tok: &Tok) -> Split {
        let mut out = Split::default();
        self.flush(tok, &mut out);
        if self.at == At::Header {
            self.release_header(&mut out);
            self.at = At::Content;
        }
        out
    }

    fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }
}

/// One assistant generation read as text: its reasoning, its visible content and its tool calls.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParsedReply {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

/// One piece of a reply's text: a structural marker or a run of text.
enum Event<'a> {
    Start,
    Message,
    Eom,
    Eot,
    Text(&'a str),
}

fn events(text: &str) -> Vec<Event<'_>> {
    const MARKERS: [(&str, u8); 4] = [(START, 0), (MESSAGE, 1), (EOM, 2), (EOT, 3)];
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let next = MARKERS.iter().filter_map(|(m, k)| rest.find(m).map(|i| (i, *m, *k))).min_by_key(|(i, _, _)| *i);
        match next {
            Some((at, m, k)) => {
                if at > 0 {
                    out.push(Event::Text(&rest[..at]));
                }
                out.push(match k {
                    0 => Event::Start,
                    1 => Event::Message,
                    2 => Event::Eom,
                    _ => Event::Eot,
                });
                rest = &rest[at + m.len()..];
            }
            None => {
                out.push(Event::Text(rest));
                break;
            }
        }
    }
    out
}

/// Put one block of visible text through the format's own tool splitter: the `<atem:function_calls>` blocks become calls and the
/// text around them is the content.
fn flush_content(buf: &mut String, out: &mut ParsedReply) {
    if buf.is_empty() {
        return;
    }
    let mut sp = ToolSplitter::with_syntax(ToolSchemas::default(), ATEM_TOOL_SYNTAX);
    let (mut text, mut calls) = sp.push(buf);
    let (tail, more) = sp.finish();
    text.push_str(&tail);
    calls.extend(more);
    out.content.push_str(&text);
    out.tool_calls.extend(calls);
    buf.clear();
}

/// Split one assistant generation's decoded text (its control tokens spelled out) into reasoning, content and tool calls:
///
/// ```text
/// <|start|>assistant to=self<|message|>{reasoning}<|eom|><|start|>assistant to=commentary<|message|>{update}<|eom|><|start|>assistant to={function}<|message|><atem:function_calls>...<|eot|>
/// <|start|>assistant to=user<|message|>{answer}<|eot|>
/// ```
///
/// A reply written straight after the answer prefill (`enable_thinking: false`) has no header (`{answer}<|eot|>`) and is all
/// content; `<atem:function_calls>` blocks inside any visible body are parsed out as tool calls (typed from no schema, so string
/// values stay strings and JSON values keep their JSON types; the server's tool splitter types them from the request's schemas).
pub fn split_reply(text: &str) -> ParsedReply {
    let mut out = ParsedReply::default();
    let mut state = At::Header;
    let mut header = String::new();
    let mut content = String::new();
    let close = |header: &mut String, content: &mut String, state: &mut At, out: &mut ParsedReply| {
        if *state == At::Header {
            content.push_str(header);
            header.clear();
        }
        flush_content(content, out);
    };
    for ev in events(text) {
        if state == At::Done {
            break; // the turn ended at `<|eot|>`: whatever follows belongs to another turn
        }
        match ev {
            Event::Start => {
                flush_content(&mut content, &mut out);
                header.clear();
                state = At::Header;
            }
            Event::Message => {
                flush_content(&mut content, &mut out);
                if state == At::Header {
                    state = At::Body { reasoning: recipient_is_self(&header) };
                    header.clear();
                }
            }
            Event::Eom => {
                close(&mut header, &mut content, &mut state, &mut out);
                state = At::Content;
            }
            Event::Eot => {
                close(&mut header, &mut content, &mut state, &mut out);
                state = At::Done;
            }
            Event::Text(t) => match state {
                At::Header => {
                    header.push_str(t);
                    if !header_is_possible(&header) {
                        content.push_str(&header);
                        header.clear();
                        state = At::Content;
                    }
                }
                At::Body { reasoning: true } => out.reasoning.push_str(t),
                At::Body { reasoning: false } | At::Content => content.push_str(t),
                At::Done => {}
            },
        }
    }
    if state == At::Header {
        content.push_str(&header);
    }
    flush_content(&mut content, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The upstream `chat_template.jinja` of the Muse-Glimmer pack, verbatim.
    pub const TEMPLATE: &str = include_str!("../../../../testdata/muse_glimmer/chat_template.jinja");

    fn fmt() -> MuseGlimmerFormat {
        MuseGlimmerFormat::new(TEMPLATE).unwrap()
    }

    fn kw(v: Value) -> Map<String, Value> {
        v.as_object().cloned().unwrap_or_default()
    }

    fn render(messages: Value, kwargs: Value) -> String {
        fmt().render(&messages, &kw(kwargs)).unwrap().text
    }

    fn tool_schemas() -> ToolSchemas {
        ToolSchemas::from_request(&json!({"tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"},
                "ratio": {"type": "number"}, "tags": {"type": "array"}, "detail": {"type": "object"}}}}}]}))
        .unwrap()
    }

    /// The system requirements every format shares: the entry is registered and names the family.
    #[test]
    fn the_entry_is_registered_for_the_architecture_and_the_model_types() {
        assert_eq!(ENTRY.id, "muse_glimmer");
        assert_eq!(
            ENTRY.names,
            &["MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM", "muse_glimmer", "muse_glimmer_text"]
        );
        assert!(crate::chat_format::FormatRegistry::new(&[ENTRY]).is_ok());
    }

    #[test]
    fn the_generation_tags_become_comments_with_the_same_whitespace_control() {
        assert_eq!(strip_generation_tags("a{%- generation -%}b{%- endgeneration -%}c"), "a{#- -#}b{#- -#}c");
        assert_eq!(strip_generation_tags("x{% generation %}y{%endgeneration%}z"), "x{# #}y{# #}z");
        assert_eq!(strip_generation_tags("{% if a %}{{ b }}{% endif %}"), "{% if a %}{{ b }}{% endif %}");
        assert_eq!(TEMPLATE.matches("{%- generation %}").count(), 1);
        assert_eq!(TEMPLATE.matches("{%- endgeneration %}").count(), 1);
        assert!(
            !strip_generation_tags(TEMPLATE).contains("{%- generation")
                && !strip_generation_tags(TEMPLATE).contains("{%- endgeneration")
        );
        assert!(fmt().chat_template().is_some());
    }

    #[test]
    fn a_user_turn_renders_the_system_block_and_the_generation_prompt() {
        let r = fmt().render(&json!([{"role": "user", "content": "hi"}]), &Map::new()).unwrap();
        assert_eq!(
            r.text,
            "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence \
             Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 512.\n\nUse the appropriate recipient for each message:\n\n\
             - \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant \
             will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end \
             the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use \
             for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>\
             <|start|>user<|message|>hi<|eot|><|start|>assistant"
        );
        assert!(!r.starts_in_reasoning, "the template's generation prompt ends before the message header");
        assert!(!fmt().starts_in_reasoning(&r.text));
        assert!(fmt().prompt_asks_reasoning(&r), "the default effort is the template's xhigh (512)");
    }

    #[test]
    fn a_system_and_a_developer_message_render_identically_as_the_system_block() {
        let system = render(
            json!([{"role": "system", "content": "Be brief. Reasoning effort is fixed."}, {"role": "user", "content": "hi"}]),
            json!({}),
        );
        let developer = render(
            json!([{"role": "developer", "content": "Be brief. Reasoning effort is fixed."}, {"role": "user", "content": "hi"}]),
            json!({}),
        );
        assert_eq!(developer, system, "a developer message must render as the same system message");
        assert!(system.contains("\n\nBe brief. Reasoning strength is fixed.\n\n"), "{system}");
        assert!(system.contains("Reasoning strength: 512."), "{system}");
        assert!(!system.contains("<|start|>developer"), "{system}");
        // a later developer message is a plain system turn too
        let later =
            render(json!([{"role": "user", "content": "hi"}, {"role": "developer", "content": "Now concise."}]), json!({}));
        assert!(later.ends_with("<|start|>system<|message|>Now concise.<|eot|><|start|>assistant"), "{later}");
    }

    #[test]
    fn the_four_efforts_map_to_the_templates_strengths() {
        let msgs = json!([{"role": "user", "content": "hi"}]);
        for (effort, strength) in EFFORTS.iter().zip(EFFORT_VALUES) {
            let r = fmt().render(&msgs, &kw(json!({"reasoning_effort": effort}))).unwrap();
            assert!(r.text.contains(&format!("\n\nReasoning strength: {strength}.\n\n")), "{effort}: {}", r.text);
            assert!(r.text.ends_with(GENERATION_PROMPT), "{effort}");
            assert!(fmt().prompt_asks_reasoning(&r), "{effort}");
        }
        // the template's own map is the declared one
        let map = TEMPLATE.split("reasoning_effort_map = {").nth(1).unwrap().split('}').next().unwrap();
        for (name, v) in EFFORTS.iter().zip(EFFORT_VALUES) {
            assert!(map.contains(&format!("'{name}': {v}")), "{name} {v}: {map}");
        }
        // a level the model does not have is refused with the template's own message
        for bad in ["off", "none", "minimal", "max", "bogus"] {
            let e = fmt().render(&msgs, &kw(json!({"reasoning_effort": bad}))).err().unwrap().to_string();
            assert!(e.contains("Unsupported reasoning_effort: ") && e.contains("low, medium, high, xhigh"), "{bad}: {e}");
        }
        let e = fmt().render(&msgs, &kw(json!({"reasoning_effort": 3}))).err().unwrap().to_string();
        assert!(e.contains("Unsupported reasoning_effort"), "{e}");
    }

    #[test]
    fn enable_thinking_false_prefills_the_answer_recipient() {
        let msgs = json!([{"role": "user", "content": "hi"}]);
        let off = fmt().render(&msgs, &kw(json!({"enable_thinking": false}))).unwrap();
        assert!(off.text.ends_with(ANSWER_PREFILL), "{}", off.text);
        assert!(off.text.ends_with("<|start|>assistant to=user<|message|>"));
        assert!(!off.starts_in_reasoning && !fmt().starts_in_reasoning(&off.text));
        assert!(!fmt().prompt_asks_reasoning(&off), "the answer recipient is prefilled: no reasoning block is asked for");
        for v in [json!(true), json!(null)] {
            let on = fmt().render(&msgs, &kw(json!({"enable_thinking": v}))).unwrap();
            assert!(on.text.ends_with(GENERATION_PROMPT) && !on.text.ends_with(ANSWER_PREFILL), "{v}");
            assert!(fmt().prompt_asks_reasoning(&on));
        }
        let e = fmt().render(&msgs, &kw(json!({"enable_thinking": "yes"}))).err().unwrap().to_string();
        assert!(e.contains("unsupported enable_thinking"), "{e}");
        // a prefill the caller makes at the reasoning recipient puts the reply inside the reasoning block
        let f = fmt();
        assert!(f.starts_in_reasoning("<|start|>assistant to=self<|message|>"));
        assert!(!f.starts_in_reasoning("<|start|>assistant"));
    }

    #[test]
    fn the_capabilities_are_the_templates_controls() {
        let c = reasoning_capabilities();
        assert!(c.reasons && c.template_thinks_by_default && !c.budget);
        assert_eq!(c.markers.as_ref().map(|m| m.close.as_str()), Some(EOM));
        assert_eq!(c.markers.as_ref().map(|m| m.open.as_str()), Some(REASONING_MARKER_OPEN));
        assert!(c.switch.is_none(), "the template reads no thinking switch");
        assert_eq!(c.level_names(), vec!["low", "medium", "high", "xhigh"]);
        assert_eq!(
            c.levels.iter().map(|l| (l.name.as_str(), l.thinks, l.value.clone())).collect::<Vec<_>>(),
            vec![
                ("low", true, Some(json!(8))),
                ("medium", true, Some(json!(32))),
                ("high", true, Some(json!(256))),
                ("xhigh", true, Some(json!(512))),
            ]
        );
        assert_eq!(c.level("xhigh").unwrap().sets.get("reasoning_effort"), Some(&json!("xhigh")));
        let effort = c.var("reasoning_effort").unwrap();
        assert!(effort.is_choice && effort.role == crate::reasoning_caps::VarRole::Control);
        assert_eq!(effort.template_default, Some(json!(TEMPLATE_DEFAULT_STRENGTH)));
        assert_eq!((TEMPLATE_DEFAULT_EFFORT, TEMPLATE_DEFAULT_STRENGTH), ("xhigh", 512));
        let enable = c.var("enable_thinking").unwrap();
        assert!(enable.role == crate::reasoning_caps::VarRole::Inert && enable.note.as_deref() == Some(ENABLE_THINKING_NOTE));
        assert_eq!(c.kwarg_names(), vec!["reasoning_effort", "enable_thinking"]);
        assert_eq!(
            c.top_level_names(),
            vec!["reasoning_effort", "max_reasoning_tokens"],
            "the declared alias table; the check at load drops the budget one"
        );
        assert_eq!(support().caps.top_level_names(), vec!["reasoning_effort"], "no reasoning budget is offered");
        assert_eq!(fmt().reasoning_close(), EOM);
    }

    /// The load-time check of the declared reasoning capabilities, run on the template with the pack's marker id for `<|eom|>`.
    fn support() -> crate::reasoning_caps::ReasoningSupport {
        use crate::reasoning_caps::{derive, TemplateFacts};
        let f = fmt();
        let t = f.chat_template().expect("the format exposes its template");
        let messages = json!([{"role": "user", "content": "hi"}]);
        let probe =
            |k: &Map<String, Value>| f.render(&messages, k).map(|r| f.prompt_asks_reasoning(&r)).map_err(|e| e.to_string());
        let ids = |t: &str| if t == EOM { Some(200_007) } else { None };
        let facts = TemplateFacts {
            reads: Some(t.variables()),
            source: Some(t.source()),
            probe: &probe,
            token_id: &ids,
            close_hint: f.reasoning_close(),
        };
        derive(f.reasoning_capabilities(), &facts, false)
    }

    #[test]
    fn the_declared_reasoning_capabilities_hold_on_the_template() {
        use crate::reasoning_caps::{Source, Verdict};
        let s = support();
        assert_eq!((s.source, s.verdict), (Source::Declared, Verdict::Ok), "{:?}", s.findings);
        assert!(s.findings.is_empty() && s.unread.is_empty() && s.undeclared.is_empty(), "{s:?}");
        assert!(s.caps.reasons && s.caps.template_thinks_by_default);
        assert_eq!(s.close_id, Some(200_007));
        assert!(s.caps.switch.is_none());
        assert_eq!(s.caps.level_names(), EFFORTS.to_vec());
        assert!(s.budget_refusal.as_deref().unwrap_or("").contains("no reasoning budget"));
        // the template reads `reasoning_effort` (their `set x = x | default(...)` reassignment) and no other catalogued variable
        let vars = fmt().chat_template().unwrap().variables();
        assert!(vars.contains("reasoning_effort") && vars.contains("tools") && vars.contains("messages"), "{vars:?}");
        assert!(!vars.contains("enable_thinking") && !vars.contains("preserve_thinking"), "{vars:?}");
    }

    #[test]
    fn the_servers_resolver_and_the_format_agree_on_every_default_and_request() {
        use crate::reasoning_controls::{resolve, DefaultThinking};
        let caps = support().caps;
        let run = |body: Value, default: DefaultThinking| -> Result<String, String> {
            let mut body = body;
            body["messages"] = json!([{"role": "user", "content": "x"}]);
            let r = resolve(&body, &caps, default).map_err(|e| e.message)?;
            let rendered = fmt().render(&body["messages"], &r.kwargs).map_err(|e| e.to_string())?;
            assert_eq!(rendered.starts_in_reasoning, false);
            Ok(rendered.text)
        };
        let strength = |t: &str| -> String {
            let at = t.rfind(REASONING_LINE).expect("a strength line") + REASONING_LINE.len();
            t[at..].split('.').next().unwrap().to_string()
        };
        let (off, high, tpl) = (DefaultThinking::Off, DefaultThinking::Effort("high"), DefaultThinking::Template);
        // a request that names nothing gets the template's xhigh (the template has no switch, so `off` inserts nothing)
        for d in [off, tpl] {
            assert_eq!(strength(&run(json!({}), d).unwrap()), "512", "{}", d.name());
        }
        assert_eq!(strength(&run(json!({}), high).unwrap()), "256");
        assert_eq!(strength(&run(json!({}), DefaultThinking::Effort("low")).unwrap()), "8");
        for default in [off, high, tpl] {
            for (e, n) in EFFORTS.iter().zip(EFFORT_VALUES) {
                assert_eq!(strength(&run(json!({"reasoning_effort": e}), default).unwrap()), n.to_string());
                assert_eq!(
                    strength(&run(json!({"chat_template_kwargs": {"reasoning_effort": e}}), default).unwrap()),
                    n.to_string()
                );
            }
            // the switch is inert: it renders the same prompt and the false value is honoured by the answer prefill
            let plain = run(json!({}), default).unwrap();
            for v in [true, false] {
                let with = run(json!({"chat_template_kwargs": {"enable_thinking": v}}), default).unwrap();
                assert!(with.starts_with(&plain[..plain.rfind(GENERATION_PROMPT).unwrap()]), "{v}");
            }
            assert!(run(json!({"chat_template_kwargs": {"enable_thinking": false}}), default).unwrap().ends_with(ANSWER_PREFILL));
            for e in ["off", "minimal", "none", "max"] {
                let err = run(json!({"reasoning_effort": e}), default).unwrap_err();
                assert!(err.contains("low, medium, high, xhigh"), "{e}: {err}");
            }
        }
        let err = run(json!({"max_reasoning_tokens": 64}), off).unwrap_err();
        assert!(err.contains("max_reasoning_tokens is not supported"), "{err}");
        let err = run(json!({"chat_template_kwargs": {"enable_thinking": "no"}}), off).unwrap_err();
        assert!(err.contains("chat_template_kwargs.enable_thinking must be a boolean"), "{err}");
        // the note of the inert switch is carried for either value
        let caps = support().caps;
        for v in [true, false] {
            let body = json!({"chat_template_kwargs": {"enable_thinking": v}});
            assert_eq!(
                crate::reasoning_controls::thinking_ignored(&body, &caps, false).as_deref(),
                Some(ENABLE_THINKING_NOTE),
                "{v}"
            );
        }
        assert!(crate::reasoning_controls::thinking_ignored(&json!({}), &caps, false).is_none());
        assert!(ENABLE_THINKING_NOTE.chars().all(|c| c.is_ascii() && !c.is_ascii_control()));
        // the defaults the server logs and `/v1/models` shows: the template's xhigh (512) unless `--default-reasoning-effort` says otherwise
        let eff = crate::reasoning_controls::effective_default(&caps, DefaultThinking::Off);
        assert_eq!(
            (eff.thinks, eff.level.as_deref(), eff.value.clone(), eff.source),
            (true, Some("xhigh"), Some(json!(512)), "template")
        );
        let low = crate::reasoning_controls::default_effort(&caps, "low").unwrap();
        assert_eq!(
            crate::reasoning_controls::effective_default(&caps, low).log_fields(),
            " thinks=true level=low effort_value=8 source=--default-reasoning-effort"
        );
        assert!(crate::reasoning_controls::check_default_renders(&fmt(), &caps, off).is_ok());
        assert!(crate::reasoning_controls::check_default_renders(&fmt(), &caps, low).is_ok());
    }

    #[test]
    fn multi_turn_history_renders_reasoning_commentary_and_tool_calls() {
        let tools = json!([
            {"type": "function", "function": {"name": "get_weather", "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
            {"name": "bare", "parameters": {}}
        ]);
        let m = json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "checking", "reasoning_content": "think", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments":
                    "{\"city\": \"Paris\", \"n\": 2, \"ok\": true, \"none\": null, \"deep\": {\"a\": [1, true, null]}}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "18C"},
            {"role": "user", "content": "thanks"}
        ]);
        let t = render(m, json!({"tools": tools}));
        // the tool definitions ride in the system turn, in the template's JSON-schema form
        assert!(
            t.contains(
                "// Function schemas\n{\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \
                 \"properties\": {\"city\": {\"type\": \"string\"}}, \"additionalProperties\": false}}\n{\"name\": \"bare\", \
                 \"description\": \"\", \"parameters\": {\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}}"
            ),
            "{t}"
        );
        assert!(t.contains("- \"tool\" or \"[tool name]\": the name of the tool to call.\n"), "{t}");
        // the assistant turn: reasoning, then the commentary update, then the tool call (one atem block), then the tool result and the answer
        assert!(
            t.ends_with(
                "<|start|>user<|message|>weather?<|eot|>\
                 <|start|>assistant to=self<|message|>think<|eom|>\
                 <|start|>assistant to=commentary<|message|>checking<|eom|>\
                 <|start|>assistant to=get_weather<|message|><atem:function_calls>\n\
                 <atem:invoke name=\"get_weather\">\n\
                 <atem:parameter name=\"city\">Paris</atem:parameter>\n\
                 <atem:parameter name=\"n\">2</atem:parameter>\n\
                 <atem:parameter name=\"ok\">true</atem:parameter>\n\
                 <atem:parameter name=\"none\">null</atem:parameter>\n\
                 <atem:parameter name=\"deep\">{\"a\": [1, true, null]}</atem:parameter>\n\
                 </atem:invoke>\n</atem:function_calls><|eot|>\
                 <|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n18C\n</tool_output><|eot|>\
                 <|start|>user<|message|>thanks<|eot|><|start|>assistant"
            ),
            "{t}"
        );
    }

    #[test]
    fn the_esc_macros_neutralise_control_tokens_and_attributes() {
        assert_eq!(esc("a <|start|> <image> <video> b"), "a < |start|> < image> < video> b");
        assert_eq!(esc_header("a\nb\rc"), "a b c");
        assert_eq!(esc_attr("a&b\"c'd<e>f\ng"), "a&amp;b&quot;c&#39;d&lt;e&gt;f g");
        assert_eq!(unescape_attr("a&amp;b&quot;c&#39;d&lt;e&gt;f"), "a&b\"c'd<e>f");
        // the template escapes a message's text the same way
        let t = render(json!([{"role": "user", "content": "x <|start|> y <image>"}]), json!({}));
        assert!(t.ends_with("<|start|>user<|message|>x < |start|> y < image><|eot|><|start|>assistant"), "{t}");
        // a tool name and a tool result name are header-escaped, its content is escaped text
        let t = render(
            json!([
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f\n", "arguments": {}}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "a <|b|>"}
            ]),
            json!({}),
        );
        assert!(t.contains("<|start|>assistant to=f <|message|><atem:function_calls>\n<atem:invoke name=\"f \">"), "{t}");
        assert!(t.contains("<|start|>tool f <|message|><tool_output name=\"f \">\na < |b|>\n</tool_output><|eot|>"), "{t}");
    }

    #[test]
    fn render_atem_writes_every_argument_type_as_the_template_does() {
        let args: Map<String, Value> =
            serde_json::from_str(r#"{"q": "x <|y|>", "b": false, "z": null, "n": 2, "list": [1, "a"], "obj": {"k": "v"}}"#)
                .unwrap();
        assert_eq!(
            render_atem("a\"b<c>", &args),
            "<atem:function_calls>\n<atem:invoke name=\"a&quot;b&lt;c&gt;\">\n\
             <atem:parameter name=\"q\">x < |y|></atem:parameter>\n\
             <atem:parameter name=\"b\">false</atem:parameter>\n\
             <atem:parameter name=\"z\">null</atem:parameter>\n\
             <atem:parameter name=\"n\">2</atem:parameter>\n\
             <atem:parameter name=\"list\">[1, \"a\"]</atem:parameter>\n\
             <atem:parameter name=\"obj\">{\"k\": \"v\"}</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls>"
        );
        // the template's own `render_atem` writes the same block for the same call
        let t = render(
            json!([
                {"role": "user", "content": "?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "a\"b<c>", "arguments":
                        "{\"q\": \"x <|y|>\", \"b\": false, \"z\": null, \"n\": 2, \"list\": [1, \"a\"], \"obj\": {\"k\": \"v\"}}"}}
                ]}
            ]),
            json!({}),
        );
        assert!(t.contains(&format!("<|message|>{}<|eot|>", render_atem("a\"b<c>", &args))), "{t}");
    }

    #[test]
    fn the_atem_parser_reads_back_a_rendered_call_typed_from_the_schema() {
        let schemas = tool_schemas();
        let args: Map<String, Value> = serde_json::from_str(
            r#"{"city": "São Paulo\nBR", "days": 3, "metric": true, "ratio": 1.5, "tags": ["a", "b"], "detail": {"hourly": [1, 2]}}"#,
        )
        .unwrap();
        let written = render_atem("get_weather", &args);
        assert!(written.starts_with("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"));
        let block = &written[ATEM_OPEN.len()..written.len() - ATEM_CLOSE.len()];
        let call = parse_atem_call(block, &schemas).unwrap();
        assert_eq!(call.name, "get_weather");
        assert_eq!(serde_json::from_str::<Value>(&call.arguments).unwrap(), Value::Object(args));
        // a bare invoke (no wrapper) parses too, and the parameter names' attribute escapes are undone
        let bare = "<atem:invoke name=\"a&amp;b\"><atem:parameter name=\"k\">v</atem:parameter></atem:invoke>";
        let c = parse_atem_call(bare, &schemas).unwrap();
        assert_eq!(c.name, "a&b");
        assert_eq!(serde_json::from_str::<Value>(&c.arguments).unwrap(), json!({"k": "v"}));
        // a block with no invoke, or an invoke with an empty name, is not a call
        assert!(parse_atem_call("\nnot a call\n", &schemas).is_none());
        assert!(parse_atem_call("<atem:invoke name=\"\"></atem:invoke>", &schemas).is_none());
        // a string parameter stays a string even when it looks like JSON; an integer that is not one stays text
        let b = "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">12345</atem:parameter>\
                 <atem:parameter name=\"days\">three</atem:parameter></atem:invoke>";
        let c = parse_atem_call(b, &schemas).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&c.arguments).unwrap(), json!({"city": "12345", "days": "three"}));
        // with no schema the values keep their JSON types where they are JSON
        let c = parse_atem_call(b, &ToolSchemas::default()).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&c.arguments).unwrap(), json!({"city": 12345, "days": "three"}));
    }

    #[test]
    fn the_tool_splitter_round_trips_the_call_the_template_writes() {
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}, "detail": {"type": "object"}, "metric": {"type": "boolean"}}}}}]);

        let args = json!({"city": "São Paulo\nBR", "days": 3, "detail": {"hourly": [1, 2]}, "metric": true});
        let t = render(
            json!([
                {"role": "user", "content": "?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": args.to_string()}}
                ]}
            ]),
            json!({}),
        );
        // the call block as the template wrote it (the assistant tool-call message's body)
        let at = t.find(ATEM_OPEN).unwrap();
        let end = t.find(ATEM_CLOSE).unwrap() + ATEM_CLOSE.len();
        let written = &t[at..end];
        let schemas = ToolSchemas::from_request(&json!({"tools": tools})).unwrap();
        let mut split = fmt().tool_splitter(schemas);
        let (text, mut calls) = split.push(&format!("I will check.{written}"));
        let (rest, more) = split.finish();
        calls.extend(more);
        assert_eq!(format!("{text}{rest}"), "I will check.");
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(serde_json::from_str::<Value>(&calls[0].arguments).unwrap(), args);
        assert_eq!(fmt().tool_syntax().open, ATEM_OPEN);
        assert_eq!(fmt().tool_syntax().close, ATEM_CLOSE);
    }

    #[test]
    fn split_reply_reads_reasoning_content_and_tool_calls() {
        let full =
            "<|start|>assistant to=self<|message|>17*20=340, 17*3=51.<|eom|><|start|>assistant to=user<|message|>391<|eot|>";
        assert_eq!(
            split_reply(full),
            ParsedReply { reasoning: "17*20=340, 17*3=51.".into(), content: "391".into(), tool_calls: vec![] }
        );
        // thinking off (and the answer prefill): the reply has no header, it is all content
        assert_eq!(split_reply("391<|eot|>"), ParsedReply { content: "391".into(), ..Default::default() });
        assert_eq!(
            split_reply("<|start|>assistant to=user<|message|>391<|eot|>"),
            ParsedReply { content: "391".into(), ..Default::default() }
        );
        // a commentary update, then the tool call, then the answer: two blocks of content and one call
        let call =
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n\
                    </atem:invoke>\n</atem:function_calls>";
        let full = format!(
            "<|start|>assistant to=self<|message|>use the tool<|eom|>\
             <|start|>assistant to=commentary<|message|>checking<|eom|>\
             <|start|>assistant to=get_weather<|message|>{call}<|eom|>\
             <|start|>assistant to=user<|message|>It is 18C.<|eot|>"
        );
        let p = split_reply(&full);
        assert_eq!(p.reasoning, "use the tool");
        assert_eq!(p.content, "checkingIt is 18C.");
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].name, "get_weather");
        assert_eq!(serde_json::from_str::<Value>(&p.tool_calls[0].arguments).unwrap(), json!({"city": "Paris"}));
        // a call written straight in the answer body (skill: `to=user`) is parsed out of the content
        let p = split_reply(&format!("<|start|>assistant to=user<|message|>checking{call}done<|eot|>"));
        assert_eq!(p.content, "checkingdone");
        assert_eq!(p.tool_calls.len(), 1);
        // text with no markers at all is content
        assert_eq!(split_reply("plain answer"), ParsedReply { content: "plain answer".into(), ..Default::default() });
        // whitespace after the first block is content, not reasoning
        let p = split_reply("<|start|>assistant to=self<|message|>t<|eom|> x <|start|>assistant to=user<|message|>a<|eot|>");
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("t", " x a"));
    }

    // The fixture's ids for the Muse-Glimmer markers, after the mock tokenizer's 256 byte tokens and its 16 added tokens (256..=271).
    const START_ID: u32 = 272;
    const MESSAGE_ID: u32 = 273;
    const EOM_ID: u32 = 274;
    const EOT_ID: u32 = 275;

    /// A tokenizer carrying the four structural markers as special tokens (as the pack's does), assembled from the mock fixture.
    fn mini_tok(tag: &str) -> Tok {
        const MARKERS: [(u32, &str); 4] = [(START_ID, START), (MESSAGE_ID, MESSAGE), (EOM_ID, EOM), (EOT_ID, EOT)];
        let mut tok: Value = serde_json::from_str(include_str!("../../tests/fixtures/mock_model/tokenizer.json")).unwrap();
        let added = tok["added_tokens"].as_array_mut().unwrap();
        for (id, content) in MARKERS {
            added.push(json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
                "normalized": false, "special": true}));
        }
        let dir = std::env::temp_dir().join(format!("rexl3-muse-glimmer-mini-tok-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
        Tok::from_dir(&dir).unwrap()
    }

    /// The mock fixture's byte-level tokenizer with none of the family's markers added (a pack that predates them).
    fn bare_tok(tag: &str) -> Tok {
        let tok: Value = serde_json::from_str(include_str!("../../tests/fixtures/mock_model/tokenizer.json")).unwrap();
        let dir = std::env::temp_dir().join(format!("rexl3-muse-glimmer-bare-tok-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
        Tok::from_dir(&dir).unwrap()
    }

    /// ASCII text as the byte-level fixture's ids.
    fn text(s: &str) -> Vec<u32> {
        s.bytes().map(u32::from).collect()
    }

    /// Feed `ids` to the format's reply reader in chunks of `step` tokens, then finish: the reasoning, the content (through the tool
    /// splitter) and the reasoning-token count.
    fn read_reply(tok: &Tok, ids: &[u32], step: usize, starts_in_reasoning: bool) -> (ParsedReply, usize) {
        let mut reader = fmt()
            .reply_reader(tok, ReplyStart { starts_in_reasoning, skip_special: true, tools: true })
            .expect("the tokenizer has the markers");
        let mut split = fmt().tool_splitter(tool_schemas());
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        let mut push = |s: Split| {
            reasoning.push_str(&s.reasoning);
            let (t, mut c) = split.push(&s.content);
            content.push_str(&t);
            calls.append(&mut c);
        };
        for chunk in ids.chunks(step) {
            push(reader.push(tok, chunk));
        }
        push(reader.finish(tok));
        let (t, mut c) = split.finish();
        content.push_str(&t);
        calls.append(&mut c);
        (ParsedReply { reasoning, content, tool_calls: calls }, reader.reasoning_tokens())
    }

    #[test]
    fn the_reply_reader_reads_the_same_reply_as_the_text_splitter_whatever_the_chunking() {
        let tok = mini_tok("split");
        let full = format!(
            "<|start|>assistant to=self<|message|>17*20=340, 17*3=51.<|eom|>\
             <|start|>assistant to=user<|message|>391<|eot|>"
        );
        let ids = vec![
            vec![START_ID],
            text("assistant to=self"),
            vec![MESSAGE_ID],
            text("17*20=340, 17*3=51."),
            vec![EOM_ID, START_ID],
            text("assistant to=user"),
            vec![MESSAGE_ID],
            text("391"),
            vec![EOT_ID],
        ]
        .concat();
        let want = split_reply(&full);
        assert_eq!(want.reasoning, "17*20=340, 17*3=51.");
        assert_eq!(want.content, "391");
        for step in [1usize, 2, 3, 5, 8, ids.len()] {
            let (got, n) = read_reply(&tok, &ids, step, false);
            assert_eq!(got, want, "step {step}");
            assert!(n >= 23, "step {step}: the reasoning block's tokens are counted ({n})");
        }
        // the first token is the prompt's own `<|start|>assistant`: the reply's header is ` to=self` (no role word)
        let ids = vec![
            text(" to=self"),
            vec![MESSAGE_ID],
            text("t"),
            vec![EOM_ID],
            vec![START_ID],
            text("assistant to=user"),
            vec![MESSAGE_ID],
            text("a"),
            vec![EOT_ID],
        ]
        .concat();
        for step in [1usize, 4, ids.len()] {
            let (got, n) = read_reply(&tok, &ids, step, false);
            assert_eq!((got.reasoning.as_str(), got.content.as_str()), ("t", "a"), "step {step}");
            assert!(n > 0 && got.tool_calls.is_empty(), "step {step}");
        }
    }

    #[test]
    fn the_reply_reader_handles_the_answer_prefill_and_tool_calls() {
        let tok = mini_tok("prefill");
        // enable_thinking=false: the prompt already ends at `to=user<|message|>`; the reply is the answer and its end
        let ids = vec![text("391"), vec![EOT_ID]].concat();
        for step in [1usize, 2, ids.len()] {
            let (got, n) = read_reply(&tok, &ids, step, false);
            assert_eq!(got, ParsedReply { content: "391".into(), ..Default::default() }, "step {step}");
            assert_eq!(n, 0, "step {step}");
        }
        // a full to=user block, then a tool call in the next block, then the answer
        let call =
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n\
                    </atem:invoke>\n</atem:function_calls>";
        let ids = vec![
            vec![START_ID],
            text("assistant to=user"),
            vec![MESSAGE_ID],
            text("checking"),
            vec![EOM_ID, START_ID],
            text("assistant to=get_weather"),
            vec![MESSAGE_ID],
            text(call),
            vec![EOM_ID, START_ID],
            text("assistant to=user"),
            vec![MESSAGE_ID],
            text("18C"),
            vec![EOT_ID],
        ]
        .concat();
        for step in [1usize, 3, 7, ids.len()] {
            let (got, _) = read_reply(&tok, &ids, step, false);
            assert_eq!(got.content, "checking18C", "step {step}");
            assert_eq!(got.tool_calls.len(), 1, "step {step}: {got:?}");
            assert_eq!(got.tool_calls[0].name, "get_weather");
            assert_eq!(serde_json::from_str::<Value>(&got.tool_calls[0].arguments).unwrap(), json!({"city": "Paris"}));
        }
        // after `<|eot|>` the rest of the reply belongs to another turn and is dropped
        let ids = vec![
            vec![START_ID],
            text("assistant to=user"),
            vec![MESSAGE_ID],
            text("a"),
            vec![EOT_ID, START_ID],
            text("user"),
            vec![MESSAGE_ID],
            text("second turn"),
        ]
        .concat();
        let (got, _) = read_reply(&tok, &ids, 2, false);
        assert_eq!(got, ParsedReply { content: "a".into(), ..Default::default() });
    }

    #[test]
    fn the_reader_and_the_role_stops_are_the_family_s_markers() {
        let tok = mini_tok("stops");
        assert_eq!(fmt().reply_role_stops(&tok), vec![EOT_ID], "<|eot|> ends the reply, <|start|> and <|eom|> do not");
        assert_eq!(ROLE_STOP_TOKENS, [EOT]);
        assert!(!ROLE_STOP_TOKENS.contains(&START), "an assistant turn continues after <|eom|> with <|start|>");
        assert!(!ROLE_STOP_TOKENS.contains(&EOM) && !ROLE_STOP_TOKENS.contains(&MESSAGE));
        // skip_special_tokens=false asks for the raw text: no reader
        assert!(fmt().reply_reader(&tok, ReplyStart { starts_in_reasoning: false, skip_special: false, tools: true }).is_none());
        assert!(fmt().reply_reader(&tok, ReplyStart { starts_in_reasoning: false, skip_special: true, tools: true }).is_some());
        // a tokenizer with none of the markers has no reader (the server falls back to its text splitter)
        let bare = bare_tok("bare");
        assert!(fmt().reply_reader(&bare, ReplyStart { starts_in_reasoning: false, skip_special: true, tools: true }).is_none());
        assert!(fmt().reply_role_stops(&bare).is_empty());
    }

    #[test]
    fn the_bounded_render_refuses_a_prompt_over_its_limit() {
        let msgs = json!([{"role": "user", "content": "x".repeat(4096)}]);
        let kw = Map::new();
        assert!(fmt().render_bounded(&msgs, &kw, 128).is_err());
        assert!(fmt().render_bounded(&msgs, &kw, 1 << 20).is_ok());
    }

    #[test]
    fn media_is_served_and_placeholders_expand_to_the_merged_grid() {
        let img =
            json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]);
        // with image support on, the part is accepted; video and unknown parts are refused by name
        assert!(fmt().check_media(&img, true).is_ok());
        let e = fmt().check_media(&img, false).unwrap_err().message;
        assert!(e.contains("image_url") && e.contains("image support"), "{e}");
        assert!(fmt().check_media(&json!([{"role": "user", "content": "x"}]), false).is_ok());
        let video = json!([{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}]);
        let e = fmt().check_media(&video, true).unwrap_err().message;
        assert!(e.contains("video_url") && e.contains("not supported"), "{e}");
        assert!(fmt().serves_images());
        // the template renders one `<|patch|>` per image part, and place_images expands it to start + N + end
        let mut tok: Value = serde_json::from_str(include_str!("../../tests/fixtures/mock_model/tokenizer.json")).unwrap();
        let added = tok["added_tokens"].as_array_mut().unwrap();
        for (id, content) in
            [(272u32, START), (273, MESSAGE), (274, EOM), (275, EOT), (276, IMAGE_PATCH), (277, IMAGE_START), (278, IMAGE_END)]
        {
            added.push(json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
                "normalized": false, "special": true}));
        }
        let dir = std::env::temp_dir().join(format!("rexl3-muse-glimmer-media-tok-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
        let tok = Tok::from_dir(&dir).unwrap();
        let ids = vec![1u32, 276, 2, 276, 3];
        let empty = ();
        let e1 = crate::chat_format::EncodedRef { tokens: 2, merged: (1, 2), features: &empty };
        let e2 = crate::chat_format::EncodedRef { tokens: 4, merged: (2, 2), features: &empty };
        let (out, placed) = fmt().place_images(&tok, &ids, &[e1, e2]).unwrap();
        assert_eq!(out, vec![1, 277, 276, 276, 278, 2, 277, 276, 276, 276, 276, 278, 3]);
        assert_eq!(
            placed,
            vec![
                crate::chat_format::Placed { start: 2, tokens: 2, merged: (1, 2) },
                crate::chat_format::Placed { start: 7, tokens: 4, merged: (2, 2) },
            ]
        );
        let e3 = crate::chat_format::EncodedRef { tokens: 2, merged: (1, 2), features: &empty };
        let bad = fmt().place_images(&tok, &ids, &[e3]).unwrap_err();
        assert!(bad.message.contains("2 image placeholders") && bad.message.contains("1 images"), "{}", bad.message);
    }
}
