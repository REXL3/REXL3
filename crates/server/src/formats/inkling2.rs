//! The Inkling-2-Mini chat format (`inkling2_loop`): the upstream `chat_template.jinja`, rendered as the family's prompts, the reply's
//! reasoning and tool-call markers, and the tokens that end a reply.
//!
//! The conversation is `<|message_{user,model,system,tool}|>` turns of content blocks, each closed by `<|end_message|>`:
//! `<|content_text|>` text, `<|content_thinking|>` reasoning, `<|content_image|>` an image placeholder (`<|unused_200054|>`, the
//! engine splices the vision tower's features there; images are refused unless the server's vision is on), and for the model's tool calls `<|content_invoke_tool_json|>` followed by
//! `{"name": ..., "args": {...}}`. A tool result is a `<|message_tool|>NAME` turn. Each assistant turn ends with
//! `<|content_model_end_sampling|>`, the eos. The template has no generation prompt: a prompt ends at the last turn's
//! `<|end_message|>`, and the model opens its own turn with `<|message_model|>`.
//!
//! The template uses a `{% generation %}` block (an HF training-mask marker that renders its body unchanged). The engine's
//! template engine has no such tag, so [`strip_generation_tags`] turns each one into a comment with the same whitespace control.

use crate::api::{self, ApiError};
use crate::chat_format::{render_normalized, ChatFormat, FormatEntry, RenderedChat, ReplyReader, ReplyStart};
use crate::reasoning::Split;
use crate::reasoning_caps::{AliasTable, EffortLevel, Markers, ReasoningCapabilities, TemplateVar};
use crate::structured::OwnBlocks;
use crate::template::{ChatTemplate, TemplateError};
use crate::tokenizer::{StreamDecoder, Tok};
use crate::tools::{ToolCall, ToolSchemas, ToolSyntax};
use crate::vision;
use serde_json::{json, Map, Value};
use std::path::Path;

pub const ENTRY: FormatEntry =
    FormatEntry { id: "inkling2", names: &["Inkling2LoopForConditionalGeneration", "inkling2_loop"], open };

pub const MESSAGE_USER: &str = "<|message_user|>";
pub const MESSAGE_MODEL: &str = "<|message_model|>";
pub const MESSAGE_SYSTEM: &str = "<|message_system|>";
pub const MESSAGE_TOOL: &str = "<|message_tool|>";
pub const CONTENT_TEXT: &str = "<|content_text|>";
pub const CONTENT_IMAGE: &str = "<|content_image|>";
/// The image placeholder the template renders after `CONTENT_IMAGE` (token 200054); the engine splices the image features at it.
pub const IMAGE_PLACEHOLDER: &str = "<|unused_200054|>";
pub const CONTENT_THINKING: &str = "<|content_thinking|>";
pub const CONTENT_XML: &str = "<|content_xml|>";
pub const CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
pub const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub const CONTENT_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";
pub const END_MESSAGE: &str = "<|end_message|>";
pub const BEGIN_OF_TEXT: &str = "<|begin_of_text|>";

/// Role tokens (and the document start) that open a new turn. A reply that generates one of them has started a second turn, so it
/// ends there (`ChatFormat::reply_role_stops`). `<|message_model|>` is not among them: the model opens its own reply with it.
pub const ROLE_STOP_TOKENS: [&str; 4] = [MESSAGE_USER, MESSAGE_SYSTEM, MESSAGE_TOOL, BEGIN_OF_TEXT];

/// The template's `effort_map` names, in its order: `none` 0.0, `minimal` 0.1, `low` 0.2, `medium` 0.7, `high` 0.9, `xhigh` and `max`
/// 0.99. A request that names none gets the template's own 0.9 (`high`).
pub const EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// The template's `effort_map` values of [`EFFORTS`], in the same order. The template's default (`else 0.9` in `emit_thinking_effort`) is
/// the value of `high`.
pub const EFFORT_VALUES: [f64; 7] = [0.0, 0.1, 0.2, 0.7, 0.9, 0.99, 0.99];

/// The template's own default effort, when a request gives none.
pub const TEMPLATE_DEFAULT_EFFORT: f64 = 0.9;

/// The `X-Rexl3-Note` of a request that gives `chat_template_kwargs.enable_thinking`: the template has no thinking switch.
pub const ENABLE_THINKING_NOTE: &str =
    "chat_template_kwargs.enable_thinking has no effect for this model: its chat template has no \
     thinking switch; reasoning_effort sets how much it thinks (\"none\" asks for no thinking)";

/// The `X-Rexl3-Note` of a request that gives `chat_template_kwargs.preserve_thinking`: the template always renders a previous assistant
/// turn's `reasoning_content` as its thinking block, so history keeps the reasoning the client sends and drops what it leaves out.
pub const PRESERVE_THINKING_NOTE: &str =
    "chat_template_kwargs.preserve_thinking has no effect for this model: its chat template always \
     renders the reasoning_content a previous turn carries (leave it out to drop it)";

/// The system line the template renders the effort in: `<|message_system|><|content_text|>Thinking effort level: X<|end_message|>`.
pub const EFFORT_LINE: &str = "<|message_system|><|content_text|>Thinking effort level: ";

/// Inkling-2-Mini's reasoning controls. The model opens its own reasoning block (`<|message_model|><|content_thinking|>`), so no prompt
/// ends inside one: whether a prompt asks for reasoning is read from its effort line ([`Inkling2Format::prompt_asks_reasoning`]), and the
/// reply is read from its token ids ([`InklingReply`]). The template thinks by default (effort 0.9). There is no thinking switch (the
/// template reads none) and no reasoning budget (the reply's reasoning is not a block the prompt opens, so the engine has nothing to close).
/// The effort is one of the template's level names, as top-level `reasoning_effort` or `chat_template_kwargs.reasoning_effort`; a request
/// that names none gets the template's 0.9 (`high`), or the server's `--default-reasoning-effort LEVEL`. The template also takes a number
/// in [0, 0.99]; the request path takes level names only (its effort controls are names), so a number is refused.
pub fn reasoning_capabilities() -> ReasoningCapabilities {
    ReasoningCapabilities {
        reasons: true,
        markers: Some(Markers::new(CONTENT_THINKING, END_MESSAGE)),
        switch: None,
        template_thinks_by_default: true,
        variables: vec![
            TemplateVar::one_of("reasoning_effort", &EFFORTS).choice().default_value(json!(TEMPLATE_DEFAULT_EFFORT)),
            // generic clients send these; the template reads neither, so they are accepted, passed through (they render nothing) and noted
            TemplateVar::boolean("enable_thinking").inert_with_note(ENABLE_THINKING_NOTE),
            TemplateVar::boolean("preserve_thinking").inert_with_note(PRESERVE_THINKING_NOTE),
        ],
        // each level hands the template its own name (`effort_map` maps it). Every level thinks, `none` (0.0) included: the source card
        // says "Setting reasoning effort to its minimum does not fully disable reasoning" (SOURCE_MODEL_CARD.md), and the model wrote a
        // thinking block at `none` on GB10, so no level promises a reply without one
        levels: EFFORTS
            .iter()
            .zip(EFFORT_VALUES)
            .map(|(&e, v)| EffortLevel::new(e, true).sets("reasoning_effort", e).value(v))
            .collect(),
        budget: false,
        // top-level `reasoning_effort` and `chat_template_kwargs.reasoning_effort` (`max_reasoning_tokens` is dropped: no budget)
        aliases: vec![AliasTable::openai()],
    }
}

fn open(dir: &Path) -> Result<Box<dyn ChatFormat>, String> {
    let src = std::fs::read_to_string(dir.join("chat_template.jinja")).map_err(|e| format!("chat_template.jinja: {e}"))?;
    let mut f = Inkling2Format::new(&src).map_err(|e| e.to_string())?;
    f.template.read_special_tokens(dir)?;
    Ok(Box::new(f))
}

/// Replace every `{% generation %}` and `{% endgeneration %}` tag (with or without `-` whitespace control) by a comment that keeps the
/// same whitespace control: `{#- -#}` for `{%- ... -%}`, `{# #}` for `{% ... %}`. Any other tag is left as it is.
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

/// The format of one Inkling-2-Mini model folder: its chat template, rendered by the engine's template engine.
pub struct Inkling2Format {
    template: ChatTemplate,
}

impl Inkling2Format {
    pub fn new(template_source: &str) -> Result<Self, TemplateError> {
        Ok(Self { template: ChatTemplate::new(&strip_generation_tags(template_source))? })
    }
}

/// What stays a control token inside message data: nothing. Every marker of this format is a special token that the model generates
/// and a client receives as structure (the reply is read from its ids), so no marker comes back as text in an assistant message.
pub const DATA_POLICY: crate::chat_data::DataPolicy = crate::chat_data::DataPolicy { assistant: &[], everywhere: &[] };

impl ChatFormat for Inkling2Format {
    fn id(&self) -> &'static str {
        ENTRY.id
    }

    fn render(&self, messages: &Value, kwargs: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        let text = render_normalized(&self.template, messages, kwargs)?;
        let starts_in_reasoning = self.starts_in_reasoning(&text);
        Ok(RenderedChat { text, starts_in_reasoning })
    }

    /// A bounded render: admission requires one (`ChatFormat::render_bounded`).
    fn render_bounded(
        &self,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Result<RenderedChat, TemplateError> {
        crate::template::with_render_limit(max_bytes, || self.render(messages, kwargs))
    }

    /// A prompt is inside a reasoning block only when it ends on the open `<|content_thinking|>` marker (the template never does this;
    /// a prefilled reply can).
    fn starts_in_reasoning(&self, prompt: &str) -> bool {
        prompt.ends_with(CONTENT_THINKING)
    }

    /// Message data is encoded as text (`chat_data`): a request with no control-token spelling in it encodes as before.
    fn encode_chat(
        &self,
        tok: &Tok,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Option<Result<(Vec<u32>, bool), ApiError>> {
        Some(crate::chat_data::encode_template_chat(tok, &self.template, &DATA_POLICY, messages, kwargs, max_bytes, |t| {
            self.starts_in_reasoning(t)
        }))
    }

    /// Reasoning closes with `<|end_message|>`, which ends every block in this format.
    fn reasoning_close(&self) -> &'static str {
        END_MESSAGE
    }

    fn reasoning_capabilities(&self) -> Option<ReasoningCapabilities> {
        Some(reasoning_capabilities())
    }

    fn chat_template(&self) -> Option<&ChatTemplate> {
        Some(&self.template)
    }

    /// The prompt asks for reasoning when its effort line is above 0 (`Thinking effort level: 0` is effort `none`). The template renders
    /// the line once, after the leading system turns; this reads the first one (the check's probe renders a single user turn).
    fn prompt_asks_reasoning(&self, rendered: &RenderedChat) -> bool {
        if rendered.starts_in_reasoning {
            return true;
        }
        let Some(at) = rendered.text.find(EFFORT_LINE) else { return false };
        let rest = &rendered.text[at + EFFORT_LINE.len()..];
        // any effort, 0 included, may think (the card: the minimum does not fully disable reasoning)
        let level = rest.split(END_MESSAGE).next().unwrap_or("").trim();
        level.parse::<f64>().is_ok_and(|v| v >= 0.0)
    }

    /// Every block of the reply is marked by special tokens, which `skip_special_tokens` removes from the text: the reply is read from
    /// its ids ([`InklingReply`]). With `skip_special_tokens: false` the client asked for the raw text, markers included: no reader,
    /// the whole reply is content as written.
    fn reply_reader(&self, tok: &Tok, start: ReplyStart) -> Option<Box<dyn ReplyReader>> {
        if !start.skip_special {
            return None;
        }
        InklingReply::new(tok, start).map(|r| Box::new(r) as Box<dyn ReplyReader>)
    }

    /// The model opens each block itself: its reasoning with `<|message_model|><|content_thinking|>`, its answer with
    /// `<|message_model|><|content_text|>`. Every marker but the close ends a reasoning block for [`InklingReply`].
    fn own_blocks(&self, tok: &Tok) -> Option<OwnBlocks> {
        let ids = Ids::of(tok)?;
        let answer = vec![ids.model, tok.token_to_id(CONTENT_TEXT)?];
        let breaks = [ids.model, ids.thinking, ids.tool_json].into_iter().chain(ids.text).collect();
        Some(OwnBlocks { think: vec![ids.model, ids.thinking], answer, breaks })
    }

    /// A tool call is `<|content_invoke_tool_json|>{"name": ..., "args": {...}}<|end_message|>`. The model writes the function's name
    /// before the marker (`<|message_model|>NAME<|content_invoke_tool_json|>`); the reply reader drops that header and hands the
    /// splitter the call block with its markers (the call's name is the JSON's).
    fn tool_syntax(&self) -> ToolSyntax {
        ToolSyntax { open: CONTENT_INVOKE_TOOL_JSON, close: END_MESSAGE, parse: parse_invoke, bare: None }
    }

    /// The generated role tokens that open a new turn end the reply. The ids come from the tokenizer by name.
    fn reply_role_stops(&self, tok: &Tok) -> Vec<u32> {
        ROLE_STOP_TOKENS.iter().filter_map(|t| tok.token_to_id(t)).collect()
    }

    /// Image parts are accepted only when the server's vision is on (`allow_images`); the rest are refused as before.
    fn check_media(&self, messages: &Value, allow_images: bool) -> Result<(), ApiError> {
        api::refuse_media(messages, allow_images)
    }

    fn is_image_part(&self, part: &Value) -> bool {
        vision::is_image_part(part)
    }

    /// The `<|unused_200054|>` token the template renders once per image; the engine splices the image's features there.
    fn image_placeholder(&self, tok: &Tok) -> Result<(u32, &'static str), String> {
        let id = tok.token_to_id(IMAGE_PLACEHOLDER).ok_or("tokenizer has no image placeholder")?;
        Ok((id, IMAGE_PLACEHOLDER))
    }

    fn serves_images(&self) -> bool {
        true
    }
}

/// What a block of the reply is, by the content marker that opens it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Block {
    /// `<|content_thinking|>`: reasoning.
    Thinking,
    /// `<|content_text|>` (and `<|content_tool_error|>`, `<|content_invoke_tool_text|>`, `<|content_xml|>`, `<|content_image|>`, which the
    /// tokenizer's `response_template` also reads as content): the answer.
    Text,
    /// `<|content_invoke_tool_json|>`: one tool call's JSON.
    ToolJson,
}

/// Where the reader is in the reply's grammar (the tokenizer config's `response_template`): a block is an optional
/// `<|message_model|>HEADER` (the header is the function name before a tool call, empty otherwise), a content marker, the block's text
/// and `<|end_message|>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum At {
    /// Between blocks. Text here (a reply that writes no markers) is content.
    Between,
    /// After `<|message_model|>`, before the content marker: the header's text is held, and dropped when a content marker follows.
    Header,
    In(Block),
}

/// The structural token ids, from the tokenizer by name.
#[derive(Clone, Debug)]
struct Ids {
    model: u32,
    end: u32,
    thinking: u32,
    tool_json: u32,
    /// The markers that open a content block.
    text: Vec<u32>,
}

impl Ids {
    fn of(tok: &Tok) -> Option<Self> {
        let id = |t: &str| tok.token_to_id(t);
        Some(Self {
            model: id(MESSAGE_MODEL)?,
            end: id(END_MESSAGE)?,
            thinking: id(CONTENT_THINKING)?,
            tool_json: id(CONTENT_INVOKE_TOOL_JSON)?,
            text: [CONTENT_TEXT, CONTENT_TOOL_ERROR, CONTENT_INVOKE_TOOL_TEXT, CONTENT_XML, CONTENT_IMAGE]
                .iter()
                .filter_map(|t| id(t))
                .collect(),
        })
    }
}

/// Reads an Inkling-2-Mini reply from its token ids: `<|message_model|><|content_thinking|>THINKING<|end_message|>` blocks become
/// `reasoning_content`, `<|message_model|><|content_text|>ANSWER<|end_message|>` blocks become `content`, and a block's
/// `<|message_model|>` header (the function name the model writes before a tool call) is never shown. Blocks repeat and their texts are
/// joined as they come. Every other special token (the eos, a role token that ends the reply) is decoded as `skip_special_tokens` does:
/// to nothing. The reasoning tokens are the thinking blocks' tokens, their header and both markers included.
///
/// A tool call block (`<|message_model|>NAME<|content_invoke_tool_json|>{"name": ..., "args": {...}}<|end_message|>`) goes to `content`
/// without its header: when the request offers tools, as `<|content_invoke_tool_json|>JSON<|end_message|>`, which the format's tool
/// splitter turns into a call; when it offers none, as the JSON alone (what `skip_special_tokens` would show).
pub struct InklingReply {
    ids: Ids,
    at: At,
    /// Decodes the current run of text tokens (a block's text never splits a character: a marker flushes it).
    dec: StreamDecoder,
    /// The text of a header not yet known to be one.
    header: String,
    /// Tokens of the current header, `<|message_model|>` included (counted as reasoning when a thinking block follows).
    header_tokens: usize,
    reasoning_tokens: usize,
    /// The request offers tools: a call block keeps its markers for the tool splitter.
    tools: bool,
}

impl InklingReply {
    /// `None` when the tokenizer lacks one of the structural markers (not an Inkling-2 tokenizer).
    pub fn new(tok: &Tok, start: ReplyStart) -> Option<Self> {
        Some(Self {
            ids: Ids::of(tok)?,
            at: if start.starts_in_reasoning { At::In(Block::Thinking) } else { At::Between },
            dec: StreamDecoder::new(true),
            header: String::new(),
            header_tokens: 0,
            reasoning_tokens: 0,
            tools: start.tools,
        })
    }

    fn structural(&self, id: u32) -> bool {
        id == self.ids.model
            || id == self.ids.end
            || id == self.ids.thinking
            || id == self.ids.tool_json
            || self.ids.text.contains(&id)
    }

    /// Route decoded text to where the reader is.
    fn emit(&mut self, text: &str, out: &mut Split) {
        if text.is_empty() {
            return;
        }
        match self.at {
            At::Header => self.header.push_str(text),
            At::In(Block::Thinking) => out.reasoning.push_str(text),
            At::Between | At::In(Block::Text) | At::In(Block::ToolJson) => out.content.push_str(text),
        }
    }

    /// The decoder's held-back bytes belong to the text before a marker.
    fn flush(&mut self, tok: &Tok, out: &mut Split) {
        let rest = std::mem::replace(&mut self.dec, StreamDecoder::new(true)).finish(tok);
        self.emit(&rest, out);
    }

    /// A held header that no content marker followed was text after all.
    fn release_header(&mut self, out: &mut Split) {
        let h = std::mem::take(&mut self.header);
        self.header_tokens = 0;
        out.content.push_str(&h);
    }

    fn open(&mut self, block: Block, out: &mut Split) {
        self.header.clear(); // the header (a function name, or nothing) is not shown
        match block {
            Block::Thinking => self.reasoning_tokens += self.header_tokens + 1,
            Block::ToolJson if self.tools => out.content.push_str(CONTENT_INVOKE_TOOL_JSON),
            _ => {}
        }
        self.header_tokens = 0;
        self.at = At::In(block);
    }

    fn marker(&mut self, id: u32, out: &mut Split) {
        if id == self.ids.model {
            if self.at == At::Header {
                self.release_header(out);
            }
            self.at = At::Header;
            self.header_tokens = 1;
        } else if id == self.ids.thinking {
            self.open(Block::Thinking, out);
        } else if id == self.ids.tool_json {
            self.open(Block::ToolJson, out);
        } else if self.ids.text.contains(&id) {
            self.open(Block::Text, out);
        } else if id == self.ids.end {
            match self.at {
                At::In(Block::Thinking) => self.reasoning_tokens += 1,
                At::In(Block::ToolJson) if self.tools => out.content.push_str(END_MESSAGE),
                At::Header => self.release_header(out),
                _ => {}
            }
            self.at = At::Between;
        }
    }
}

impl ReplyReader for InklingReply {
    fn push(&mut self, tok: &Tok, ids: &[u32]) -> Split {
        let mut out = Split::default();
        let mut run = 0;
        while run < ids.len() {
            let end = ids[run..].iter().position(|&t| self.structural(t)).map_or(ids.len(), |i| run + i);
            if end > run {
                let text_ids = &ids[run..end];
                match self.at {
                    At::In(Block::Thinking) => self.reasoning_tokens += text_ids.len(),
                    At::Header => self.header_tokens += text_ids.len(),
                    _ => {}
                }
                let piece = self.dec.push(tok, text_ids);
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
        if self.at == At::Header {
            self.release_header(&mut out);
        }
        out
    }

    fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }
}

/// The JSON a tool call holds between its markers: `{"name": NAME, "args": {...}}`. `None` when it is not one (no name, or `args`
/// is not an object): then the text is not a call.
pub fn parse_invoke(block: &str, _schemas: &ToolSchemas) -> Option<ToolCall> {
    let v: Value = serde_json::from_str(block.trim()).ok()?;
    let name = v.get("name")?.as_str()?.trim();
    let args = v.get("args")?;
    if name.is_empty() || !args.is_object() {
        return None;
    }
    Some(ToolCall { name: name.to_string(), arguments: args.to_string() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The upstream `chat_template.jinja` of `thinkingmachines/Inkling-2-Mini` @ `6e7c8248f75265bdd4fbab5273304243b5d8c2cb`, verbatim
    /// (copied from the checkpoint file, not retyped; the HTTP tests in `tests/inkling2_reply.rs` serve the same file).
    pub const TEMPLATE: &str = include_str!("../../tests/fixtures/inkling2_chat_template.jinja");

    fn fmt() -> Inkling2Format {
        Inkling2Format::new(TEMPLATE).unwrap()
    }

    fn render(messages: Value, kwargs: Value) -> String {
        let kw = kwargs.as_object().cloned().unwrap_or_default();
        fmt().render(&messages, &kw).unwrap().text
    }

    #[test]
    fn the_entry_is_registered_for_the_architecture_and_the_model_type() {
        assert_eq!(ENTRY.id, "inkling2");
        assert_eq!(ENTRY.names, &["Inkling2LoopForConditionalGeneration", "inkling2_loop"]);
        assert!(crate::chat_format::FormatRegistry::new(&[ENTRY]).is_ok());
    }

    #[test]
    fn the_generation_tags_become_comments_with_the_same_whitespace_control() {
        assert_eq!(strip_generation_tags("a{%- generation -%}b{%- endgeneration -%}c"), "a{#- -#}b{#- -#}c");
        assert_eq!(strip_generation_tags("x{% generation %}y{%endgeneration%}z"), "x{# #}y{# #}z");
        // other tags are untouched, and the template has exactly the one pair
        assert_eq!(strip_generation_tags("{% if a %}{{ b }}{% endif %}"), "{% if a %}{{ b }}{% endif %}");
        assert_eq!(TEMPLATE.matches("{%- generation -%}").count(), 1);
        assert_eq!(TEMPLATE.matches("{%- endgeneration -%}").count(), 1);
        assert!(!strip_generation_tags(TEMPLATE).contains("generation -%}"));
    }

    #[test]
    fn a_single_user_turn_gets_the_thinking_effort_line_first() {
        let s = render(json!([{"role": "user", "content": "hi"}]), json!({}));
        assert_eq!(
            s,
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
             <|message_user|><|content_text|>hi<|end_message|>"
        );
    }

    #[test]
    fn a_system_turn_comes_first_and_the_effort_line_follows_it() {
        let s = render(json!([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]), json!({}));
        assert_eq!(
            s,
            "<|message_system|><|content_text|>be brief<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
             <|message_user|><|content_text|>hi<|end_message|>"
        );
    }

    #[test]
    fn reasoning_effort_is_a_named_level_or_a_number_in_range() {
        let msgs = json!([{"role": "user", "content": "hi"}]);
        let effort = |e: Value| render(msgs.clone(), json!({"reasoning_effort": e}));
        assert!(effort(json!("low")).starts_with("<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"));
        assert!(effort(json!("none")).starts_with("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"));
        assert!(effort(json!("max")).contains("Thinking effort level: 0.99<|end_message|>"));
        assert!(effort(json!(0.5)).contains("Thinking effort level: 0.5<|end_message|>"));
        let e = fmt()
            .render(&msgs, json!({"reasoning_effort": 1.5}).as_object().unwrap())
            .expect_err("an effort out of range is refused");
        assert!(e.to_string().contains("reasoning_effort must be in [0.0, 0.99]"), "{e}");
        let e = fmt().render(&msgs, json!({"reasoning_effort": "huge"}).as_object().unwrap()).err().unwrap();
        assert!(e.to_string().contains("Unknown reasoning_effort: huge"), "{e}");
    }

    #[test]
    fn tools_are_declared_in_a_system_turn_with_sorted_compact_json() {
        let tools = json!([{"type": "function", "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        }}]);
        let s = render(json!([{"role": "user", "content": "hi"}]), json!({"tools": tools}));
        assert_eq!(
            s,
            "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Get weather\",\"name\":\"get_weather\",\
             \"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},\"type\":\"function\"}]\
             <|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
             <|message_user|><|content_text|>hi<|end_message|>"
        );
    }

    #[test]
    fn an_assistant_turn_writes_its_thinking_then_its_text_then_the_end_of_sampling() {
        let s = render(
            json!([
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "answer", "reasoning_content": "think"}
            ]),
            json!({}),
        );
        assert!(
            s.ends_with(
                "<|message_model|><|content_thinking|>think<|end_message|>\
                 <|message_model|><|content_text|>answer<|end_message|><|content_model_end_sampling|>"
            ),
            "{s}"
        );
    }

    #[test]
    fn a_tool_call_and_its_result_round_trip_through_the_template() {
        let s = render(
            json!([
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "18C"}
            ]),
            json!({}),
        );
        assert_eq!(
            s,
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
             <|message_user|><|content_text|>weather?<|end_message|>\
             <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>\
             <|content_model_end_sampling|>\
             <|message_tool|>get_weather<|content_text|>18C<|end_message|>"
        );
    }

    #[test]
    fn an_unknown_role_and_an_audio_part_are_refused_by_the_template() {
        let e = fmt().render(&json!([{"role": "robot", "content": "x"}]), &Map::new()).err().unwrap();
        assert!(e.to_string().contains("Unknown message role: robot"), "{e}");
        let e = fmt()
            .render(&json!([{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]), &Map::new())
            .err()
            .unwrap();
        assert!(e.to_string().contains("does not accept audio"), "{e}");
    }

    #[test]
    fn the_bounded_render_refuses_a_prompt_over_its_limit() {
        let msgs = json!([{"role": "user", "content": "x".repeat(4096)}]);
        let kw = Map::new();
        assert!(fmt().render_bounded(&msgs, &kw, 128).is_err());
        assert!(fmt().render_bounded(&msgs, &kw, 1 << 20).is_ok());
    }

    #[test]
    fn a_prompt_starts_in_reasoning_only_on_an_open_thinking_marker() {
        let f = fmt();
        assert!(f.starts_in_reasoning("<|message_model|><|content_thinking|>"));
        assert!(!f.starts_in_reasoning("<|message_user|><|content_text|>hi<|end_message|>"));
        assert!(!f.starts_in_reasoning("<|content_text|>"));
        assert_eq!(f.reasoning_close(), "<|end_message|>");
    }

    #[test]
    fn images_are_refused_without_vision_and_served_with_it_and_render_the_placeholder() {
        let f = fmt();
        let with_image = json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]);
        assert!(f.check_media(&with_image, false).is_err());
        assert!(f.check_media(&with_image, true).is_ok());
        assert!(f.serves_images());
        // the template itself places the placeholder, for the record
        let s = render(json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]), json!({}));
        assert!(s.contains("<|content_image|><|unused_200054|><|end_message|>"), "{s}");
    }

    #[test]
    fn the_tool_syntax_is_the_json_invoke_block_closed_by_end_of_message() {
        let syn = fmt().tool_syntax();
        assert_eq!((syn.open, syn.close), ("<|content_invoke_tool_json|>", "<|end_message|>"));
    }

    #[test]
    fn a_tool_block_parses_to_its_name_and_its_arguments() {
        let s = ToolSchemas::from_request(&json!({"tools": [{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]}))
        .unwrap();
        let call = parse_invoke(r#"{"name":"get_weather","args":{"city":"Paris"}}"#, &s).unwrap();
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.arguments, r#"{"city":"Paris"}"#);
        assert!(parse_invoke(r#"{"name":"get_weather","args":"Paris"}"#, &s).is_none(), "args must be an object");
        assert!(parse_invoke(r#"{"name":"","args":{}}"#, &s).is_none(), "an empty name is not a call");
        assert!(parse_invoke(r#"{"args":{}}"#, &s).is_none(), "a block without a name is not a call");
        assert!(parse_invoke("not json", &s).is_none());
    }

    #[test]
    fn the_splitter_turns_a_marked_block_into_a_call_and_keeps_the_text_around_it() {
        let schemas = ToolSchemas::from_request(&json!({"tools": [{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]}))
        .unwrap();
        let mut splitter = crate::tools::ToolSplitter::with_syntax(schemas, fmt().tool_syntax());
        let (text, calls) = splitter
            .push("Checking.<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>");
        let (tail, more) = splitter.finish();
        assert_eq!(calls.len() + more.len(), 1, "one call");
        let call = calls.into_iter().chain(more).next().unwrap();
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.arguments, r#"{"city":"Paris"}"#);
        assert!(text.starts_with("Checking."), "{text:?}");
        assert!(tail.is_empty() || !tail.contains("get_weather\"}"), "{tail:?}");
    }

    #[test]
    fn the_role_tokens_that_end_a_reply_are_the_four_that_open_a_turn() {
        assert_eq!(ROLE_STOP_TOKENS, ["<|message_user|>", "<|message_system|>", "<|message_tool|>", "<|begin_of_text|>"]);
        assert!(!ROLE_STOP_TOKENS.contains(&MESSAGE_MODEL), "the model opens its own reply");
        assert!(!ROLE_STOP_TOKENS.contains(&END_MESSAGE));
        assert!(!ROLE_STOP_TOKENS.contains(&CONTENT_MODEL_END_SAMPLING), "that one is the eos");
    }

    /// The load-time check of the declared reasoning capabilities, run on the template with the pack's marker ids.
    fn support() -> crate::reasoning_caps::ReasoningSupport {
        use crate::reasoning_caps::{derive, TemplateFacts};
        let f = fmt();
        let t = f.chat_template().expect("the format exposes its template");
        let messages = json!([{"role": "user", "content": "hi"}]);
        let probe =
            |k: &Map<String, Value>| f.render(&messages, k).map(|r| f.prompt_asks_reasoning(&r)).map_err(|e| e.to_string());
        let ids = |t: &str| match t {
            CONTENT_THINKING => Some(200_008),
            END_MESSAGE => Some(200_010),
            _ => None,
        };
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
        assert!(s.caps.reasons && s.caps.template_thinks_by_default, "the template's default effort 0.9 thinks");
        assert_eq!((s.open_id, s.close_id), (Some(200_008), Some(200_010)));
        assert!(s.caps.switch.is_none(), "the template reads no thinking switch");
        assert!(!s.caps.budget, "no reasoning budget: the prompt never opens the block the engine would close");
        assert_eq!(s.caps.kwarg_names(), vec!["reasoning_effort", "enable_thinking", "preserve_thinking"]);
        assert!(s.caps.var("enable_thinking").is_some_and(|v| v.role == crate::reasoning_caps::VarRole::Inert));
        assert_eq!(s.caps.level_names(), EFFORTS.to_vec(), "every level holds on the template");
        assert_eq!(s.caps.top_level_names(), vec!["reasoning_effort"], "max_reasoning_tokens is not offered");
        assert!(s.caps.level("none").unwrap().thinks && s.caps.level("low").unwrap().thinks);
    }

    /// What a request renders under the checked capabilities and a server default.
    fn rendered(body: Value, default: crate::reasoning_controls::DefaultThinking) -> Result<String, String> {
        let caps = support().caps;
        let kw = crate::reasoning_controls::resolve(&body, &caps, default).map_err(|e| format!("{e:?}"))?.kwargs;
        fmt().render(&json!([{"role": "user", "content": "hi"}]), &kw).map(|r| r.text).map_err(|e| e.to_string())
    }

    fn effort_line(s: &str) -> &str {
        let at = s.find(EFFORT_LINE).expect("an effort line") + EFFORT_LINE.len();
        s[at..].split(END_MESSAGE).next().unwrap()
    }

    #[test]
    fn every_level_renders_its_effort_line_through_either_field() {
        use crate::reasoning_controls::DefaultThinking::Off;
        for (level, line) in [
            ("none", "0"),
            ("minimal", "0.1"),
            ("low", "0.2"),
            ("medium", "0.7"),
            ("high", "0.9"),
            ("xhigh", "0.99"),
            ("max", "0.99"),
        ] {
            let top = rendered(json!({"reasoning_effort": level}), Off).unwrap();
            assert_eq!(effort_line(&top), line, "{level}");
            let kw = rendered(json!({"chat_template_kwargs": {"reasoning_effort": level}}), Off).unwrap();
            assert_eq!(kw, top, "{level}: the kwarg and the top-level field render the same");
            let both = rendered(json!({"reasoning_effort": level, "chat_template_kwargs": {"reasoning_effort": level}}), Off);
            assert_eq!(both.unwrap(), top);
        }
        let e =
            rendered(json!({"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "high"}}), Off).unwrap_err();
        assert!(e.contains("give one"), "{e}");
        let e = rendered(json!({"reasoning_effort": "huge"}), Off).unwrap_err();
        assert!(e.contains("must be one of none, minimal, low, medium, high, xhigh, max"), "{e}");
        // the template takes a number too, but the request path's effort is a level name
        let e = rendered(json!({"reasoning_effort": 0.5}), Off).unwrap_err();
        assert!(e.contains("must be one of"), "{e}");
        let e = rendered(json!({"max_reasoning_tokens": 64}), Off).unwrap_err();
        assert!(e.contains("max_reasoning_tokens is not supported"), "{e}");
        let e = rendered(json!({"chat_template_kwargs": {"enable_thinking": "no"}}), Off).unwrap_err();
        assert!(e.contains("chat_template_kwargs.enable_thinking must be a boolean"), "{e}");
    }

    #[test]
    fn enable_and_preserve_thinking_are_accepted_render_nothing_and_are_noted() {
        use crate::reasoning_controls::{thinking_ignored, DefaultThinking::Off};
        let caps = support().caps;
        let plain = rendered(json!({}), Off).unwrap();
        let low = rendered(json!({"reasoning_effort": "low"}), Off).unwrap();
        for (var, note) in [("enable_thinking", ENABLE_THINKING_NOTE), ("preserve_thinking", PRESERVE_THINKING_NOTE)] {
            for v in [true, false] {
                let body = json!({"chat_template_kwargs": {var: v}});
                assert_eq!(rendered(body.clone(), Off).unwrap(), plain, "{var}={v} renders nothing");
                assert_eq!(thinking_ignored(&body, &caps, false).as_deref(), Some(note), "{var}={v}");
                // with an effort it changes nothing either: the effort still applies
                let with = json!({"reasoning_effort": "low", "chat_template_kwargs": {var: v}});
                assert_eq!(rendered(with, Off).unwrap(), low, "{var}={v} with an effort");
            }
        }
        let both = json!({"chat_template_kwargs": {"enable_thinking": false, "preserve_thinking": true}});
        assert_eq!(thinking_ignored(&both, &caps, false), Some(format!("{ENABLE_THINKING_NOTE}; {PRESERVE_THINKING_NOTE}")));
        assert_eq!(thinking_ignored(&json!({"reasoning_effort": "low"}), &caps, false), None, "no note without them");
        // the note must be a valid HTTP header value
        assert!(ENABLE_THINKING_NOTE
            .chars()
            .chain(PRESERVE_THINKING_NOTE.chars())
            .all(|c| c.is_ascii() && !c.is_ascii_control()));
    }

    #[test]
    fn the_level_values_are_the_templates_effort_map_and_its_default_is_high() {
        // the template's own map, read from its source, against the declared values
        let src = TEMPLATE;
        let map = src.split("effort_map = {").nth(1).unwrap().split('}').next().unwrap();
        for (name, v) in EFFORTS.iter().zip(EFFORT_VALUES) {
            assert!(
                map.contains(&format!("\"{name}\": {v:?}")) || map.contains(&format!("\"{name}\": {v}")),
                "{name} {v}: {map}"
            );
        }
        assert!(src.contains("else 0.9 -%}"), "the template's default");
        for (level, line) in EFFORTS.iter().zip(["0", "0.1", "0.2", "0.7", "0.9", "0.99", "0.99"]) {
            let r = rendered(json!({"reasoning_effort": level}), crate::reasoning_controls::DefaultThinking::Off).unwrap();
            assert_eq!(effort_line(&r), line, "{level}");
        }
    }

    #[test]
    fn the_effective_default_is_high_at_09_from_the_template_unless_the_server_sets_one() {
        use crate::reasoning_controls::{default_effort, effective_default, DefaultThinking};
        let caps = support().caps;
        for d in [DefaultThinking::Off, DefaultThinking::Template] {
            let e = effective_default(&caps, d);
            assert_eq!(
                (e.thinks, e.level.as_deref(), e.value.clone(), e.source),
                (true, Some("high"), Some(json!(0.9)), "template")
            );
            assert_eq!(e.log_fields(), " thinks=true level=high effort_value=0.9 source=template");
        }
        assert_eq!(
            crate::reasoning_controls::defaults_log_line(&caps, DefaultThinking::Off),
            "rexl3 event=reasoning_defaults default_thinking=off default_effort=- thinks=true level=high effort_value=0.9 source=template"
        );
        let low = effective_default(&caps, default_effort(&caps, "low").unwrap());
        assert_eq!(low.log_fields(), " thinks=true level=low effort_value=0.2 source=--default-reasoning-effort");
        let none = effective_default(&caps, default_effort(&caps, "none").unwrap());
        assert_eq!(none.log_fields(), " thinks=true level=none effort_value=0.0 source=--default-reasoning-effort");
        // /v1/models says the same
        let exp = support().exposure(DefaultThinking::Off);
        assert_eq!(
            exp["default"],
            json!({"template_thinks": true, "server": "off", "thinks": true, "level": "high", "effort_value": 0.9, "source": "template"})
        );
        assert_eq!(exp["levels"][4]["value"], json!(0.9));
    }

    #[test]
    fn a_request_that_names_no_effort_gets_the_templates_high_unless_the_server_sets_one() {
        use crate::reasoning_controls::{default_effort, default_thinks, DefaultThinking};
        let caps = support().caps;
        // `--default-thinking off` (the server's default) and `template` insert nothing: the template's own 0.9
        for d in [DefaultThinking::Off, DefaultThinking::Template] {
            assert_eq!(effort_line(&rendered(json!({}), d).unwrap()), "0.9", "{}", d.name());
            assert!(default_thinks(&caps, d), "{}", d.name());
        }
        // `--default-reasoning-effort LEVEL` takes any level; a request that names one keeps its own
        let low = default_effort(&caps, "low").unwrap();
        assert_eq!(effort_line(&rendered(json!({}), low).unwrap()), "0.2");
        assert_eq!(effort_line(&rendered(json!({"reasoning_effort": "max"}), low).unwrap()), "0.99");
        let none = default_effort(&caps, "none").unwrap();
        assert_eq!(effort_line(&rendered(json!({}), none).unwrap()), "0");
        assert!(default_thinks(&caps, none), "the minimum effort does not fully disable reasoning");
        assert!(default_effort(&caps, "0.5").is_err(), "a number is not a level");
        let f = fmt();
        assert!(crate::reasoning_controls::check_default_renders(&f, &caps, low).is_ok());
    }

    #[test]
    fn a_prompt_asks_for_reasoning_when_its_effort_line_is_above_zero() {
        let f = fmt();
        let msgs = json!([{"role": "user", "content": "hi"}]);
        let asks = |kw: Value| f.prompt_asks_reasoning(&f.render(&msgs, kw.as_object().unwrap()).unwrap());
        assert!(asks(json!({})), "the template's default 0.9");
        assert!(asks(json!({"reasoning_effort": "none"})), "effort 0 may still think");
        assert!(asks(json!({"reasoning_effort": 0.0})));
        for e in ["minimal", "low", "medium", "high", "xhigh", "max"] {
            assert!(asks(json!({"reasoning_effort": e})), "{e}");
        }
        assert!(asks(json!({"reasoning_effort": 0.5})));
        // a prefilled reply that ends on the open thinking marker is inside reasoning whatever the effort
        let open = RenderedChat { text: "<|message_model|><|content_thinking|>".into(), starts_in_reasoning: true };
        assert!(f.prompt_asks_reasoning(&open));
    }

    #[test]
    fn a_previous_turns_reasoning_is_rendered_back_as_its_thinking_block() {
        // the server hands `reasoning_content` of the history to the template as the client sent it; the template keeps it
        let s = render(
            json!([
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "391", "reasoning_content": "17*23"},
                {"role": "user", "content": "again"}
            ]),
            json!({}),
        );
        assert!(
            s.contains(
                "<|message_model|><|content_thinking|>17*23<|end_message|><|message_model|><|content_text|>391<|end_message|>\
                 <|content_model_end_sampling|><|message_user|><|content_text|>again<|end_message|>"
            ),
            "{s}"
        );
    }
}
