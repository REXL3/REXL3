//! The MiniCPM5 chat format: `<|im_start|>` framing, `<think>` blocks (thinking on by default; `enable_thinking=false`
//! closes the block empty) and the template's attribute-style tool call
//! (`<function name="NAME"><param name="KEY">VALUE</param></function>`, a value holding `<`, `&` or a newline wrapped in
//! `<![CDATA[...]]>`). The template ships in the pack (`chat_template.jinja`) and begins with the tokenizer's `bos_token` (`<s>`).
//!
//! Text only: MiniCPM5-15B-A2.5B is a text model and a request carrying media is refused.

use crate::api::{self, ApiError};
use crate::chat_data::{encode_template_chat, DataPolicy};
use crate::chat_format::{render_normalized, ChatFormat, FormatEntry, RenderedChat, ReplyReader, ReplyStart};
use crate::reasoning::{ReasoningCount, ReasoningSplitter, Split};
use crate::reasoning_caps::{AliasTable, EffortLevel, Markers, ReasoningCapabilities, TemplateVar, ThinkingSwitch};
use crate::template::{ChatTemplate, TemplateError};
use crate::tokenizer::{StreamDecoder, Tok};
use crate::tools::{ToolSyntax, MINICPM5_TOOL_SYNTAX};
use serde_json::{Map, Value};
use std::path::Path;

const THINK_CLOSE: &str = "</think>";
const TOOL_SPECIAL_MARKERS: [&str; 4] = ["<function", "</function>", "<param", "</param>"];

/// Reply reader for MiniCPM5 tool turns where `<function`, `</function>`, `<param`, and `</param>` are special added
/// tokens that `skip_special_tokens` strips to `""`. Restores `</think>` inside reasoning and the tool markers outside
/// reasoning, matching `ReplyText`'s normal decoder/splitter path while keeping EOS and role tokens invisible.
struct MiniCpm5ReplyReader {
    dec: StreamDecoder,
    split: ReasoningSplitter,
    thinking: ReasoningCount,
    reasoning_close_id: Option<u32>,
    preserved: Vec<(u32, &'static str)>,
}

impl ReplyReader for MiniCpm5ReplyReader {
    fn push(&mut self, tok: &Tok, ids: &[u32]) -> Split {
        let mut out = Split::default();
        for one in ids.chunks(1) {
            self.thinking.push(one);
            let mut text = self.dec.push(tok, one);
            if text.is_empty() {
                let id = one[0];
                if self.split.in_reasoning() {
                    if self.reasoning_close_id == Some(id) {
                        text.push_str(THINK_CLOSE);
                    }
                } else if let Some(&(_, marker)) = self.preserved.iter().find(|&&(tid, _)| tid == id) {
                    text.push_str(marker);
                }
            }
            let split = self.split.push(&text);
            out.reasoning.push_str(&split.reasoning);
            out.content.push_str(&split.content);
        }
        out
    }

    fn finish(&mut self, tok: &Tok) -> Split {
        let mut split = self.split.push(&self.dec.finish(tok));
        let rest = self.split.finish();
        split.reasoning.push_str(&rest.reasoning);
        split.content.push_str(&rest.content);
        split
    }

    fn reasoning_tokens(&self) -> usize {
        self.thinking.tokens()
    }
}

pub const ENTRY: FormatEntry =
    FormatEntry { id: "minicpm5", names: &["MiniCPM5MoEForCausalLM", "MiniCPM5MoeForCausalLM", "minicpm5_moe"], open };

fn open(dir: &Path) -> Result<Box<dyn ChatFormat>, String> {
    let src = std::fs::read_to_string(dir.join("chat_template.jinja")).map_err(|e| format!("chat_template.jinja: {e}"))?;
    let mut f = MiniCpm5Format::new(&src).map_err(|e| e.to_string())?;
    f.template.read_special_tokens(dir)?;
    Ok(Box::new(f))
}

/// What stays a control token inside message data: the reasoning block and the tool-call markup of an assistant message a client sends
/// back as it was generated. Everything else is data.
pub const DATA_POLICY: DataPolicy =
    DataPolicy { assistant: &["<think>", THINK_CLOSE, "<function", "</function>", "<param", "</param>"], everywhere: &[] };

/// How the template writes the text of a call's argument.
fn argument_text(text: &str) -> String {
    match text.contains(['<', '&', '\n']) {
        true => format!("<![CDATA[{text}]]>"),
        false => text.to_string(),
    }
}

pub struct MiniCpm5Format {
    template: ChatTemplate,
}

impl MiniCpm5Format {
    pub fn new(template_source: &str) -> Result<Self, TemplateError> {
        Ok(Self { template: ChatTemplate::new(template_source)?.writes_arguments_by(argument_text) })
    }
}

/// The messages as the template can read them: an assistant's reasoning that a client sent as `reasoning` (the name in an OpenAI reply) is
/// `reasoning_content` here.
fn readable(messages: &Value) -> Value {
    let mut messages = messages.clone();
    for message in messages.as_array_mut().into_iter().flatten() {
        if message.get("role").and_then(Value::as_str) == Some("assistant") && message.get("reasoning_content").is_none() {
            if let Some(reasoning) = message.get("reasoning").cloned() {
                message["reasoning_content"] = reasoning;
            }
        }
    }
    messages
}

pub fn reasoning_capabilities() -> ReasoningCapabilities {
    ReasoningCapabilities {
        reasons: true,
        markers: Some(Markers::new("<think>", "</think>")),
        switch: Some(ThinkingSwitch { var: "enable_thinking".into(), closes_block: true }),
        template_thinks_by_default: true,
        variables: vec![
            TemplateVar::boolean("enable_thinking").choice(),
            TemplateVar::boolean("preserve_thinking")
                .inert_with_note("MiniCPM5's template always preserves historical thinking; preserve_thinking has no effect"),
        ],
        levels: vec![
            EffortLevel::new("off", false).sets("enable_thinking", false),
            EffortLevel::new("on", true).sets("enable_thinking", true),
        ],
        budget: true,
        aliases: vec![AliasTable::openai()],
    }
}

impl ChatFormat for MiniCpm5Format {
    fn id(&self) -> &'static str {
        ENTRY.id
    }

    fn render(&self, messages: &Value, kwargs: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        let text = render_normalized(&self.template, &readable(messages), kwargs)?;
        let starts_in_reasoning = self.starts_in_reasoning(&text);
        Ok(RenderedChat { text, starts_in_reasoning })
    }

    /// A thinking prompt ends with `<think>` and not the closed empty block.
    fn render_bounded(
        &self,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Result<RenderedChat, TemplateError> {
        crate::template::with_render_limit(max_bytes, || self.render(messages, kwargs))
    }

    fn encode_chat(
        &self,
        tok: &Tok,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Option<Result<(Vec<u32>, bool), ApiError>> {
        let messages = readable(messages);
        Some(encode_template_chat(tok, &self.template, &DATA_POLICY, &messages, kwargs, max_bytes, |t| {
            self.starts_in_reasoning(t)
        }))
    }

    fn starts_in_reasoning(&self, prompt: &str) -> bool {
        prompt.trim_end_matches('\n').ends_with("<think>") && !prompt.ends_with("</think>\n\n")
    }

    fn reply_role_stops(&self, tok: &Tok) -> Vec<u32> {
        ["<|im_start|>"].iter().filter_map(|t| tok.token_to_id(t)).collect()
    }

    fn reply_reader(&self, tok: &Tok, start: ReplyStart) -> Option<Box<dyn ReplyReader>> {
        if !start.tools {
            return None;
        }
        let preserved: Vec<(u32, &'static str)> =
            TOOL_SPECIAL_MARKERS.iter().filter_map(|&text| tok.token_to_id(text).map(|id| (id, text))).collect();
        if preserved.is_empty() {
            return None;
        }
        let close_id = tok.token_to_id(THINK_CLOSE);
        Some(Box::new(MiniCpm5ReplyReader {
            dec: StreamDecoder::new(start.skip_special),
            split: ReasoningSplitter::with_close(start.starts_in_reasoning, THINK_CLOSE),
            thinking: ReasoningCount::new(start.starts_in_reasoning, close_id),
            reasoning_close_id: close_id,
            preserved,
        }))
    }

    fn reasoning_capabilities(&self) -> Option<ReasoningCapabilities> {
        Some(reasoning_capabilities())
    }

    fn chat_template(&self) -> Option<&ChatTemplate> {
        Some(&self.template)
    }

    fn tool_syntax(&self) -> ToolSyntax {
        MINICPM5_TOOL_SYNTAX
    }

    fn check_media(&self, messages: &Value, allow_images: bool) -> Result<(), ApiError> {
        api::refuse_media(messages, allow_images)
    }

    fn is_image_part(&self, part: &Value) -> bool {
        let ty = part.get("type").and_then(|t| t.as_str()).unwrap_or("");
        ["image_url", "image", "input_image"].contains(&ty) || part.get("image_url").is_some() || part.get("image").is_some()
    }

    fn image_placeholder(&self, _tok: &Tok) -> Result<(u32, &'static str), String> {
        Err("MiniCPM5-15B-A2.5B is a text model: image requests are refused".to_string())
    }

    fn serves_images(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEMPLATE: &str = include_str!("../../../../testdata/minicpm5_moe/chat_template.jinja");

    #[test]
    fn a_thinking_prompt_ends_open_and_a_non_thinking_prompt_closes_empty() {
        let f = MiniCpm5Format::new(TEMPLATE).unwrap();
        let msgs = serde_json::json!([{"role": "user", "content": "hi"}]);
        let mut kw = Map::new();
        kw.insert("add_generation_prompt".into(), Value::Bool(true));
        let r = f.render(&msgs, &kw).unwrap();
        // no pack folder here, so no start token: `open` reads it
        assert!(r.text.starts_with("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>"), "{}", r.text);
        assert!(r.starts_in_reasoning);
        kw.insert("enable_thinking".into(), Value::Bool(false));
        let r = f.render(&msgs, &kw).unwrap();
        assert!(r.text.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "{}", r.text);
        assert!(!r.starts_in_reasoning);
    }

    #[test]
    fn a_tool_call_parses_with_typed_and_cdata_arguments() {
        let schemas = crate::tools::ToolSchemas::from_request(&serde_json::json!({
            "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}, "limit": {"type": "integer"}
            }}}}]
        }))
        .unwrap();
        // the template writes a bare call in the assistant turn (no <tool_call> wrapper)
        let raw = r#"<function name="read_file"><param name="path"><![CDATA[a<b.txt]]></param><param name="limit">5</param></function>"#;
        let mut splitter = crate::tools::ToolSplitter::with_syntax(schemas.clone(), MINICPM5_TOOL_SYNTAX);
        let (text, calls) = splitter.push(raw);
        let (rest, more) = splitter.finish();
        assert!(text.is_empty() && rest.is_empty());
        assert_eq!(calls.len(), 1);
        assert!(more.is_empty());
        let call = &calls[0];
        assert_eq!(call.name, "read_file");
        let args: Value = serde_json::from_str(&call.arguments).unwrap();
        assert_eq!(args["path"], "a<b.txt");
        assert_eq!(args["limit"], 5);
    }
}
