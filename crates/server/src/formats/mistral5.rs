//! Chat format for Mistral 5 (`NemoChonk`, Tekken v15).
//!
//! Renders `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`,
//! `[MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]`, `[INST]...[/INST]`,
//! assistant replies with `[THINK]...[/THINK]` reasoning blocks and `[TOOL_CALLS]name[ARGS]{...}`
//! tool invocations, `[TOOL_RESULTS]...[/TOOL_RESULTS]`, and `</s>` turn terminators.

use crate::chat_format::{ChatFormat, FormatEntry, RenderedChat, ReplyReader, ReplyStart};
use crate::reasoning::Split;
use crate::reasoning_caps::{EffortLevel, Markers, ReasoningCapabilities, TemplateVar, ThinkingSwitch};
use crate::template::TemplateError;
use crate::tokenizer::{StreamDecoder, Tok};
use crate::tools::{ToolCall, ToolSchemas, ToolSyntax};
use serde_json::{Map, Value};
use std::path::Path;

pub const ENTRY: FormatEntry = FormatEntry {
    id: "mistral5",
    names: &[
        "mistral5",
        "mistral5_flash",
        "mistral_large5",
        "Mistral5FlashForCausalLM",
        "MistralLarge5ForCausalLM",
        "MistralLarge5ForConditionalGeneration",
    ],
    open,
};

const TOOL_OPEN: &str = "\x1eM5_TOOL_CALL\x1f";
const TOOL_ARGS: &str = "\x1eM5_TOOL_ARGS\x1f";
const TOOL_CLOSE: &str = "\x1eM5_TOOL_END\x1f";

fn open(_dir: &Path) -> Result<Box<dyn ChatFormat>, String> {
    Ok(Box::new(Mistral5Format))
}

pub struct Mistral5Format;

fn text_of(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn render_tool_calls(out: &mut String, calls: &[Value]) {
    for c in calls {
        let f = c.get("function").unwrap_or(c);
        let Some(name) = f.get("name").and_then(Value::as_str) else { continue };
        let args = match f.get("arguments") {
            Some(Value::String(s)) => s.clone(),
            Some(v) => v.to_string(),
            None => "{}".to_string(),
        };
        out.push_str("[TOOL_CALLS]");
        out.push_str(name);
        out.push_str("[ARGS]");
        out.push_str(&args);
    }
}

/// Parse one `[TOOL_CALLS]name[ARGS]{...}` block delivered by [`Mistral5Reply`].
pub fn parse_mistral5_call(block: &str, schemas: &ToolSchemas) -> Option<ToolCall> {
    let (raw_name, raw_args) = block.split_once(TOOL_ARGS)?;
    let raw_name = raw_name.trim();
    if raw_name.is_empty() {
        return None;
    }
    let name = schemas.resolve_name(raw_name).unwrap_or_else(|| raw_name.to_string());
    let trimmed = raw_args.trim();
    let arguments = if trimmed.is_empty() {
        "{}".to_string()
    } else if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        v.to_string()
    } else {
        trimmed.to_string()
    };
    Some(ToolCall { name, arguments })
}

struct Mistral5Ids {
    think_open: u32,
    think_close: u32,
    tool_calls: Option<u32>,
    args: Option<u32>,
}

impl Mistral5Ids {
    fn of(tok: &Tok) -> Option<Self> {
        Some(Self {
            think_open: tok.token_to_id("[THINK]")?,
            think_close: tok.token_to_id("[/THINK]")?,
            tool_calls: tok.token_to_id("[TOOL_CALLS]"),
            args: tok.token_to_id("[ARGS]"),
        })
    }
}

struct Mistral5Reply {
    ids: Mistral5Ids,
    in_reasoning: bool,
    in_tool: bool,
    trim_content_start: bool,
    dec: StreamDecoder,
    reasoning_tokens: usize,
    tools: bool,
}

impl Mistral5Reply {
    fn new(tok: &Tok, start: ReplyStart) -> Option<Self> {
        Some(Self {
            ids: Mistral5Ids::of(tok)?,
            in_reasoning: start.starts_in_reasoning,
            in_tool: false,
            trim_content_start: false,
            dec: StreamDecoder::new(true),
            reasoning_tokens: 0,
            tools: start.tools,
        })
    }

    fn is_structural(&self, id: u32) -> bool {
        id == self.ids.think_open || id == self.ids.think_close || self.ids.tool_calls == Some(id) || self.ids.args == Some(id)
    }

    fn emit(&mut self, text: &str, out: &mut Split) {
        if text.is_empty() {
            return;
        }
        if self.in_reasoning {
            out.reasoning.push_str(text);
        } else if self.trim_content_start {
            let trimmed = text.trim_start_matches(['\n', '\r']);
            if !trimmed.is_empty() {
                self.trim_content_start = false;
                out.content.push_str(trimmed);
            }
        } else {
            out.content.push_str(text);
        }
    }

    fn flush_dec(&mut self, tok: &Tok, out: &mut Split) {
        let rest = std::mem::replace(&mut self.dec, StreamDecoder::new(true)).finish(tok);
        self.emit(&rest, out);
    }

    fn handle_marker(&mut self, id: u32, out: &mut Split) {
        if id == self.ids.think_open {
            self.in_reasoning = true;
            self.reasoning_tokens += 1;
        } else if id == self.ids.think_close {
            if self.in_reasoning {
                self.reasoning_tokens += 1;
            }
            self.in_reasoning = false;
            self.trim_content_start = true;
        } else if self.ids.tool_calls == Some(id) {
            self.in_reasoning = false;
            self.trim_content_start = false;
            if self.tools {
                if self.in_tool {
                    out.content.push_str(TOOL_CLOSE);
                }
                out.content.push_str(TOOL_OPEN);
                self.in_tool = true;
            }
        } else if self.ids.args == Some(id) {
            if self.tools && self.in_tool {
                out.content.push_str(TOOL_ARGS);
            }
        }
    }
}

impl ReplyReader for Mistral5Reply {
    fn push(&mut self, tok: &Tok, ids: &[u32]) -> Split {
        let mut out = Split { reasoning: String::new(), content: String::new() };
        for &id in ids {
            if self.is_structural(id) {
                self.flush_dec(tok, &mut out);
                self.handle_marker(id, &mut out);
            } else {
                if self.in_reasoning {
                    self.reasoning_tokens += 1;
                }
                let text = self.dec.push(tok, &[id]);
                self.emit(&text, &mut out);
            }
        }
        out
    }

    fn finish(&mut self, tok: &Tok) -> Split {
        let mut out = Split { reasoning: String::new(), content: String::new() };
        self.flush_dec(tok, &mut out);
        if self.tools && self.in_tool {
            out.content.push_str(TOOL_CLOSE);
            self.in_tool = false;
        }
        out
    }

    fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }
}

impl ChatFormat for Mistral5Format {
    fn id(&self) -> &'static str {
        ENTRY.id
    }

    fn render(&self, messages: &Value, kwargs: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        let enable_thinking = kwargs.get("enable_thinking").and_then(Value::as_bool);
        let effort = match kwargs.get("reasoning_effort").and_then(Value::as_str) {
            Some("none" | "minimal") => "low",
            Some(e @ ("low" | "medium" | "high" | "max")) => e,
            _ if enable_thinking == Some(false) => "low",
            _ => "high",
        };
        let tools_json =
            kwargs.get("tools").and_then(Value::as_array).filter(|t| !t.is_empty()).map(|t| Value::Array(t.clone()).to_string());

        let mut out = String::from("<s>");
        let mut first_user = true;
        if let Some(arr) = messages.as_array() {
            for m in arr {
                let role = m.get("role").and_then(Value::as_str).unwrap_or("");
                let content = m.get("content").map(text_of).unwrap_or_default();
                match role {
                    "system" => {
                        out.push_str("[SYSTEM_PROMPT]");
                        out.push_str(&content);
                        out.push_str("[/SYSTEM_PROMPT]");
                    }
                    "user" => {
                        if first_user {
                            if let Some(ref tj) = tools_json {
                                out.push_str("[AVAILABLE_TOOLS]");
                                out.push_str(tj);
                                out.push_str("[/AVAILABLE_TOOLS]");
                            }
                            out.push_str("[MODEL_SETTINGS]{\"reasoning_effort\": \"");
                            out.push_str(effort);
                            out.push_str("\"}[/MODEL_SETTINGS]");
                            first_user = false;
                        }
                        out.push_str("[INST]");
                        out.push_str(&content);
                        out.push_str("[/INST]");
                    }
                    "assistant" => {
                        if let Some(r) = m.get("reasoning_content").and_then(Value::as_str) {
                            if !r.is_empty() {
                                out.push_str("[THINK]");
                                out.push_str(r);
                                out.push_str("[/THINK]");
                            }
                        }
                        out.push_str(&content);
                        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                            render_tool_calls(&mut out, calls);
                        }
                        out.push_str("</s>");
                    }
                    "tool" => {
                        out.push_str("[TOOL_RESULTS]");
                        out.push_str(&content);
                        out.push_str("[/TOOL_RESULTS]");
                    }
                    _ => {}
                }
            }
        }
        let add_gen = kwargs.get("add_generation_prompt").and_then(Value::as_bool).unwrap_or(true);
        if add_gen {
            if enable_thinking == Some(false) {
                out.push_str("[THINK][/THINK]");
            } else {
                out.push_str("[THINK]");
            }
        }
        let starts_in_reasoning = self.starts_in_reasoning(&out);
        Ok(RenderedChat { text: out, starts_in_reasoning })
    }

    fn render_bounded(
        &self,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Result<RenderedChat, TemplateError> {
        let r = self.render(messages, kwargs)?;
        if r.text.len() > max_bytes {
            return Err(TemplateError::Limit);
        }
        Ok(r)
    }

    fn starts_in_reasoning(&self, prompt: &str) -> bool {
        prompt.ends_with("[THINK]")
    }

    fn reasoning_close(&self) -> &'static str {
        "[/THINK]"
    }

    fn reply_reader(&self, tok: &Tok, start: ReplyStart) -> Option<Box<dyn ReplyReader>> {
        if !start.skip_special {
            return None;
        }
        Mistral5Reply::new(tok, start).map(|r| Box::new(r) as Box<dyn ReplyReader>)
    }

    fn reasoning_capabilities(&self) -> Option<ReasoningCapabilities> {
        Some(ReasoningCapabilities {
            reasons: true,
            markers: Some(Markers::new("[THINK]", "[/THINK]")),
            switch: Some(ThinkingSwitch { var: "enable_thinking".into(), closes_block: true }),
            template_thinks_by_default: true,
            variables: vec![
                TemplateVar::one_of("reasoning_effort", &["none", "minimal", "low", "medium", "high", "max"]).choice()
            ],
            levels: vec![
                EffortLevel::new("none", false).sets("enable_thinking", false).sets("reasoning_effort", "low"),
                EffortLevel::new("low", true).sets("reasoning_effort", "low"),
                EffortLevel::new("medium", true).sets("reasoning_effort", "medium"),
                EffortLevel::new("high", true).sets("reasoning_effort", "high"),
                EffortLevel::new("max", true).sets("reasoning_effort", "max"),
            ],
            budget: false,
            aliases: Vec::new(),
        })
    }

    fn tool_syntax(&self) -> ToolSyntax {
        ToolSyntax { open: TOOL_OPEN, close: TOOL_CLOSE, parse: parse_mistral5_call }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ToolSplitter;
    use serde_json::json;

    #[test]
    fn renders_tools_and_model_settings() {
        let msgs = json!([{"role": "user", "content": "Weather in Tokyo?"}]);
        let mut kw = Map::new();
        kw.insert("enable_thinking".into(), json!(false));
        kw.insert(
            "tools".into(),
            json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]),
        );
        let r = Mistral5Format.render(&msgs, &kw).unwrap();
        assert!(r.text.contains("[AVAILABLE_TOOLS]"));
        assert!(r.text.contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]"));
        assert!(r.text.ends_with("[THINK][/THINK]"));
        assert!(!r.starts_in_reasoning);
    }

    #[test]
    fn parses_multiple_mistral5_tool_calls() {
        let req = json!({"tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]});
        let schemas = ToolSchemas::from_request(&req).unwrap();
        let mut sp = ToolSplitter::with_syntax(schemas, Mistral5Format.tool_syntax());
        let stream = format!(
            "{TOOL_OPEN}get_weather{TOOL_ARGS}{{\"city\":\"Tokyo\"}}{TOOL_CLOSE}{TOOL_OPEN}get_weather{TOOL_ARGS}{{\"city\":\"Paris\"}}{TOOL_CLOSE}"
        );
        let (txt, mut calls) = sp.push(&stream);
        let (t2, c2) = sp.finish();
        calls.extend(c2);
        assert!(txt.is_empty() && t2.is_empty());
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert!(calls[0].arguments.contains("Tokyo"));
        assert!(calls[1].arguments.contains("Paris"));
    }
}
