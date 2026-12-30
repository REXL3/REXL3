//! The Bailing-3.1 chat format (`Ling-3.1-flash-1019`): `<role>SYSTEM|HUMAN|ASSISTANT|OBSERVATION</role>` turns, `<|role_end|>`
//! stops, `<think>...</think>` reasoning, and `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>` tool calls
//! (the same XML shape as GLM's, parsed by `formats::glm::tools`).

use crate::api::{self, ApiError};
use crate::chat_format::{ChatFormat, FormatEntry, RenderedChat};
use crate::reasoning_caps::{EffortLevel, Markers, ReasoningCapabilities, TemplateVar, ThinkingSwitch};
use crate::template::{ChatTemplate, TemplateError};
use crate::tokenizer::Tok;
use crate::tools::ToolSyntax;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::path::Path;

// The text family and the Air-VL pack (`BailingMoeV3VLForConditionalGeneration`, `bailing_moe_v3_vl`) share this format: the
// pack's config selects it like the text model's, and `render` rewrites the pack's image parts.
pub const ENTRY: FormatEntry = FormatEntry {
    id: "bailing_moe_v3",
    names: &[
        "BailingMoeV3ForCausalLM",
        "bailing_hybrid",
        "bailing_moe_v3",
        "BailingMoeV3VLForConditionalGeneration",
        "bailing_moe_v3_vl",
    ],
    open,
};

pub const THINK_OPEN: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const ROLE_END: &str = "<|role_end|>";

fn open(dir: &Path) -> Result<Box<dyn ChatFormat>, String> {
    let src = std::fs::read_to_string(dir.join("chat_template.jinja")).map_err(|e| format!("chat_template.jinja: {e}"))?;
    let mut f = BailingFormat::new(&src).map_err(|e| e.to_string())?;
    f.template.read_special_tokens(dir)?;
    Ok(Box::new(f))
}

pub struct BailingFormat {
    template: ChatTemplate,
}

impl BailingFormat {
    pub fn new(template_source: &str) -> Result<Self, TemplateError> {
        Ok(Self { template: ChatTemplate::new(template_source)? })
    }
}

pub fn reasoning_capabilities() -> ReasoningCapabilities {
    ReasoningCapabilities {
        reasons: true,
        markers: Some(Markers::new(THINK_OPEN, THINK_END)),
        switch: Some(ThinkingSwitch { var: "enable_thinking".into(), closes_block: true }),
        // the bundled jinja defaults to thinking on (`thinking_option = 'on'` unless disabled)
        template_thinks_by_default: true,
        variables: vec![TemplateVar::boolean("enable_thinking").choice()],
        levels: vec![
            EffortLevel::new("on", true).sets("enable_thinking", true),
            EffortLevel::new("off", false).sets("enable_thinking", false),
        ],
        budget: false,
        aliases: vec![crate::reasoning_caps::AliasTable::openai()],
    }
}

/// What stays a control token inside message data: the reasoning block and tool-call markup of an assistant message a client sends
/// back as generated. A user message wrapped in `<tool_response>` tags (which the template reads to find the last query) is data like
/// any other text.
pub const DATA_POLICY: crate::chat_data::DataPolicy = crate::chat_data::DataPolicy {
    assistant: &["<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"],
    everywhere: &[],
};

impl ChatFormat for BailingFormat {
    fn id(&self) -> &'static str {
        ENTRY.id
    }
    fn render(&self, messages: &Value, kwargs: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        if messages.as_array().is_some_and(|m| m.is_empty()) {
            return Err(TemplateError::Raised(
                "Cannot apply chat template to an empty conversation. Provide at least one message.".into(),
            ));
        }
        // The Air-VL pack's template accepts only `{"type": "image"}` parts and raises on OpenAI's `image_url` (and `input_image`).
        // The pixels are read from the request itself (`extract_images`), so each image part reaches the template as a bare image part.
        let messages = image_parts_as_image(messages, |p| self.is_image_part(p));
        let text = crate::chat_format::render_normalized(&self.template, &messages, kwargs)?;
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

    fn starts_in_reasoning(&self, prompt: &str) -> bool {
        prompt.ends_with(THINK_OPEN)
    }

    /// Message data is encoded as text (`chat_data`): a request with no control-token spelling in it encodes as before.
    fn encode_chat(
        &self,
        tok: &Tok,
        messages: &Value,
        kwargs: &Map<String, Value>,
        max_bytes: usize,
    ) -> Option<Result<(Vec<u32>, bool), ApiError>> {
        if messages.as_array().is_some_and(|m| m.is_empty()) {
            return Some(self.render(messages, kwargs).map(|_| (Vec::new(), false)).map_err(crate::chat_data::template_error));
        }
        Some(crate::chat_data::encode_template_chat(tok, &self.template, &DATA_POLICY, messages, kwargs, max_bytes, |t| {
            self.starts_in_reasoning(t)
        }))
    }

    fn reasoning_capabilities(&self) -> Option<ReasoningCapabilities> {
        Some(reasoning_capabilities())
    }

    fn tool_syntax(&self) -> ToolSyntax {
        ToolSyntax { open: "<tool_call>", close: "</tool_call>", parse: super::glm::tools::parse_call, bare: None }
    }

    fn check_media(&self, messages: &Value, allow_images: bool) -> Result<(), ApiError> {
        api::refuse_media(messages, allow_images)
    }

    fn is_image_part(&self, part: &Value) -> bool {
        let obj = part.as_object();
        obj.is_some_and(|o| {
            let ty = o.get("type").and_then(|t| t.as_str()).unwrap_or("");
            matches!(ty, "image" | "image_url" | "input_image") || o.get("image").is_some() || o.get("image_url").is_some()
        })
    }

    fn image_placeholder(&self, tok: &Tok) -> Result<(u32, &'static str), String> {
        let id = tok.token_to_id("<|image_pad|>").ok_or("tokenizer has no image placeholder")?;
        Ok((id, "<|image_pad|>"))
    }

    fn serves_images(&self) -> bool {
        true
    }
}

/// `messages` with every image part (`is_image`) replaced by `{"type": "image"}`; other parts and string contents are unchanged. A
/// conversation with no image part (a text-only request) is borrowed as it is: the copy is made only when a part is rewritten.
fn image_parts_as_image(messages: &Value, is_image: impl Fn(&Value) -> bool) -> Cow<'_, Value> {
    let has_image = |m: &Value| m.get("content").and_then(Value::as_array).is_some_and(|parts| parts.iter().any(|p| is_image(p)));
    if !messages.as_array().is_some_and(|ms| ms.iter().any(has_image)) {
        return Cow::Borrowed(messages);
    }
    let mut out = messages.clone();
    for m in out.as_array_mut().into_iter().flatten() {
        for part in m.get_mut("content").and_then(Value::as_array_mut).into_iter().flatten() {
            if is_image(part) {
                *part = serde_json::json!({"type": "image"});
            }
        }
    }
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::Limits;

    const JINJA: &str = include_str!("../../../../testdata/ling31/chat_template.jinja");

    fn fmt() -> BailingFormat {
        BailingFormat::new(JINJA).unwrap()
    }

    #[test]
    fn renders_roles_thinking_and_tool_calls() {
        let f = fmt();
        let msgs = serde_json::json!([
            { "role": "system", "content": "You are a helpful assistant." },
            { "role": "user", "content": "What is the weather in SF?" },
            { "role": "assistant", "content": "", "reasoning_content": "The user asks about SF weather.", "tool_calls": [
                { "function": { "name": "get_weather", "arguments": { "city": "San Francisco" } } }
            ] },
            { "role": "tool", "tool_call_id": "t1", "content": "72F, sunny" },
            { "role": "user", "content": "Thanks!" },
        ]);
        let mut kwargs = Map::new();
        kwargs.insert("add_generation_prompt".into(), Value::Bool(true));
        kwargs.insert("enable_thinking".into(), Value::Bool(true));
        let r = f.render(&msgs, &kwargs).unwrap();
        let t = &r.text;
        assert!(t.contains("<role>SYSTEM</role>"), "{t}");
        assert!(t.contains("detailed thinking on<|role_end|>"), "{t}");
        assert!(t.contains("<role>HUMAN</role>What is the weather in SF?<|role_end|>"), "{t}");
        assert!(t.contains("<role>ASSISTANT</role>\n<think>The user asks about SF weather.</think>"), "{t}");
        assert!(
            t.contains("<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>San Francisco</arg_value>\n</tool_call>"),
            "{t}"
        );
        assert!(t.contains("<role>OBSERVATION</role>\n<tool_response>\n72F, sunny\n</tool_response><|role_end|>"), "{t}");
        // the generation prompt ends inside an open think block
        assert!(r.starts_in_reasoning, "{t}");
        assert!(t.ends_with("<role>ASSISTANT</role>\n<think>"), "{t}");
        assert!(t.ends_with("<role>ASSISTANT</role>\n<think>"), "got: {t}");
    }

    #[test]
    fn thinking_off_renders_closed_think() {
        let f = fmt();
        let msgs = serde_json::json!([
            { "role": "system", "content": "You are a helpful assistant." },
            { "role": "user", "content": "Hi" },
        ]);
        let mut kwargs = Map::new();
        kwargs.insert("add_generation_prompt".into(), Value::Bool(true));
        kwargs.insert("enable_thinking".into(), Value::Bool(false));
        let r = f.render(&msgs, &kwargs).unwrap();
        assert!(r.text.contains("detailed thinking off<|role_end|>"), "{}", r.text);
        assert!(!r.starts_in_reasoning);
        assert!(r.text.ends_with("<role>ASSISTANT</role>\n<think></think>"), "{}", r.text);
    }

    #[test]
    fn openai_image_parts_reach_the_template_as_image_parts() {
        // the Air-VL template's content loop: `image` renders a pad, `text` its text, anything else raises
        let src = "{%- for m in messages -%}{%- for c in m.content -%}{%- if c.type == 'image' -%}<IMG>\
                   {%- elif c.type == 'text' -%}{{ c.text }}{%- else -%}{{ raise_exception('Unexpected item type') }}\
                   {%- endif -%}{%- endfor -%}{%- endfor -%}";
        let f = BailingFormat::new(src).unwrap();
        let url = serde_json::json!({"url": "data:image/png;base64,AAAA"});
        for part in [
            serde_json::json!({"type": "image_url", "image_url": url.clone()}),
            serde_json::json!({"type": "input_image", "image_url": "data:image/png;base64,AAAA"}),
            serde_json::json!({"image_url": url}),
            serde_json::json!({"type": "image"}),
        ] {
            let msgs = serde_json::json!([{"role": "user", "content": [part, {"type": "text", "text": "what is it"}]}]);
            let r = f.render(&msgs, &Map::new()).unwrap();
            assert!(r.text.contains("<IMG>what is it"), "{}", r.text);
        }
    }

    /// The Air-VL content loop as a test template: an `image` part renders `<IMG>`, a `text` part its text, a string content its text.
    const IMAGE_LOOP: &str = "{%- for m in messages -%}{%- if m.content is string -%}{{ m.content }}{%- else -%}{%- for c in m.content -%}{%- if c.type == 'image' -%}<IMG>{%- elif c.type == 'text' -%}{{ c.text }}{%- else -%}{{ raise_exception('Unexpected item type') }}{%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}";

    fn image_url(data: &str) -> Value {
        serde_json::json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{data}")}})
    }

    #[test]
    fn text_only_messages_are_borrowed_not_copied() {
        let f = fmt();
        let msgs = serde_json::json!([
            { "role": "system", "content": "You are a helpful assistant." },
            { "role": "user", "content": [{ "type": "text", "text": "hello" }] },
        ]);
        assert!(matches!(image_parts_as_image(&msgs, |p| f.is_image_part(p)), Cow::Borrowed(_)));
    }

    #[test]
    fn a_conversation_with_an_image_is_copied_and_rewritten() {
        let f = fmt();
        let msgs =
            serde_json::json!([{ "role": "user", "content": [image_url("AAAA"), { "type": "text", "text": "what is it" }] }]);
        let out = image_parts_as_image(&msgs, |p| f.is_image_part(p));
        assert!(matches!(out, Cow::Owned(_)));
        let rewritten: &Value = &out;
        assert_eq!(rewritten[0]["content"][0], serde_json::json!({"type": "image"}));
        assert_eq!(rewritten[0]["content"][1]["text"], "what is it");
        // the request is not changed by the rewrite
        assert_eq!(msgs[0]["content"][0]["type"], "image_url");
    }

    #[test]
    fn several_images_keep_their_count_and_order() {
        let f = BailingFormat::new(IMAGE_LOOP).unwrap();
        let msgs = serde_json::json!([
            { "role": "user", "content": [
                { "type": "text", "text": "A:" },
                image_url("AAAA"),
                { "type": "text", "text": " B:" },
                { "type": "input_image", "image_url": "data:image/png;base64,BBBB" },
                image_url("CCCC"),
            ] },
            { "role": "assistant", "content": "ok" },
            { "role": "user", "content": [ { "image_url": "data:image/png;base64,DDDD" }, { "type": "text", "text": "which?" } ] },
        ]);
        // the images the server decodes, in request order (message, part), and the placeholders the template renders for them
        let refs = f.extract_images(&msgs, &Limits::default()).unwrap();
        let at: Vec<(usize, usize)> = refs.iter().map(|r| (r.message, r.part)).collect();
        assert_eq!(at, vec![(0, 1), (0, 3), (0, 4), (2, 0)]);
        let r = f.render(&msgs, &Map::new()).unwrap();
        assert_eq!(r.text, "A:<IMG> B:<IMG><IMG>ok<IMG>which?");
    }

    #[test]
    fn tool_call_history_and_images_render_in_turn_order() {
        // the image loop plus the tool-call loop of a conversation that has a call and its result between two images
        let src = "{%- for m in messages -%}{%- for t in (m.tool_calls or []) -%}<CALL {{ t.function.name }}>{%- endfor -%}{%- if m.content is string -%}{{ m.content }}{%- else -%}{%- for c in m.content -%}{%- if c.type == 'image' -%}<IMG>{%- elif c.type == 'text' -%}{{ c.text }}{%- else -%}{{ raise_exception('Unexpected item type') }}{%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}";
        let f = BailingFormat::new(src).unwrap();
        let msgs = serde_json::json!([
            { "role": "user", "content": [image_url("AAAA"), { "type": "text", "text": "what is in this photo?" }] },
            { "role": "assistant", "content": "", "tool_calls": [
                { "function": { "name": "get_weather", "arguments": "{\"city\": \"SF\"}" } }
            ] },
            { "role": "tool", "tool_call_id": "t1", "content": "72F, sunny" },
            { "role": "user", "content": [image_url("BBBB"), { "type": "text", "text": "and this one?" }] },
        ]);
        let refs = f.extract_images(&msgs, &Limits::default()).unwrap();
        let at: Vec<(usize, usize)> = refs.iter().map(|r| (r.message, r.part)).collect();
        assert_eq!(at, vec![(0, 0), (3, 0)]);
        let r = f.render(&msgs, &Map::new()).unwrap();
        assert_eq!(r.text, "<IMG>what is in this photo?<CALL get_weather>72F, sunny<IMG>and this one?");
    }

    /// The Ling-3.2-Air pack's `config.json` (`testdata/ling32_air`), as the pack ships it.
    const AIR_VL_CONFIG: &str = include_str!("../../../../testdata/ling32_air/config.json");

    #[test]
    fn the_air_vl_names_resolve_to_this_format() {
        // The VL architecture and model_type select the text family's entry: by architecture, by model_type when the architecture
        // names nothing registered, and from the pack's own config.json (the one stock `rexl3-serve` boots with).
        let reg = crate::chat_format::FormatRegistry::builtin();
        let cfg = |arch: &str, model_type: &str| serde_json::json!({ "architectures": [arch], "model_type": model_type });
        let pack: Value = serde_json::from_str(AIR_VL_CONFIG).unwrap();
        assert_eq!(pack["architectures"][0], "BailingMoeV3VLForConditionalGeneration");
        let vl_by_arch = cfg("BailingMoeV3VLForConditionalGeneration", "bailing_moe_v3_vl");
        let vl_by_model_type = cfg("NotRegistered", "bailing_moe_v3_vl");
        let text = cfg("BailingMoeV3ForCausalLM", "bailing_moe_v3");
        for config in [&pack, &vl_by_arch, &vl_by_model_type, &text] {
            let entry = reg.for_config(config).unwrap_or_else(|e| panic!("{config}: {e}"));
            assert_eq!(entry.id, ENTRY.id, "{config}");
        }
    }
}
