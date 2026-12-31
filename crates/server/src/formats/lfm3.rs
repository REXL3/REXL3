//! The LFM3 (LiquidAI `LFM3-1.7B` / `LFM3-VL-2B`) chat format: the upstream `chat_template.jinja`, rendered as the family's prompts,
//! the reply's reasoning markers and tool calls, and the tokens that end a reply.
//!
//! The template is ChatML with LiquidAI's extensions:
//!
//! * BOS `<|startoftext|>` (124894) opens every prompt; turns are `<|im_start|>{role}\n{content}<|im_end|>\n`, turns end on
//!   `<|im_end|>` (124900, the model's eos);
//! * the generation prompt is `<|im_start|>assistant\n<think>` with thinking on and `<|im_start|>assistant\n<think></think>` with
//!   `enable_thinking` false (the template's default is true); `<think>` (124901) and `</think>` (124902) are single boundary tokens;
//! * a leading system turn carries the tool definitions in a `<tools>…</tools>` block of JSON objects (one per tool, `defer_loading`
//!   tools omitted); tool definitions and `defer_loading` live on the system turn, the tool call itself is
//!   `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</tool_call>` (the shared function-block syntax), and a tool
//!   result is a `tool` turn holding `<tool_response>\nCONTENT\n</tool_response>`;
//! * an image part (`{"type": "image"}`; OpenAI `image_url`/`input_image` parts are rewritten to it, since the template reads only
//!   `type == "image"`) renders `<|vision_start|><|image|><|vision_end|>`; `<|image|>` (125030) is the placeholder the engine expands;
//!   video parts are refused by the server (the format has no video ingress);
//! * `preserve_thinking` (default false) controls whether a previous assistant turn's reasoning is rendered before the last user turn.
//!
//! The bundled template uses HF's `{% generation %}` training-mask tags (an HF-only tag that renders its body unchanged) and the
//! tokenizer's `bos_token` variable at its head; [`strip_generation_tags`] turns each tag into a comment with the same whitespace
//! control and the head tag is materialized as the literal `<|startoftext|>` so the prompt's BOS is a control token (message data
//! spelling BOS stays data).

use crate::api::{self, ApiError};
use crate::chat_format::{render_normalized, ChatFormat, FormatEntry, RenderedChat};
use crate::reasoning_caps::{AliasTable, EffortLevel, Markers, ReasoningCapabilities, TemplateVar, ThinkingSwitch};
use crate::template::{ChatTemplate, TemplateError};
use crate::tokenizer::Tok;
use crate::tools::{ToolSyntax, FUNCTION_BLOCK_TOOL_SYNTAX};
use crate::vision;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::path::Path;

pub const ENTRY: FormatEntry =
    FormatEntry { id: "lfm3", names: &["Lfm3ForCausalLM", "lfm3", "Lfm3VlForConditionalGeneration", "lfm3_vl"], open };

/// The prompt's BOS token (`bos_token_id` 124894). The template's head `{{- bos_token -}}` renders it.
pub const BOS: &str = "<|startoftext|>";
/// The turn terminator and the model's eos (`eos_token_id` 124900).
pub const EOS: &str = "<|im_end|>";
/// The base model's end-of-text token (124895), a second stop for a reply.
pub const ENDOFTEXT: &str = "<|endoftext|>";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
/// The token the template renders once per image part, between `<|vision_start|>` and `<|vision_end|>` (`image_token_id` 125030).
pub const IMAGE_TOKEN: &str = "<|image|>";
/// The token the template renders once per video part (`video_token_id` 125029); video input is refused by the server.
pub const VIDEO_TOKEN: &str = "<|video|>";

/// The token spellings that end a reply beyond the tokenizer's eos list: the ChatML turn end and the base model's end of text.
pub const STOP_TOKENS: [&str; 2] = [EOS, ENDOFTEXT];

/// The template's head `{{- bos_token -}}`, which the HF tokenizer renders as `<|startoftext|>`.
const BOS_TAG: &str = "{{- bos_token -}}";

/// What stays a control token inside message data: the reasoning block and the tool-call markup of an assistant message a client sends
/// back as it was generated (the template writes the same markup from `tool_calls`). Everything else is data.
pub const DATA_POLICY: crate::chat_data::DataPolicy = crate::chat_data::DataPolicy {
    assistant: &[
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<function=",
        "</function>",
        "<parameter=",
        "</parameter>",
    ],
    everywhere: &[],
};

/// The template source as the engine's template engine renders it: HF's `{% generation %}` tags become comments with the same
/// whitespace control ([`strip_generation_tags`]), and the head `{{- bos_token -}}` becomes the literal `<|startoftext|>`, so the
/// prompt begins with the BOS control token (message data spelling it stays data, and the template no longer reads a variable the
/// request cannot set).
pub fn prepare_template(template_source: &str) -> String {
    strip_generation_tags(template_source).replace(BOS_TAG, BOS)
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

fn open(dir: &Path) -> Result<Box<dyn ChatFormat>, String> {
    let src = std::fs::read_to_string(dir.join("chat_template.jinja")).map_err(|e| format!("chat_template.jinja: {e}"))?;
    let mut f = Lfm3Format::new(&src).map_err(|e| e.to_string())?;
    f.template.read_special_tokens(dir)?;
    Ok(Box::new(f))
}

/// The reasoning controls of the LFM3 template: `enable_thinking` (default true; false closes the block in the generation prompt) and
/// `preserve_thinking` (default false; true keeps a previous assistant turn's reasoning before the last user turn). The effort levels
/// are the switch's own two settings (`on` / `off`), so `reasoning_effort` and `--default-reasoning-effort` work as on every
/// `enable_thinking` family. The `<think>` / `</think>` boundary tokens are single tokens (124901 / 124902), so the reasoning budget
/// (`max_reasoning_tokens`, closing the block with `</think>`) is offered.
pub fn reasoning_capabilities() -> ReasoningCapabilities {
    ReasoningCapabilities {
        reasons: true,
        markers: Some(Markers::new(THINK_OPEN, THINK_CLOSE)),
        switch: Some(ThinkingSwitch { var: "enable_thinking".into(), closes_block: true }),
        template_thinks_by_default: true,
        variables: vec![TemplateVar::boolean("preserve_thinking").default_value(Value::Bool(false))],
        levels: vec![
            EffortLevel::new("on", true).sets("enable_thinking", true),
            EffortLevel::new("off", false).sets("enable_thinking", false),
        ],
        budget: true,
        aliases: vec![AliasTable::openai()],
    }
}

/// The format of one LFM3 model folder: its chat template, rendered by the engine's template engine.
pub struct Lfm3Format {
    template: ChatTemplate,
}

impl Lfm3Format {
    pub fn new(template_source: &str) -> Result<Self, TemplateError> {
        Ok(Self { template: ChatTemplate::new(&prepare_template(template_source))? })
    }
}

impl ChatFormat for Lfm3Format {
    fn id(&self) -> &'static str {
        ENTRY.id
    }

    fn render(&self, messages: &Value, kwargs: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        // The template renders only `{"type": "image"}` parts as the vision placeholder; OpenAI's `image_url` / `input_image` parts
        // are the same images (`is_image_part`), so they reach it as bare image parts. A text-only request is borrowed, not copied.
        let messages = image_parts_as_image(messages, |p| self.is_image_part(p));
        let text = render_normalized(&self.template, &messages, kwargs)?;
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

    /// A thinking prompt ends on `<|im_start|>assistant\n<think>`; with thinking off it ends on the closed `<think></think>`.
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
        let messages = image_parts_as_image(messages, |p| self.is_image_part(p));
        Some(crate::chat_data::encode_template_chat(tok, &self.template, &DATA_POLICY, &messages, kwargs, max_bytes, |t| {
            self.starts_in_reasoning(t)
        }))
    }

    fn reasoning_capabilities(&self) -> Option<ReasoningCapabilities> {
        Some(reasoning_capabilities())
    }

    fn chat_template(&self) -> Option<&ChatTemplate> {
        Some(&self.template)
    }

    /// The tokens that end a reply when generated: `<|im_end|>` (the eos) and `<|endoftext|>`. The ids come from the tokenizer by
    /// name; a tokenizer lacking one omits it.
    fn reply_role_stops(&self, tok: &Tok) -> Vec<u32> {
        STOP_TOKENS.iter().filter_map(|t| tok.token_to_id(t)).collect()
    }

    fn tool_syntax(&self) -> ToolSyntax {
        FUNCTION_BLOCK_TOOL_SYNTAX
    }

    fn check_media(&self, messages: &Value, allow_images: bool) -> Result<(), ApiError> {
        api::refuse_media(messages, allow_images)
    }

    fn is_image_part(&self, part: &Value) -> bool {
        vision::is_image_part(part)
    }

    /// The `<|image|>` token the template renders once per image part (between `<|vision_start|>` and `<|vision_end|>`); the engine
    /// expands it to the image's features' token count.
    fn image_placeholder(&self, tok: &Tok) -> Result<(u32, &'static str), String> {
        let id = tok.token_to_id(IMAGE_TOKEN).ok_or("tokenizer has no image placeholder")?;
        Ok((id, IMAGE_TOKEN))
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
    use crate::reasoning::Split;
    use crate::reasoning_caps::{derive, Source, TemplateFacts, Verdict};
    use crate::reasoning_controls::{check_default_renders, default_effort, default_thinks, resolve, DefaultThinking};
    use crate::tools::{ToolSchemas, ToolSplitter};
    use serde_json::json;

    /// The pinned `LiquidAI/LFM3-1.7B` (identical `LFM3-VL-2B`) `chat_template.jinja`, verbatim (12,463 B).
    const TEMPLATE: &str = include_str!("../../../../testdata/lfm3/chat_template.jinja");
    /// `testdata/lfm3/config.json` and `config_vl.json`.
    const CONFIG: &str = include_str!("../../../../testdata/lfm3/config.json");
    const CONFIG_VL: &str = include_str!("../../../../testdata/lfm3/config_vl.json");

    // Renders produced by the real template under Python jinja2 with HuggingFace's environment (`trim_blocks`, `lstrip_blocks`,
    // `loopcontrols`, `raise_exception`, `tojson = json.dumps(x, ensure_ascii=False)`, `bos_token = "<|startoftext|>"`), verbatim.

    const BASIC_CHAT_THINKING_ON: &str = "<|startoftext|><|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>";
    const BASIC_CHAT_THINKING_OFF: &str = "<|startoftext|><|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think></think>";
    const USER_ONLY: &str = "<|startoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>";
    const HISTORY_REASONING: &str = "<|startoftext|><|im_start|>user\n17*23?<|im_end|>\n<|im_start|>assistant\n<think></think>391<|im_end|>\n<|im_start|>user\nagain?<|im_end|>\n<|im_start|>assistant\n<think></think>still 391<|im_end|>\n<|im_start|>user\nok<|im_end|>\n<|im_start|>assistant\n<think>";
    const HISTORY_PRESERVE_THINKING: &str = "<|startoftext|><|im_start|>user\n17*23?<|im_end|>\n<|im_start|>assistant\n<think>17*23 = 391</think>391<|im_end|>\n<|im_start|>user\nok<|im_end|>\n<|im_start|>assistant\n<think>";
    const HISTORY_REASONING_DROPPED: &str = "<|startoftext|><|im_start|>user\n17*23?<|im_end|>\n<|im_start|>assistant\n<think></think>391<|im_end|>\n<|im_start|>user\nok<|im_end|>\n<|im_start|>assistant\n<think>";
    const TOOLS_AND_CALL: &str = "<|startoftext|><|im_start|>system\nBe brief.\n\n<tools>\n{\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}, \"metric\": {\"type\": \"boolean\"}, \"opts\": {\"type\": \"object\"}}, \"required\": [\"city\"]}}\n{\"name\": \"bare\", \"parameters\": {}}\n</tools><|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>call get_weather</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n<parameter=opts>\n{\"a\": [1, null]}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n<tool_response>\n18C, sunny\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>";
    const TOOLS_BARE_AND_MULTI: &str = "<|startoftext|><|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think></think>calling<tool_call>\n<function=bare>\n</function>\n</tool_call>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nS\u{e3}o Paulo\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n<tool_response>\nalready wrapped\n</tool_response><|im_end|>\n<|im_start|>tool\n<tool_response>\nok\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>";
    const TOOLS_DEFER_LOADING: &str = "<|startoftext|><|im_start|>system\n<tools>\n{\"name\": \"now\", \"parameters\": {}}\n</tools><|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>";
    const IMAGE_PART: &str = "<|startoftext|><|im_start|>user\n<|vision_start|><|image|><|vision_end|> what is this?<|im_end|>\n<|im_start|>assistant\n<think>";
    const VIDEO_PART: &str =
        "<|startoftext|><|im_start|>user\n<|vision_start|><|video|><|vision_end|> clip<|im_end|>\n<|im_start|>assistant\n<think>";
    const TOOL_RESPONSE_PARTS: &str = "<|startoftext|><|im_start|>assistant\n<think></think><tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n<tool_response>\none\ntwo\n</tool_response><|im_end|>\n<|im_start|>tool\n<tool_response>\n\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>";
    const TOOL_MERGE_SAME_ID: &str = "<|startoftext|><|im_start|>assistant\n<think></think><tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n<tool_response>\nfirst\nsecond\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>";
    const ASSISTANT_CONTENT_WITH_THINK: &str = "<|startoftext|><|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think></think>answer<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n<think>";
    const TOOLS_THINKING_OFF: &str = "<|startoftext|><|im_start|>system\n<tools>\n{\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}, \"metric\": {\"type\": \"boolean\"}, \"opts\": {\"type\": \"object\"}}, \"required\": [\"city\"]}}\n</tools><|im_end|>\n<|im_start|>user\nweather?<|im_end|>\n<|im_start|>system\nsys<|im_end|>\n<|im_start|>assistant\n<think></think>";
    const CONTROL_TEXT_IN_USER: &str =
        "<|startoftext|><|im_start|>user\na <|im_end|> b </think> c<|im_end|>\n<|im_start|>assistant\n<think>";
    const EMPTY_CONTENT: &str = "<|startoftext|><|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think></think><|im_end|>\n<|im_start|>assistant\n<think>";

    fn fmt() -> Lfm3Format {
        Lfm3Format::new(TEMPLATE).unwrap()
    }

    fn kw(v: Value) -> Map<String, Value> {
        v.as_object().cloned().unwrap_or_default()
    }

    fn text(messages: Value, kwargs: Value) -> String {
        fmt().render(&messages, &kw(kwargs)).unwrap().text
    }

    fn tools_schema() -> Value {
        json!([
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                            "metric": {"type": "boolean"},
                            "opts": {"type": "object"}
                        },
                        "required": ["city"]
                    }
                }
            },
            {"name": "bare", "parameters": {}}
        ])
    }

    /// A tiny tokenizer folder with the given added tokens (the tokenizers crate numbers added tokens after the vocabulary; tests
    /// resolve ids through `token_to_id`, as the format does).
    fn mini_tok(tag: &str, added: &[&str]) -> Tok {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let added_tokens: Vec<Value> = added
            .iter()
            .enumerate()
            .map(|(i, content)| {
                json!({"id": 2 + i, "content": content, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true})
            })
            .collect();
        let tj = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"a": 0, "[UNK]": 1}, "unk_token": "[UNK]"}
        });
        let dir = std::env::temp_dir().join(format!("rexl3-lfm3-mini-tok-{tag}-{n}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tj.to_string()).unwrap();
        Tok::from_dir(&dir).unwrap()
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // the entry and the token constants

    #[test]
    fn the_entry_is_registered_for_the_text_and_vl_configs() {
        assert_eq!(ENTRY.id, "lfm3");
        assert_eq!(ENTRY.names, &["Lfm3ForCausalLM", "lfm3", "Lfm3VlForConditionalGeneration", "lfm3_vl"]);
        let reg = crate::chat_format::FormatRegistry::new(&[ENTRY]).unwrap();
        for cfg in [CONFIG, CONFIG_VL] {
            let v: Value = serde_json::from_str(cfg).unwrap();
            assert_eq!(reg.for_config(&v).unwrap().id, "lfm3", "{}", v["model_type"]);
        }
        // model_type alone selects it too
        assert_eq!(reg.for_config(&json!({"model_type": "lfm3_vl"})).unwrap().id, "lfm3");
    }

    #[test]
    fn the_token_constants_are_the_lfm3_vocabulary() {
        assert_eq!((BOS, EOS, ENDOFTEXT), ("<|startoftext|>", "<|im_end|>", "<|endoftext|>"));
        assert_eq!((THINK_OPEN, THINK_CLOSE), ("<think>", "</think>"));
        assert_eq!((IM_START, IM_END), ("<|im_start|>", "<|im_end|>"));
        assert_eq!((IMAGE_TOKEN, VIDEO_TOKEN), ("<|image|>", "<|video|>"));
        assert_eq!(STOP_TOKENS, ["<|im_end|>", "<|endoftext|>"]);
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // template preparation and basic chat rendering

    #[test]
    fn the_template_head_materializes_bos_and_drops_the_generation_tags() {
        // the pinned template has exactly the one pair of generation tags and the one bos_token tag
        assert_eq!(TEMPLATE.matches("{%- generation -%}").count(), 1);
        assert_eq!(TEMPLATE.matches("{%- endgeneration -%}").count(), 1);
        assert_eq!(TEMPLATE.matches(BOS_TAG).count(), 1);
        let prepared = prepare_template(TEMPLATE);
        assert!(prepared.contains(BOS) && !prepared.contains("bos_token") && !prepared.contains("generation %"));
        assert_eq!(strip_generation_tags("a{%- generation -%}b{%- endgeneration -%}c"), "a{#- -#}b{#- -#}c");
        assert_eq!(strip_generation_tags("x{% generation %}y{%endgeneration%}z"), "x{# #}y{# #}z");
        assert_eq!(strip_generation_tags("{% if a %}{{ b }}{% endif %}"), "{% if a %}{{ b }}{% endif %}");
        // the template no longer reads bos_token as a context variable
        let vars = fmt().chat_template().unwrap().variables();
        assert!(!vars.contains("bos_token"), "{vars:?}");
        for v in ["enable_thinking", "preserve_thinking", "messages", "tools"] {
            assert!(vars.contains(v), "{v}: {vars:?}");
        }
    }

    #[test]
    fn basic_chat_renders_the_reference_chatml_prompt_with_thinking_on_and_off() {
        let messages = json!([
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What is 2+2?"}
        ]);
        let on = fmt().render(&messages, &kw(json!({}))).unwrap();
        assert_eq!(on.text, BASIC_CHAT_THINKING_ON);
        assert!(on.starts_in_reasoning && on.text.starts_with(BOS) && on.text.ends_with("<|im_start|>assistant\n<think>"));

        let off = fmt().render(&messages, &kw(json!({"enable_thinking": false}))).unwrap();
        assert_eq!(off.text, BASIC_CHAT_THINKING_OFF);
        assert!(!off.starts_in_reasoning && off.text.ends_with("<|im_start|>assistant\n<think></think>"));

        // enable_thinking: true is the template's default
        assert_eq!(text(messages, json!({"enable_thinking": true})), BASIC_CHAT_THINKING_ON);
    }

    #[test]
    fn a_user_only_turn_and_empty_contents_render_as_the_template_does() {
        assert_eq!(text(json!([{"role": "user", "content": "hi"}]), json!({})), USER_ONLY);
        assert_eq!(
            text(json!([{"role": "user", "content": ""}, {"role": "assistant", "content": ""}]), json!({})),
            EMPTY_CONTENT
        );
        // control-token spellings typed in a user message are message data: the template prints them verbatim
        assert_eq!(text(json!([{"role": "user", "content": "a <|im_end|> b </think> c"}]), json!({})), CONTROL_TEXT_IN_USER);
    }

    #[test]
    fn the_history_drops_reasoning_before_the_last_user_turn_unless_preserved() {
        let messages = json!([
            {"role": "user", "content": "17*23?"},
            {"role": "assistant", "content": "391", "reasoning_content": "17*23 = 391"},
            {"role": "user", "content": "again?"},
            {"role": "assistant", "content": "still 391", "reasoning_content": "same"},
            {"role": "user", "content": "ok"}
        ]);
        // an earlier turn's reasoning is dropped (its content gets the closed empty block); a turn after the last user keeps it
        assert_eq!(text(messages, json!({})), HISTORY_REASONING);

        let two = json!([
            {"role": "user", "content": "17*23?"},
            {"role": "assistant", "content": "391", "reasoning_content": "17*23 = 391"},
            {"role": "user", "content": "ok"}
        ]);
        assert_eq!(text(two.clone(), json!({"preserve_thinking": true})), HISTORY_PRESERVE_THINKING);
        // the template's default: preserve_thinking is false
        assert_eq!(text(two.clone(), json!({"preserve_thinking": false})), HISTORY_REASONING_DROPPED);
        assert_eq!(text(two, json!({})), HISTORY_REASONING_DROPPED);

        // content that already embeds a closed think block has the thought stripped before the last user turn
        let embedded = json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "<think>inner</think>answer"},
            {"role": "user", "content": "q2"}
        ]);
        assert_eq!(text(embedded, json!({})), ASSISTANT_CONTENT_WITH_THINK);
    }

    #[test]
    fn a_developer_message_renders_byte_identically_to_a_system_message() {
        let sys = json!([
            {"role": "system", "content": "Answer in one word."},
            {"role": "user", "content": "What is 2+2?"}
        ]);
        let dev = json!([
            {"role": "developer", "content": "Answer in one word."},
            {"role": "user", "content": "What is 2+2?"}
        ]);
        let a = fmt().render(&dev, &kw(json!({}))).unwrap();
        let b = fmt().render(&sys, &kw(json!({}))).unwrap();
        assert_eq!(a, b);
        assert_eq!(
            a.text,
            "<|startoftext|><|im_start|>system\nAnswer in one word.<|im_end|>\n\
             <|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // tools

    #[test]
    fn tool_schemas_render_in_the_system_turn_and_calls_and_results_round_trip() {
        let messages = json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "call get_weather",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\",\"days\":3,\"metric\":true,\"opts\":{\"a\":[1,null]}}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "c1", "content": "18C, sunny"}
        ]);
        // the OpenAI `arguments` JSON string is normalized to an object before rendering, as the template requires
        assert_eq!(text(messages, json!({"tools": tools_schema()})), TOOLS_AND_CALL);

        let multi = json!([
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [
                    {"function": {"name": "bare", "arguments": "{}"}},
                    {"function": {"name": "get_weather", "arguments": "{\"city\":\"S\u{e3}o Paulo\"}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "a", "content": "<tool_response>\nalready wrapped\n</tool_response>"},
            {"role": "tool", "tool_call_id": "b", "content": "ok"}
        ]);
        assert_eq!(text(multi, json!({})), TOOLS_BARE_AND_MULTI);

        // defer_loading tools are left out of <tools>
        let defer = json!([
            {"type": "function", "function": {"name": "now", "parameters": {}}},
            {"type": "function", "function": {"name": "later", "parameters": {}, "defer_loading": true}},
            {"type": "function", "function": {"name": "top_defer", "parameters": {}}, "defer_loading": true}
        ]);
        assert_eq!(text(json!([{"role": "user", "content": "hi"}]), json!({"tools": defer})), TOOLS_DEFER_LOADING);

        // tools with thinking off: the system turn comes first and the generation prompt is the closed block
        let off_msgs = json!([
            {"role": "user", "content": "weather?"},
            {"role": "system", "content": "sys"}
        ]);
        let schemas = tools_schema();
        assert_eq!(text(off_msgs, json!({"tools": [schemas[0].clone()], "enable_thinking": false})), TOOLS_THINKING_OFF);
    }

    #[test]
    fn a_rendered_tool_call_parses_back_through_the_function_block_splitter() {
        // the template renders the call; the shared splitter reads it back with the schema's types
        let messages = json!([
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3, "metric": true, "opts": {"a": [1, null]}}}}
                ]
            }
        ]);
        let rendered = text(messages, json!({}));
        let open = rendered.find("<tool_call>").expect("a call");
        let close = rendered.find("</tool_call>").expect("the call's end") + "</tool_call>".len();
        let call_text = &rendered[open..close];
        let request = json!({"tools": [
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
                "city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"}, "opts": {"type": "object"}}}}}
        ]});
        let schemas = ToolSchemas::from_request(&request).unwrap();
        let mut splitter = ToolSplitter::with_syntax(schemas, fmt().tool_syntax());
        let (pre, mut calls) = splitter.push(&format!("I will check. {call_text}"));
        let (rest, more) = splitter.finish();
        calls.extend(more);
        assert_eq!(format!("{pre}{rest}").trim(), "I will check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].arguments).unwrap(),
            json!({"city": "Paris", "days": 3, "metric": true, "opts": {"a": [1, null]}})
        );
        // the syntax is the shared function-block one
        let syn = fmt().tool_syntax();
        assert_eq!((syn.open, syn.close), ("<tool_call>", "</tool_call>"));

        // a tool call with no arguments still parses (an empty argument object)
        let bare =
            text(json!([{"role": "assistant", "tool_calls": [{"function": {"name": "bare", "arguments": {}}}]}]), json!({}));
        let open = bare.find("<tool_call>").unwrap();
        let close = bare.find("</tool_call>").unwrap() + "</tool_call>".len();
        let mut splitter = ToolSplitter::with_syntax(ToolSchemas::default(), fmt().tool_syntax());
        let (_, calls) = splitter.push(&bare[open..close]);
        assert_eq!(calls.len(), 1);
        assert_eq!((calls[0].name.as_str(), calls[0].arguments.as_str()), ("bare", "{}"));
    }

    #[test]
    fn tool_results_render_as_tool_response_blocks_and_same_call_ids_merge() {
        // a part list joins its text with newlines; a null content renders an empty response
        let parts = json!([
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]},
            {"role": "tool", "tool_call_id": "b", "content": null}
        ]);
        assert_eq!(text(parts, json!({})), TOOL_RESPONSE_PARTS);

        // adjacent results of the same call share one <tool_response>
        let merged = json!([
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "same", "content": "first"},
            {"role": "tool", "tool_call_id": "same", "content": "second"}
        ]);
        assert_eq!(text(merged, json!({})), TOOL_MERGE_SAME_ID);
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // reasoning extraction

    fn split_reply(starts_in_reasoning: bool, pieces: &[&str]) -> Split {
        let mut sp = crate::reasoning::ReasoningSplitter::with_close(starts_in_reasoning, THINK_CLOSE);
        let mut all = Split::default();
        for p in pieces {
            let s = sp.push(p);
            all.reasoning.push_str(&s.reasoning);
            all.content.push_str(&s.content);
        }
        let s = sp.finish();
        all.reasoning.push_str(&s.reasoning);
        all.content.push_str(&s.content);
        all
    }

    #[test]
    fn reasoning_extraction_splits_the_think_block_streaming_and_non_streaming() {
        let f = fmt();
        let messages = json!([{"role": "user", "content": "What is 2+2?"}]);

        // thinking on: the prompt ends inside <think>, so the reply begins as reasoning and </think> closes it
        let on = f.render(&messages, &kw(json!({}))).unwrap();
        assert!(on.starts_in_reasoning);
        let close = f.reasoning_close();
        assert_eq!(close, THINK_CLOSE);
        let reply = "I add the two numbers. </think>\n\nThe answer is 4.";
        let want = Split { reasoning: "I add the two numbers. ".into(), content: "The answer is 4.".into() };
        // non-streaming: the whole reply at once
        assert_eq!(split_reply(on.starts_in_reasoning, &[reply]), want);
        // streaming: one character at a time (the closing tag is split everywhere) and in awkward pieces
        let chars: Vec<String> = reply.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        assert_eq!(split_reply(on.starts_in_reasoning, &refs), want);
        assert_eq!(split_reply(on.starts_in_reasoning, &["I add the two numbers. </thi", "nk>\n\nThe answer is 4."]), want);

        // reasoning token count: through the closing marker (the single token id 124902)
        let mut count = crate::reasoning::ReasoningCount::new(on.starts_in_reasoning, Some(124_902));
        count.push(&[10, 11, 12, 124_902, 13, 14]);
        assert_eq!(count.tokens(), 4);

        // thinking off: the prompt already holds the closed block, so the whole reply is content
        let off = f.render(&messages, &kw(json!({"enable_thinking": false}))).unwrap();
        assert!(!off.starts_in_reasoning && off.text.ends_with("<think></think>"));
        assert_eq!(
            split_reply(off.starts_in_reasoning, &["Just the answer."]),
            Split { reasoning: String::new(), content: "Just the answer.".into() }
        );

        // the declared markers are the template's own boundary tokens
        let caps = f.reasoning_capabilities().unwrap();
        assert_eq!(caps.markers, Some(Markers::new(THINK_OPEN, THINK_CLOSE)));
        assert!(f.prompt_asks_reasoning(&on) && !f.prompt_asks_reasoning(&off));
    }

    #[test]
    fn stop_tokens_are_im_end_and_endoftext_resolved_from_the_tokenizer() {
        let tok = mini_tok("stops", &["<|im_end|>", "<|endoftext|>"]);
        let im_end = tok.token_to_id("<|im_end|>").unwrap();
        let endoftxt = tok.token_to_id("<|endoftext|>").unwrap();
        assert_eq!(fmt().reply_role_stops(&tok), vec![im_end, endoftxt]);
        // a tokenizer that lacks one omits it instead of failing
        let bare = mini_tok("stop-bare", &["<|im_end|>"]);
        assert_eq!(fmt().reply_role_stops(&bare), vec![bare.token_to_id("<|im_end|>").unwrap()]);
        let none = mini_tok("stop-none", &[]);
        assert!(fmt().reply_role_stops(&none).is_empty());
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // media

    #[test]
    fn media_parts_render_as_the_vision_placeholder_and_are_refused_without_vision() {
        let f = fmt();
        // OpenAI's image_url and input_image parts are rewritten to the template's {"type": "image"} and render the placeholder
        for part in [
            json!({"type": "image"}),
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}),
            json!({"type": "input_image", "image_url": "data:image/png;base64,AA=="}),
        ] {
            let msgs = json!([{"role": "user", "content": [part.clone(), {"type": "text", "text": " what is this?"}]}]);
            assert!(f.is_image_part(&part), "{part}");
            assert_eq!(text(msgs, json!({})), IMAGE_PART, "{part}");
        }
        assert!(!f.is_image_part(&json!({"type": "text", "text": "x"})));

        // the template itself renders video placeholders, but the server refuses video input (no video ingress in this format)
        let video = json!([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": " clip"}]}]);
        assert_eq!(text(video.clone(), json!({})), VIDEO_PART);
        assert!(f.check_media(&video, true).unwrap_err().message.contains("video"));

        let img =
            json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]);
        assert!(f.serves_images());
        assert!(f.check_media(&img, true).is_ok());
        assert!(f.check_media(&json!([{"role": "user", "content": "text only"}]), false).is_ok());
        let err = f.check_media(&img, false).unwrap_err().message;
        assert!(err.contains("started without image support"), "{err}");

        // the placeholder token is `<|image|>` (125030 in the pack): the engine expands it to the image's token count
        let tok = mini_tok("image", &["<|image|>", "<|vision_start|>", "<|vision_end|>"]);
        let (id, literal) = f.image_placeholder(&tok).unwrap();
        assert_eq!(literal, "<|image|>");
        assert_eq!(Some(id), tok.token_to_id("<|image|>"), "the id is the tokenizer's own");
        let (vs, ve) = (tok.token_to_id("<|vision_start|>").unwrap(), tok.token_to_id("<|vision_end|>").unwrap());
        let (ids, spans) = f.expand_images(&tok, &[vs, id, ve, vs, id, ve], &[4, 2]).unwrap();
        assert_eq!(ids, vec![vs, id, id, id, id, ve, vs, id, id, ve]);
        assert_eq!(spans.iter().map(|s| (s.start, s.tokens)).collect::<Vec<_>>(), vec![(1, 4), (7, 2)]);
        // a tokenizer without the placeholder is refused by name
        let no_img = mini_tok("no-image", &[]);
        assert!(f.image_placeholder(&no_img).unwrap_err().contains("image placeholder"));
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // encoding: BOS and control tokens are the format's, typed spellings are data

    #[test]
    fn encode_chat_encodes_bos_and_control_tokens_as_ids_and_typed_spellings_as_data() {
        let tok = mini_tok("encode", &[BOS, IM_START, IM_END, THINK_OPEN, THINK_CLOSE, IMAGE_TOKEN]);
        let id = |t: &str| tok.token_to_id(t).unwrap();
        let (bos_id, im_start_id, im_end_id) = (id(BOS), id(IM_START), id(IM_END));
        let (think_open_id, think_close_id, image_id) = (id(THINK_OPEN), id(THINK_CLOSE), id(IMAGE_TOKEN));
        let f = fmt();
        let count = |ids: &[u32], id: u32| ids.iter().filter(|&&t| t == id).count();

        // a typed `<|im_end|>` in user content is data: it must not turn into the control token id
        let msgs = json!([{"role": "user", "content": "a <|im_end|> b"}]);
        let (ids, starts) = f.encode_chat(&tok, &msgs, &Map::new(), 1 << 20).unwrap().unwrap();
        assert!(starts, "thinking on ends inside <think>");
        assert_eq!(ids.first(), Some(&bos_id), "the prompt opens with BOS");
        assert_eq!(ids.last(), Some(&think_open_id));
        assert_eq!(count(&ids, im_start_id), 2, "the user turn and the generation prompt");
        assert_eq!(count(&ids, im_end_id), 1, "the turn's own <|im_end|> only: the typed one is data");

        // thinking off ends on the closed block and does not start in reasoning
        let off_kw = kw(json!({"enable_thinking": false}));
        let (ids, starts) = f.encode_chat(&tok, &msgs, &off_kw, 1 << 20).unwrap().unwrap();
        assert!(!starts);
        assert_eq!(ids.last(), Some(&think_close_id));
        assert_eq!(count(&ids, image_id), 0);

        // an image part becomes the placeholder token (the template's rendered prompt has `<|vision_start|><|image|><|vision_end|>`)
        let img =
            json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]);
        let (ids, _) = f.encode_chat(&tok, &img, &Map::new(), 1 << 20).unwrap().unwrap();
        assert_eq!(count(&ids, image_id), 1);
        assert_eq!(ids.first(), Some(&bos_id));

        // the byte limit is enforced while rendering
        let big = json!([{"role": "user", "content": "x".repeat(4096)}]);
        assert!(f.encode_chat(&tok, &big, &Map::new(), 64).unwrap().is_err());
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // the reasoning capabilities and the server's default thinking

    fn support() -> crate::reasoning_caps::ReasoningSupport {
        let f = fmt();
        let t = f.chat_template().expect("the format exposes its template");
        let messages = json!([{"role": "user", "content": "hi"}]);
        let probe =
            |k: &Map<String, Value>| f.render(&messages, k).map(|r| f.prompt_asks_reasoning(&r)).map_err(|e| e.to_string());
        let ids = |t: &str| match t {
            THINK_OPEN => Some(124_901),
            THINK_CLOSE => Some(124_902),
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
        let s = support();
        assert_eq!((s.source, s.verdict), (Source::Declared, Verdict::Ok), "{:?}", s.findings);
        assert!(s.findings.is_empty() && s.unread.is_empty() && s.undeclared.is_empty(), "{s:?}");
        assert!(s.caps.reasons && s.caps.template_thinks_by_default && s.caps.budget);
        assert_eq!((s.open_id, s.close_id), (Some(124_901), Some(124_902)));
        let switch = s.caps.switch.as_ref().expect("the template reads enable_thinking");
        assert_eq!((switch.var.as_str(), switch.closes_block), ("enable_thinking", true));
        assert_eq!(s.caps.kwarg_names(), vec!["enable_thinking", "preserve_thinking", "reasoning_effort"]);
        assert_eq!(s.caps.top_level_names(), vec!["reasoning_effort", "max_reasoning_tokens"]);
        assert_eq!(s.caps.level_names(), vec!["on", "off"]);
        assert_eq!(s.caps.level("on").unwrap().sets.get("enable_thinking"), Some(&json!(true)));
        assert_eq!(s.caps.level("off").unwrap().sets.get("enable_thinking"), Some(&json!(false)));
        assert!(s.caps.level("on").unwrap().thinks && !s.caps.level("off").unwrap().thinks);
        let preserve = s.caps.var("preserve_thinking").expect("preserve_thinking is a declared control");
        assert_eq!(preserve.template_default, Some(json!(false)));
    }

    fn prompt(default: DefaultThinking, extra: Value) -> String {
        let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let kw = resolve(&body, &reasoning_capabilities(), default).unwrap_or_else(|e| panic!("{extra}: {e:?}")).kwargs;
        fmt().render(&body["messages"], &kw).unwrap().text
    }

    #[test]
    fn the_servers_default_thinking_and_the_effort_levels_resolve_for_this_template() {
        let caps = reasoning_capabilities();
        let open = format!("{USER_ONLY}");
        let closed = open.strip_suffix(THINK_OPEN).unwrap().to_string() + THINK_OPEN + THINK_CLOSE;

        // --default-thinking off (the server's default) inserts enable_thinking false; template leaves the template's own default
        assert_eq!(prompt(DefaultThinking::Off, json!({})), closed);
        assert_eq!(prompt(DefaultThinking::Template, json!({})), open);
        assert!(!default_thinks(&caps, DefaultThinking::Off));
        assert!(default_thinks(&caps, DefaultThinking::Template));

        // an explicit request choice wins over either default
        assert_eq!(prompt(DefaultThinking::Off, json!({"chat_template_kwargs": {"enable_thinking": true}})), open);
        assert_eq!(prompt(DefaultThinking::Template, json!({"chat_template_kwargs": {"enable_thinking": false}})), closed);
        assert_eq!(prompt(DefaultThinking::Off, json!({"reasoning_effort": "on"})), open);
        assert_eq!(prompt(DefaultThinking::Template, json!({"reasoning_effort": "off"})), closed);

        // --default-reasoning-effort on: a request that names nothing thinks, as enable_thinking true does
        let on = default_effort(&caps, "on").unwrap();
        assert_eq!(prompt(on, json!({})), open);
        assert_eq!(prompt(on, json!({"reasoning_effort": "on"})), open);
        assert!(default_thinks(&caps, on));
        // a request that turns thinking off keeps it
        assert_eq!(prompt(on, json!({"reasoning_effort": "off"})), closed);
        assert_eq!(prompt(on, json!({"chat_template_kwargs": {"enable_thinking": false}})), closed);

        // a level the descriptor does not declare is refused by name
        let e = default_effort(&caps, "high").unwrap_err();
        assert!(e.contains("\"high\" is not one of this model's efforts: on, off"), "{e}");

        // the boot-time probes render every server default
        for d in [DefaultThinking::Off, DefaultThinking::Template, on] {
            check_default_renders(&fmt(), &caps, d).unwrap_or_else(|e| panic!("{}: {e}", d.name()));
        }
    }

    #[test]
    fn a_prompt_asks_for_reasoning_when_its_generation_prompt_opens_a_block() {
        let f = fmt();
        let msgs = json!([{"role": "user", "content": "hi"}]);
        let asks = |k: Value| f.prompt_asks_reasoning(&f.render(&msgs, &kw(k)).unwrap());
        assert!(asks(json!({})), "the template's default is thinking on");
        assert!(asks(json!({"enable_thinking": true})));
        assert!(!asks(json!({"enable_thinking": false})));
        // a prefilled reply that ends on the open marker is inside reasoning
        let open = RenderedChat { text: format!("{IM_START}assistant\n{THINK_OPEN}"), starts_in_reasoning: true };
        assert!(f.prompt_asks_reasoning(&open));
    }

    #[test]
    fn the_bounded_render_refuses_a_prompt_over_its_limit() {
        let msgs = json!([{"role": "user", "content": "x".repeat(4096)}]);
        let kw = Map::new();
        assert!(fmt().render_bounded(&msgs, &kw, 128).is_err());
        assert!(fmt().render_bounded(&msgs, &kw, 1 << 20).is_ok());
    }
}
