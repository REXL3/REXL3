//! The Hy4 flash chat format: `<｜hy_start:opensource｜>ROLE<｜hy_middle:opensource｜>...<｜hy_end:opensource｜>` turns,
//! `<think:opensource>...</think:opensource>` reasoning chosen by `reasoning_effort` (`high`, `no_think`), and tool calls
//! written as `<tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource>
//! </tool_call:opensource>` inside one `<tool_calls:opensource>` block.
//!
//! The prompt is rendered by the model's own template. Images are refused: the family's vision tower is not built.

use crate::api::{self, ApiError};
use crate::chat_format::{ChatFormat, FormatEntry, RenderedChat};
use crate::reasoning_caps::{AliasTable, EffortLevel, Markers, ReasoningCapabilities, TemplateVar};
use crate::template::{ChatTemplate, TemplateError};
use crate::tokenizer::Tok;
use crate::tools::{ToolCall, ToolSchemas, ToolSyntax};
use serde_json::{Map, Value};
use std::path::Path;

/// The format's registration: its id and the architecture and model-type names that select it.
pub const ENTRY: FormatEntry = FormatEntry {
    id: "hy_v4",
    names: &["HYV4FlashForConditionalGeneration", "HYV4FlashForCausalLM", "hy_v4_flash", "hy_v4_flash_text"],
    open,
};

/// Opens a reasoning block.
pub const THINK_OPEN: &str = "<think:opensource>";
/// Closes a reasoning block.
pub const THINK_END: &str = "</think:opensource>";
/// Ends a turn.
pub const TURN_END: &str = "<｜hy_end:opensource｜>";
/// Opens one tool call.
pub const TOOL_CALL_OPEN: &str = "<tool_call:opensource>";
/// Closes one tool call.
pub const TOOL_CALL_CLOSE: &str = "</tool_call:opensource>";
/// The template variable that selects the reasoning level.
pub const EFFORT_VAR: &str = "reasoning_effort";
/// The values the template accepts for it.
pub const EFFORT_VALUES: [&str; 2] = ["high", "no_think"];

/// The model's argument tags and the tags the shared argument reader knows (`formats::glm::tools`): the two formats are the
/// same shape and differ in this suffix.
const ARG_TAGS: [(&str, &str); 4] = [
    ("<arg_key:opensource>", "<arg_key>"),
    ("</arg_key:opensource>", "</arg_key>"),
    ("<arg_value:opensource>", "<arg_value>"),
    ("</arg_value:opensource>", "</arg_value>"),
];

fn open(dir: &Path) -> Result<Box<dyn ChatFormat>, String> {
    let src = std::fs::read_to_string(dir.join("chat_template.jinja")).map_err(|e| format!("chat_template.jinja: {e}"))?;
    Ok(Box::new(Hy4Format::new(&src).map_err(|e| e.to_string())?))
}

/// The Hy4 flash chat format over the model's own template.
pub struct Hy4Format {
    template: ChatTemplate,
}

impl Hy4Format {
    /// A format over the template source `template_source`.
    pub fn new(template_source: &str) -> Result<Self, TemplateError> {
        Ok(Self { template: ChatTemplate::new(template_source)? })
    }
}

/// The reasoning controls of the template: one variable, `reasoning_effort`, with two values. `high` is the template's
/// default and opens a reasoning block; `no_think` writes an empty block and the reply is all content. There is
/// no boolean switch and no budget.
pub fn reasoning_capabilities() -> ReasoningCapabilities {
    ReasoningCapabilities {
        reasons: true,
        markers: Some(Markers::new(THINK_OPEN, THINK_END)),
        switch: None,
        template_thinks_by_default: true,
        variables: vec![TemplateVar::one_of(EFFORT_VAR, &EFFORT_VALUES).choice()],
        levels: vec![
            EffortLevel::new("high", true).sets(EFFORT_VAR, "high"),
            EffortLevel::new("no_think", false).sets(EFFORT_VAR, "no_think"),
        ],
        budget: false,
        aliases: vec![AliasTable::openai()],
    }
}

/// Parse the inside of one `<tool_call:opensource>` block. `None` when it is not a well-formed call.
pub fn parse_call(block: &str, schemas: &ToolSchemas) -> Option<ToolCall> {
    let mut plain = block.to_string();
    for (from, to) in ARG_TAGS {
        plain = plain.replace(from, to);
    }
    super::glm::tools::parse_call(&plain, schemas)
}

impl ChatFormat for Hy4Format {
    fn id(&self) -> &'static str {
        ENTRY.id
    }

    fn render(&self, messages: &Value, kwargs: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        let text = crate::chat_format::render_normalized(&self.template, messages, kwargs)?;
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

    fn reasoning_capabilities(&self) -> Option<ReasoningCapabilities> {
        Some(reasoning_capabilities())
    }

    fn tool_syntax(&self) -> ToolSyntax {
        ToolSyntax { open: TOOL_CALL_OPEN, close: TOOL_CALL_CLOSE, parse: parse_call }
    }

    fn check_media(&self, messages: &Value, allow_images: bool) -> Result<(), ApiError> {
        api::refuse_media(messages, allow_images)
    }

    fn is_image_part(&self, part: &Value) -> bool {
        part.as_object().is_some_and(|o| {
            let ty = o.get("type").and_then(|t| t.as_str()).unwrap_or("");
            matches!(ty, "image" | "image_url" | "input_image") || o.get("image").is_some() || o.get("image_url").is_some()
        })
    }

    fn image_placeholder(&self, _tok: &Tok) -> Result<(u32, &'static str), String> {
        Err("hy_v4: images are not served (the vision tower is not built)".into())
    }

    fn serves_images(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const JINJA: &str = include_str!("../../../../testdata/hy_v4_flash/chat_template.jinja");

    fn fmt() -> Hy4Format {
        Hy4Format::new(JINJA).unwrap()
    }

    fn kwargs(effort: Option<&str>) -> Map<String, Value> {
        let mut k = Map::new();
        k.insert("add_generation_prompt".into(), Value::Bool(true));
        if let Some(e) = effort {
            k.insert(EFFORT_VAR.into(), Value::from(e));
        }
        k
    }

    const START: &str = "<｜hy_start:opensource｜>";
    const MIDDLE: &str = "<｜hy_middle:opensource｜>";
    const MODE: &str = "<｜reasoning_mode:opensource｜>";

    #[test]
    fn a_plain_turn_renders_a_synthesised_system_turn_and_opens_reasoning_by_default() {
        let msgs = serde_json::json!([{ "role": "user", "content": "Hello" }]);
        let r = fmt().render(&msgs, &kwargs(None)).unwrap();
        let want = format!(
            "{START}system{MIDDLE}{MODE}reasoning_effort:high{TURN_END}{START}user{MIDDLE}Hello{TURN_END}{START}assistant{MIDDLE}{THINK_OPEN}"
        );
        assert_eq!(r.text, want);
        assert!(r.starts_in_reasoning);
    }

    #[test]
    fn each_reasoning_level_sets_the_mode_line_and_only_no_think_closes_the_block() {
        let msgs = serde_json::json!([{ "role": "system", "content": "Be brief." }, { "role": "user", "content": "Hi" }]);
        for (effort, thinks) in [("high", true), ("no_think", false)] {
            let r = fmt().render(&msgs, &kwargs(Some(effort))).unwrap();
            assert!(r.text.contains(&format!("Be brief.{MODE}reasoning_effort:{effort}{TURN_END}")), "{effort}: {}", r.text);
            assert_eq!(r.starts_in_reasoning, thinks, "{effort}");
            let tail = if thinks { THINK_OPEN.to_string() } else { format!("{THINK_OPEN}{THINK_END}") };
            assert!(r.text.ends_with(&format!("{START}assistant{MIDDLE}{tail}")), "{effort}: {}", r.text);
        }
        // the declared levels are exactly the values the template accepts, and each level's `thinks` is what the render does
        let caps = reasoning_capabilities();
        assert_eq!(caps.levels.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), EFFORT_VALUES);
        for l in &caps.levels {
            let r = fmt().render(&msgs, &kwargs(Some(&l.name))).unwrap();
            assert_eq!(r.starts_in_reasoning, l.thinks, "{}", l.name);
        }
    }

    #[test]
    fn a_value_the_template_does_not_know_is_an_error() {
        let msgs = serde_json::json!([{ "role": "user", "content": "Hi" }]);
        let e = fmt().render(&msgs, &kwargs(Some("low"))).unwrap_err();
        assert!(e.to_string().contains("should be no_think/high"), "{e}");
    }

    #[test]
    fn tools_history_and_tool_results_render_in_the_models_tags() {
        let msgs = serde_json::json!([
            { "role": "user", "content": "Weather in Paris?" },
            { "role": "assistant", "content": "", "reasoning_content": "Look it up.", "tool_calls": [
                { "id": "c1", "function": { "name": "get_weather", "arguments": { "city": "Paris", "days": 2 } } }
            ] },
            { "role": "tool", "tool_call_id": "c1", "content": "18C, cloudy" },
        ]);
        let mut k = kwargs(None);
        k.insert(
            "tools".into(),
            serde_json::json!([{ "type": "function", "function": { "name": "get_weather", "description": "d", "parameters": { "type": "object", "properties": { "city": { "type": "string" }, "days": { "type": "integer" } } } } }]),
        );
        let t = fmt().render(&msgs, &k).unwrap().text;
        assert!(t.contains("# Tools\n\nYou may call one or more functions"), "{t}");
        assert!(t.contains("<tools>\n{\"name\": \"get_weather\""), "{t}");
        // with tools the earlier reasoning is kept, and the call is written in the model's tags
        let call = "<think:opensource>Look it up.</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather\
                    <arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource>\
                    <arg_key:opensource>days</arg_key:opensource><arg_value:opensource>2</arg_value:opensource>\
                    </tool_call:opensource></tool_calls:opensource>";
        assert!(t.contains(call), "{t}");
        assert!(
            t.contains(&format!("{START}tool{MIDDLE}<tool_response:opensource>18C, cloudy</tool_response:opensource>{TURN_END}")),
            "{t}"
        );
        assert!(t.ends_with(&format!("{START}assistant{MIDDLE}{THINK_OPEN}")), "{t}");
    }

    #[test]
    fn a_tool_call_block_parses_with_arguments_typed_by_the_schema() {
        let tools = serde_json::json!([{ "type": "function", "function": { "name": "get_weather", "parameters": { "type": "object", "properties": { "city": { "type": "string" }, "days": { "type": "integer" } } } } }]);
        let schemas = ToolSchemas::from_request(&serde_json::json!({ "tools": tools })).unwrap();
        let block = "get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource>\
                     <arg_key:opensource>days</arg_key:opensource><arg_value:opensource>2</arg_value:opensource>";
        let call = parse_call(block, &schemas).unwrap();
        assert_eq!(call.name, "get_weather");
        let args: Value = serde_json::from_str(&call.arguments).unwrap();
        assert_eq!(args, serde_json::json!({ "city": "Paris", "days": 2 }));
        // a block with an unclosed value is not a call
        assert!(
            parse_call("get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris", &schemas).is_none()
        );
        // the plain GLM tags are not this model's: its own tags are the ones the reply carries
        let syntax = fmt().tool_syntax();
        assert_eq!((syntax.open, syntax.close), (TOOL_CALL_OPEN, TOOL_CALL_CLOSE));
    }

    #[test]
    fn images_are_refused_until_the_tower_exists() {
        let f = fmt();
        assert!(!f.serves_images());
        let msgs =
            serde_json::json!([{ "role": "user", "content": [{ "type": "image_url", "image_url": { "url": "data:," } }] }]);
        assert!(f.check_media(&msgs, false).is_err());
        assert!(f.is_image_part(&serde_json::json!({ "type": "image_url" })));
    }
}
