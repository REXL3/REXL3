//! Nemotron 3.5 Decision 8B: a model with no chat turn.
//!
//! The checkpoint answers typed decisions in one bidirectional prefill and generates no text, so there is nothing for a
//! chat format to render: its prompt is the checkpoint's own `decision_template.jinja`, built by
//! `crate::nemotron_decisions` for `POST /v1/decisions`. This entry exists so that the family's `chat_format` names a
//! registered format, as every family's must, and so that a chat or completion request to such a server is refused by
//! name instead of being rendered with another family's template. It reads nothing from the model folder.

use crate::api::{self, ApiError};
use crate::chat_format::{ChatFormat, FormatEntry, RenderedChat};
use crate::nemotron_decisions::NemotronDecisionProtocol;
use crate::template::TemplateError;
use crate::tools::{ToolSyntax, FUNCTION_BLOCK_TOOL_SYNTAX};
use serde_json::{Map, Value};
use std::path::Path;
use std::sync::Arc;

/// Selected by the architecture alone: `model_type` is `ministral3`, which a Ministral chat model would share.
pub const ENTRY: FormatEntry = FormatEntry { id: "nemotron_decision", names: &["NemotronForDecision"], open };

pub const NO_CHAT: &str =
    "this model answers decisions in one read and generates no text: send {\"state\": ..., \"questions\": {...}} to POST /v1/decisions";

fn open(_dir: &Path) -> Result<Box<dyn ChatFormat>, String> {
    Ok(Box::new(NemotronDecisionFormat::new()))
}

#[derive(Default)]
pub struct NemotronDecisionFormat {
    protocol: Option<Arc<NemotronDecisionProtocol>>,
}

impl NemotronDecisionFormat {
    pub fn new() -> Self {
        Self { protocol: None }
    }

    pub fn with_protocol(protocol: Arc<NemotronDecisionProtocol>) -> Self {
        Self { protocol: Some(protocol) }
    }
}

impl ChatFormat for NemotronDecisionFormat {
    fn id(&self) -> &'static str {
        ENTRY.id
    }

    fn nemotron_decision_protocol(&self) -> Option<Arc<NemotronDecisionProtocol>> {
        self.protocol.clone()
    }

    fn render(&self, _messages: &Value, _kwargs: &Map<String, Value>) -> Result<RenderedChat, TemplateError> {
        Err(TemplateError::Raised(NO_CHAT.into()))
    }

    fn render_bounded(
        &self,
        _messages: &Value,
        _kwargs: &Map<String, Value>,
        _max_bytes: usize,
    ) -> Result<RenderedChat, TemplateError> {
        Err(TemplateError::Raised(NO_CHAT.into()))
    }

    fn starts_in_reasoning(&self, _prompt: &str) -> bool {
        false
    }

    /// Never used: no reply is generated, so no tool call is ever parsed.
    fn tool_syntax(&self) -> ToolSyntax {
        FUNCTION_BLOCK_TOOL_SYNTAX
    }

    fn check_media(&self, messages: &Value, _allow_images: bool) -> Result<(), ApiError> {
        api::refuse_media(messages, false)
    }

    fn serves_images(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_format::FormatRegistry;
    use serde_json::json;

    #[test]
    fn the_decision_architecture_selects_a_format_that_refuses_chat_by_name() {
        let registry = FormatRegistry::builtin();
        let entry = registry.for_config(&json!({"architectures": ["NemotronForDecision"], "model_type": "ministral3"})).unwrap();
        assert_eq!(entry.id, "nemotron_decision");
        assert_eq!(registry.by_id("nemotron_decision").unwrap().id, "nemotron_decision");
        // the model type alone does not: a Ministral chat model is not a decision model
        assert!(registry.for_config(&json!({"model_type": "ministral3"})).is_err());
        let format = (entry.open)(Path::new("/nonexistent")).unwrap();
        let messages = json!([{"role": "user", "content": "hi"}]);
        for refused in [format.render(&messages, &Map::new()), format.render_bounded(&messages, &Map::new(), 1 << 20)] {
            match refused {
                Err(TemplateError::Raised(m)) => assert!(m.contains("/v1/decisions"), "{m}"),
                other => panic!("a decision model rendered a chat prompt: {other:?}"),
            }
        }
        assert!(!format.serves_images() && !format.starts_in_reasoning("anything"));
    }
}
