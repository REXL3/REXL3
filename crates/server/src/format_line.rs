//! The line that tells the model which JSON its reply has to be.
//!
//! A reply under a `json_schema` is made of tokens the schema allows, each one the model's own pick among them (`structured`). A model
//! nobody told about the schema would say something else, though, and its pick among the tokens it may say is then a poor answer. So every
//! chat request with a schema gets one more line, at the very end of the conversation:
//!
//! ```text
//! Reply only with JSON that fits this schema: {"type": "object", ...}
//! ```
//!
//! **Why at the end.** The prompt cache keeps a prompt from its start. A schema in the system message would make a new prompt of a whole
//! conversation each time an app asks for another format, or for one at all; at the end it costs its own tokens only. For the same reason the
//! last snapshot of such a prompt is taken before the line, which the conversation's next turn does not repeat
//! ([`gb_engine::TokenConstraint::prompt_tail`]).
//!
//! **Who does without it.** A model whose own chat format writes the schema into the prompt
//! ([`crate::chat_format::ChatFormat::request_kwargs`]). `json_object` names no schema, and its prompt stays as it was sent.

use crate::field_policy::MAX_MESSAGES;
use crate::template::python_json;
use serde_json::{json, Value};

/// The line of a request body, or `None` when its `response_format` holds no schema (or cannot be read: the request is refused later, by
/// `structured::ResponseFormat::parse`). The schema is written as Python's `json.dumps(..., ensure_ascii=False)` writes it, the form
/// models have seen most.
pub fn of(body: &Value) -> Option<String> {
    let format = body.get("response_format");
    let schema = schema(format)?;
    let about = format?.get("json_schema")?.get("description").and_then(Value::as_str);
    let about = about.map(str::trim).filter(|d| !d.is_empty());
    let about = about.map(|d| format!(" ({d})")).unwrap_or_default();
    Some(format!("Reply only with JSON that fits this schema{about}: {}", python_json(schema)))
}

/// The schema a `response_format` holds the reply to; `None` where it holds none that says anything.
pub fn schema(format: Option<&Value>) -> Option<&Value> {
    let format = format?;
    if format.get("type")?.as_str()? != "json_schema" {
        return None;
    }
    format.get("json_schema")?.get("schema").filter(|s| s.as_object().is_some_and(|o| !o.is_empty()))
}

/// Put `line` at the end of the conversation: after the last message's text when that message is the user's, else as a user message of its
/// own. A list of messages the request's checks will refuse is left as it is.
pub fn add(messages: &mut Value, line: &str) {
    let Some(list) = messages.as_array_mut() else { return };
    let Some(last) = list.last_mut().filter(|m| m.is_object()) else { return };
    if last.get("role").and_then(Value::as_str) == Some("user") {
        match last.get_mut("content") {
            Some(Value::String(text)) => append(text, line),
            Some(Value::Array(parts)) => match parts.last_mut().and_then(text_of) {
                Some(text) => append(text, line),
                None => parts.push(json!({"type": "text", "text": line})),
            },
            _ => {}
        }
    } else if list.len() < MAX_MESSAGES {
        list.push(json!({"role": "user", "content": line}));
    }
}

/// How many tokens at the end of the prompt `ids` start with the line: its own and what the chat format writes after it. `line` is the line
/// encoded by itself. Its first token and its last few are not compared, since in the prompt they may have joined the text beside them.
pub fn prompt_tail(ids: &[u32], line: &[u32]) -> usize {
    let inner = line.get(1..line.len().saturating_sub(4)).unwrap_or_default();
    if inner.is_empty() {
        return 0;
    }
    ids.windows(inner.len()).rposition(|w| w == inner).map_or(0, |at| ids.len() - at)
}

/// The text of a text part.
fn text_of(part: &mut Value) -> Option<&mut String> {
    let is_text = part.get("type").and_then(Value::as_str) == Some("text");
    match part.get_mut("text") {
        Some(Value::String(text)) if is_text => Some(text),
        _ => None,
    }
}

fn append(text: &mut String, line: &str) {
    if !text.is_empty() {
        text.push_str("\n\n");
    }
    text.push_str(line);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asked(schema: Value) -> Value {
        json!({"response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}})
    }

    #[test]
    fn the_line_names_the_schema_as_python_writes_it() {
        let schema =
            json!({"type": "object", "properties": {"größe": {"type": "number", "maximum": 1e16}}, "required": ["größe"]});
        let line = "Reply only with JSON that fits this schema: {\"type\": \"object\", \"properties\": {\"größe\": {\"type\": \"number\", \
                    \"maximum\": 1e+16}}, \"required\": [\"größe\"]}";
        assert_eq!(of(&asked(schema)).unwrap(), line);
        let mut body = asked(json!({"type": "integer"}));
        body["response_format"]["json_schema"]["description"] = json!("  the user's age ");
        assert_eq!(of(&body).unwrap(), "Reply only with JSON that fits this schema (the user's age): {\"type\": \"integer\"}");
        body["response_format"]["json_schema"]["description"] = json!(" ");
        assert_eq!(of(&body).unwrap(), "Reply only with JSON that fits this schema: {\"type\": \"integer\"}");
    }

    #[test]
    fn a_request_without_a_schema_gets_no_line() {
        for body in [
            json!({}),
            json!({"response_format": null}),
            json!({"response_format": {"type": "text"}}),
            json!({"response_format": {"type": "json_object"}}),
            json!({"response_format": {"type": "json_schema"}}),
            json!({"response_format": {"type": "json_schema", "json_schema": {"name": "a"}}}),
            asked(json!({})),
            asked(json!(true)),
        ] {
            assert_eq!(of(&body), None, "{body}");
        }
    }

    #[test]
    fn the_prompt_s_tail_starts_at_the_line() {
        let line = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        // an earlier copy, a first and a last token that joined their neighbours, and six tokens after the line
        let prompt = [50, 1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 71, 2, 3, 4, 5, 6, 7, 8, 72, 60, 61, 62, 63, 64, 65];
        assert_eq!(prompt_tail(&prompt, &line), prompt.len() - 12);
        assert_eq!(prompt_tail(&prompt[12..], &line), prompt.len() - 12);
        // a line that is not there, a prompt shorter than it, and a line too short to be told
        assert_eq!([prompt_tail(&[1; 40], &line), prompt_tail(&[2], &line), prompt_tail(&prompt, &line[..5])], [0; 3]);
        assert_eq!(prompt_tail(&prompt, &[]), 0);
    }

    #[test]
    fn the_line_ends_the_conversation() {
        let user = |content: Value| json!({"role": "user", "content": content});
        let (text, image) =
            (|t: &str| json!({"type": "text", "text": t}), json!({"type": "image_url", "image_url": {"url": "data:,"}}));
        let own = user(json!("LINE"));
        let before = user(json!("before"));
        for (messages, want) in [
            // the user's last message: after its text
            (json!([before, user(json!("Hi"))]), json!([before, user(json!("Hi\n\nLINE"))])),
            (json!([user(json!(""))]), json!([own])),
            (json!([user(json!([text("a"), text("b")]))]), json!([user(json!([text("a"), text("b\n\nLINE")]))])),
            (json!([user(json!([text("a"), image]))]), json!([user(json!([text("a"), image, text("LINE")]))])),
            (json!([user(json!([]))]), json!([user(json!([text("LINE")]))])),
        ] {
            let mut got = messages.clone();
            add(&mut got, "LINE");
            assert_eq!(got, want, "{messages}");
        }
        // any other last message: a user message of its own
        for last in ["system", "developer", "assistant", "tool"] {
            let messages = json!([before, {"role": last, "content": "x"}]);
            let mut got = messages.clone();
            add(&mut got, "LINE");
            assert_eq!(got, json!([before, {"role": last, "content": "x"}, own]), "{last}");
        }
        // what the request's own checks refuse is left to them
        for messages in [json!([]), json!("x"), json!({}), json!(["x"]), json!([user(json!(3))]), json!([user(json!(null))])] {
            let mut got = messages.clone();
            add(&mut got, "LINE");
            assert_eq!(got, messages);
        }
        let mut full = Value::Array(vec![json!({"role": "assistant", "content": "x"}); MAX_MESSAGES]);
        add(&mut full, "LINE");
        assert_eq!(full.as_array().unwrap().len(), MAX_MESSAGES, "a conversation at the limit is not pushed over it");
    }
}
