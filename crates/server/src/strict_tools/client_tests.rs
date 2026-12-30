//! The `parameters` that clients send for tools marked `strict`, against every call syntax: which are held, and which are refused by name.
use super::tests::{env, LAYOUTS, MISTRAL};
use super::*;
use serde_json::json;

/// Name, `parameters`, and the syntaxes that refuse it: none, those that write a string without quotes (`Bare`), or all.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Refuse {
    None,
    Bare,
    All,
}
use Refuse::{All, Bare};

fn object(props: Value, required: Value) -> Value {
    json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
}

fn cases() -> Vec<(&'static str, Value, Refuse)> {
    let none = Refuse::None;
    vec![
        (
            "OpenAI's guide",
            object(
                json!({"location": {"type": "string", "description": "City and country"},
            "units": {"type": ["string", "null"], "enum": ["celsius", "fahrenheit", null]}}),
                json!(["location", "units"]),
            ),
            none,
        ),
        // openai-python's `pydantic_function_tool`: titles, $defs, a $ref to an enum and to a model, Optional as anyOf
        (
            "pydantic",
            json!({"$defs": {"Unit": {"enum": ["c", "f"], "title": "Unit", "type": "string"},
            "Place": {"properties": {"city": {"title": "City", "type": "string"}, "zip": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Zip"}},
                "required": ["city", "zip"], "title": "Place", "type": "object", "additionalProperties": false}},
            "properties": {"place": {"$ref": "#/$defs/Place"}, "unit": {"$ref": "#/$defs/Unit"}, "days": {"title": "Days", "type": "integer"},
                "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Note"},
                "places": {"items": {"$ref": "#/$defs/Place"}, "title": "Places", "type": "array"}},
            "required": ["place", "unit", "days", "note", "places"], "title": "Weather", "type": "object", "additionalProperties": false}),
            none,
        ),
        (
            "pydantic, a default",
            json!({"properties": {"n": {"default": 5, "title": "N", "type": "integer"}, "q": {"default": "", "title": "Q",
            "type": "string"}}, "title": "Search", "type": "object"}),
            none,
        ),
        (
            "pydantic, an optional number",
            object(json!({"n": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": null}}), json!([])),
            none,
        ),
        (
            "pydantic, a number with limits",
            object(json!({"n": {"type": "integer", "minimum": 1, "maximum": 50}}), json!(["n"])),
            none,
        ),
        (
            "pydantic, a limited number or null",
            object(json!({"n": {"anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]}}), json!(["n"])),
            none,
        ),
        ("pydantic, a date", object(json!({"day": {"type": "string", "format": "date"}}), json!(["day"])), none),
        ("pydantic, a length", object(json!({"q": {"type": "string", "minLength": 1}}), json!(["q"])), Bare),
        ("pydantic, a pattern", object(json!({"id": {"type": "string", "pattern": "^[a-z]+$"}}), json!(["id"])), Bare),
        (
            "pydantic, a date in a list",
            object(json!({"days": {"type": "array", "items": {"type": "string", "format": "date"}}}), json!(["days"])),
            none,
        ),
        (
            "pydantic, text or number",
            object(json!({"v": {"anyOf": [{"type": "string"}, {"type": "integer"}]}}), json!(["v"])),
            none,
        ),
        (
            "pydantic, a tagged union",
            json!({"$defs": {"A": {"type": "object", "properties": {"kind": {"const": "a", "type": "string"},
            "x": {"type": "integer"}}, "required": ["kind", "x"], "additionalProperties": false}, "B": {"type": "object",
            "properties": {"kind": {"const": "b", "type": "string"}, "y": {"type": "string"}}, "required": ["kind", "y"],
            "additionalProperties": false}}, "type": "object", "properties": {"item": {"anyOf": [{"$ref": "#/$defs/A"},
            {"$ref": "#/$defs/B"}]}}, "required": ["item"], "additionalProperties": false}),
            none,
        ),
        // zod-to-json-schema, as the Vercel AI SDK and MCP's TypeScript SDK send it
        (
            "zod",
            json!({"type": "object", "properties": {"path": {"type": "string", "description": "Absolute path"}, "head": {"type": "number"},
            "recursive": {"type": "boolean", "default": false}}, "required": ["path"], "additionalProperties": false,
            "$schema": "http://json-schema.org/draft-07/schema#"}),
            none,
        ),
        (
            "zod, a safe integer",
            object(
                json!({"n": {"type": "integer", "minimum": -9007199254740991i64, "maximum": 9007199254740991i64}}),
                json!(["n"]),
            ),
            none,
        ),
        ("zod, a positive integer", object(json!({"n": {"type": "integer", "exclusiveMinimum": 0}}), json!(["n"])), none),
        ("zod, a url", object(json!({"url": {"type": "string", "format": "uri"}}), json!(["url"])), none),
        (
            "zod, a record",
            object(json!({"env": {"type": "object", "additionalProperties": {"type": "string"}}}), json!(["env"])),
            none,
        ),
        (
            "zod 4, a record",
            object(
                json!({"env": {"type": "object", "propertyNames": {"type": "string"}, "additionalProperties": {"type": "string"}}}),
                json!(["env"]),
            ),
            none,
        ),
        (
            "zod, a tuple",
            object(
                json!({"range": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}}),
                json!(["range"]),
            ),
            none,
        ),
        (
            "MCP edits",
            json!({"type": "object", "properties": {"path": {"type": "string"}, "edits": {"type": "array", "items": {"type": "object",
            "properties": {"oldText": {"type": "string", "description": "Text to search for"}, "newText": {"type": "string"}},
            "required": ["oldText", "newText"], "additionalProperties": false}}, "dryRun": {"type": "boolean", "default": false}},
            "required": ["path", "edits"], "additionalProperties": false, "$schema": "http://json-schema.org/draft-07/schema#"}),
            none,
        ),
        // coding agents
        (
            "a shell",
            object(
                json!({"command": {"type": "array", "items": {"type": "string"}, "description": "The command"},
            "workdir": {"type": "string"}, "timeout_ms": {"type": "number"}}),
                json!(["command"]),
            ),
            none,
        ),
        ("a patch", object(json!({"input": {"type": "string"}}), json!(["input"])), none),
        (
            "a plan",
            object(
                json!({"explanation": {"type": "string"}, "plan": {"type": "array", "items": object(json!({"step": {"type": "string"},
            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}}), json!(["step", "status"]))}}),
                json!(["plan"]),
            ),
            none,
        ),
        ("no parameters", object(json!({}), json!([])), none),
        ("an empty object", json!({}), none),
        ("null", Value::Null, none),
        ("only a type", json!({"type": "object"}), none),
        ("any value", object(json!({"value": {}}), json!(["value"])), none),
        ("any value, described", object(json!({"value": {"description": "Anything"}}), json!(["value"])), none),
        ("a free object", object(json!({"args": {"type": "object"}}), json!(["args"])), none),
        (
            "other keys allowed",
            json!({"type": "object", "properties": {"q": {"type": "string"}}, "additionalProperties": true}),
            All,
        ),
        (
            "examples and a comment",
            object(json!({"q": {"type": "string", "examples": ["a"], "$comment": "c", "deprecated": false}}), json!(["q"])),
            none,
        ),
        (
            "names with a limit",
            object(json!({"env": {"type": "object", "propertyNames": {"pattern": "^[A-Z]+$"}}}), json!(["env"])),
            All,
        ),
        (
            "a value called propertyNames",
            object(
                json!({"o": {"type": "object", "properties": {"propertyNames": {"type": "string"}},
            "required": ["propertyNames"]}}),
                json!(["o"]),
            ),
            none,
        ),
        ("a constant", object(json!({"kind": {"type": "string", "const": "file"}}), json!(["kind"])), none),
        (
            "a nullable text list",
            object(json!({"tags": {"type": ["array", "null"], "items": {"type": "string"}}}), json!(["tags"])),
            none,
        ),
        ("OpenAPI's nullable", object(json!({"q": {"type": "string", "nullable": true}}), json!(["q"])), none),
    ]
}

#[test]
fn what_clients_send_is_held_or_refused_as_the_guide_says() {
    let (env, mut wrong) = (env(), Vec::new());
    for (name, params, refuse) in cases() {
        for layout in LAYOUTS {
            let held = plan("f", &params, layout).and_then(|strict| {
                let tools = [Tool { name: "f".into(), params: params.clone(), strict: Some(strict) }];
                env.matcher_for_calls(grammar(layout, &tools, false), 256, None, "tools", &Default::default())
            });
            if held.is_err() != (refuse == All || refuse == Bare && layout != MISTRAL) {
                let was = held.err().map_or("held".to_string(), |e| e.message);
                wrong.push(format!("{name} in {layout:?}: {was}"));
            }
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}
