//! A function-block argument whose schema is a union, a list of types, an enum or a `$ref` keeps the kind that schema declares.

use gb_server::tools::{parse_call, ToolSchemas};
use serde_json::{json, Value};

fn argument(schema: Value, raw: &str) -> Value {
    let schemas = ToolSchemas::from_request(&json!({"tools": [{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"v": schema}, "$defs": {"Zip": {"type": "string"}}}}}]}))
    .unwrap();
    let call = parse_call(&format!("\n<function=f>\n<parameter=v>\n{raw}\n</parameter>\n</function>\n"), &schemas).unwrap();
    serde_json::from_str::<Value>(&call.arguments).unwrap()["v"].clone()
}

#[test]
fn an_optional_string_that_looks_like_json_stays_a_string() {
    for schema in [
        json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
        json!({"type": ["string", "null"]}),
        json!({"anyOf": [{"$ref": "#/$defs/Zip"}, {"type": "null"}]}),
    ] {
        for raw in ["12345", "true", "1.0", "[1, 2]", "{\"a\": 1}"] {
            assert_eq!(argument(schema.clone(), raw), json!(raw), "{schema} {raw}");
        }
        assert_eq!(argument(schema.clone(), "null"), Value::Null, "{schema}");
        assert_eq!(argument(schema.clone(), "Paris"), json!("Paris"), "{schema}");
    }
    assert_eq!(argument(json!({"$ref": "#/$defs/Zip"}), "12345"), json!("12345"));
    assert_eq!(argument(json!({"enum": ["1", "2"]}), "1"), json!("1"));
}

#[test]
fn kinds_the_schema_does_admit_are_still_read_as_json() {
    let optional = |t: &str| json!({"anyOf": [{"type": t}, {"type": "null"}]});
    assert_eq!(argument(optional("integer"), "3"), json!(3));
    assert_eq!(argument(optional("integer"), "null"), Value::Null);
    assert_eq!(argument(optional("integer"), "3.0"), json!(3.0), "no string is admitted, so the number stays one");
    assert_eq!(argument(optional("boolean"), "true"), json!(true));
    assert_eq!(argument(optional("array"), "[1, 2]"), json!([1, 2]));
    assert_eq!(argument(json!({"type": ["string", "integer"]}), "3"), json!(3));
    assert_eq!(argument(json!({"enum": [1, 2]}), "1"), json!(1));
    assert_eq!(argument(json!({}), "3"), json!(3), "a schema that says nothing keeps the old rule");
}
