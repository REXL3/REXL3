//! A `json_schema` at a size the server accepts (up to `MAX_SCHEMA_BYTES`) must never abort the process.
//!
//! llguidance recurses once per schema property while it compiles a grammar, and the compile ran on the 2 MiB stack of a Tokio blocking
//! thread. A flat schema of about 448 KiB of enum properties overflowed that stack: the server died with SIGABRT, and every active client
//! with it. Each case below compiles on a thread of the blocking pool's stack size, through the path a request takes
//! (`ResponseFormat::parse`, `grammar`, `GrammarEnv::compile`). Two answers are correct: a matcher, or a 400 that names
//! `response_format`. An abort is the failure.

use gb_server::structured::{GrammarEnv, ResponseFormat};
use serde_json::{json, Map, Value};

/// Tokio's default stack size for a blocking-pool thread.
const BLOCKING_POOL_STACK: usize = 2 * 1024 * 1024;

const KIB: usize = 1024;

/// A byte-level vocabulary: ids 0..=255 are the bytes, id 256 is the end of turn.
fn env() -> GrammarEnv {
    let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    words.push(b"\xFF<eot>".to_vec());
    GrammarEnv::from_words(words, 256).expect("grammar engine")
}

fn enum_value() -> Value {
    json!({"enum": ["alpha", "beta", "gamma"]})
}

/// Bytes one `"key":value` entry takes inside an object, its comma included.
fn entry_bytes(key: &str, value: &Value) -> usize {
    let mut one = Map::new();
    one.insert(key.to_string(), value.clone());
    serde_json::to_string(&one).expect("serializes").len() - 1
}

/// A flat object: properties `p000000`, `p000001`, ... that are enums, about `bytes` bytes when serialized.
fn flat_enum_schema(bytes: usize) -> Value {
    let mut props = Map::new();
    let mut size = 0;
    for i in 0.. {
        if size >= bytes {
            break;
        }
        let key = format!("p{i:06}");
        size += entry_bytes(&key, &enum_value());
        props.insert(key, enum_value());
    }
    json!({"type": "object", "properties": props, "additionalProperties": false})
}

/// Objects nested in objects: about `bytes` bytes of groups, each an object of eight enum properties.
fn nested_schema(bytes: usize) -> Value {
    let group = || {
        let inner: Map<String, Value> = (0..8).map(|k| (format!("k{k}"), enum_value())).collect();
        json!({"type": "object", "properties": inner, "required": ["k0"], "additionalProperties": false})
    };
    let mut props = Map::new();
    let mut size = 0;
    for g in 0.. {
        if size >= bytes {
            break;
        }
        let key = format!("g{g:05}");
        let value = group();
        size += entry_bytes(&key, &value);
        props.insert(key, value);
    }
    json!({"type": "object", "properties": props, "additionalProperties": false})
}

/// Compile `schema` the way a request does, on a thread with the blocking pool's stack. Returns `matcher` or `400`.
fn compile_as_a_request_does(schema: Value) -> &'static str {
    let body = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}});
    std::thread::Builder::new()
        .name("blocking-pool".into())
        .stack_size(BLOCKING_POOL_STACK)
        .spawn(move || {
            let format = match ResponseFormat::parse(&body) {
                Ok(format) => format,
                Err(e) => panic!("a schema under MAX_SCHEMA_BYTES must parse: {}", e.message),
            };
            let grammar = format.grammar().expect("a json_schema has a grammar");
            match env().compile(grammar, "response_format") {
                Ok(matcher) => {
                    drop(matcher);
                    "matcher"
                }
                Err(e) => {
                    assert_eq!(e.status, 400, "{}", e.message);
                    assert_eq!(e.param.as_deref(), Some("response_format"), "{}", e.message);
                    "400"
                }
            }
        })
        .expect("spawn the blocking-pool stand-in")
        .join()
        .expect("the compile thread panicked")
}

fn check(name: &str, schema: Value, bytes: usize) {
    let size = serde_json::to_vec(&schema).expect("serializes").len();
    assert!(size >= bytes && size < bytes + 4 * KIB, "{name}: {size} bytes, wanted about {bytes}");
    let outcome = compile_as_a_request_does(schema);
    eprintln!("{name}: {size} bytes on a {} KiB stack -> {outcome}", BLOCKING_POOL_STACK / KIB);
}

#[test]
fn flat_448_kib_enum_schema_never_aborts() {
    check("flat 448 KiB", flat_enum_schema(448 * KIB), 448 * KIB);
}

#[test]
fn flat_512_kib_enum_schema_never_aborts() {
    check("flat 512 KiB", flat_enum_schema(512 * KIB), 512 * KIB);
}

#[test]
fn nested_448_kib_schema_never_aborts() {
    check("nested 448 KiB", nested_schema(448 * KIB), 448 * KIB);
}

#[test]
fn nested_512_kib_schema_never_aborts() {
    check("nested 512 KiB", nested_schema(512 * KIB), 512 * KIB);
}

/// A flat object of `bytes` bytes of enum properties, all required: each property is read after the one before it.
fn flat_required_enum_schema(bytes: usize) -> Value {
    let mut schema = flat_enum_schema(bytes);
    let keys: Vec<Value> = schema["properties"].as_object().expect("properties").keys().map(|k| json!(k)).collect();
    schema["required"] = Value::Array(keys);
    schema
}

/// What a request gets back when `schema` is refused: (status, type, param, message); `None` when it compiles. The compile runs on a
/// thread of the blocking pool's stack, as a request's does.
fn refusal_as_a_request_does(schema: Value) -> Option<(u16, &'static str, Option<String>, String)> {
    let body = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}});
    std::thread::Builder::new()
        .name("blocking-pool".into())
        .stack_size(BLOCKING_POOL_STACK)
        .spawn(move || {
            let format = match ResponseFormat::parse(&body) {
                Ok(format) => format,
                Err(e) => panic!("a schema under MAX_SCHEMA_BYTES must parse: {}", e.message),
            };
            let grammar = format.grammar().expect("a json_schema has a grammar");
            match env().compile(grammar, "response_format") {
                Ok(matcher) => {
                    drop(matcher);
                    None
                }
                Err(e) => Some((e.status, e.kind, e.param, e.message)),
            }
        })
        .expect("spawn the blocking-pool stand-in")
        .join()
        .expect("the compile thread panicked")
}

/// The flat 448 KiB schema is refused as a request's 400 (`invalid_request_error` on `response_format`), not left to fail as an engine
/// error on the first decode step (an HTTP 500). Here llguidance reads a row of about 41,700 items at the `{`, past its limit of 2,000;
/// on the real tokenizer the start mask alone exceeds its item limit (`Too many items (limit 50000; mask)`), which the same walk refuses.
#[test]
fn flat_448_kib_enum_schema_is_refused_as_a_400() {
    let (status, kind, param, message) = refusal_as_a_request_does(flat_enum_schema(448 * KIB)).expect("refused at admission");
    assert_eq!((status, kind), (400, "invalid_request_error"), "{message}");
    assert_eq!(param.as_deref(), Some("response_format"), "{message}");
    assert!(message.contains("items"), "{message}");
}

/// Such a schema (smaller here, 2,100 properties) as the value of a tool's parameter, or as the arguments of a tool whose syntax writes them
/// as one JSON object, in a reply forced to call that tool: the walk goes through the call's name first, so it is refused in the same way,
/// naming `tool_choice`.
#[test]
fn a_flat_enum_schema_of_a_forced_tool_is_refused_as_a_400() {
    use gb_server::tool_choice::{grammar, head_bytes, Layout, Tool};
    let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    words.extend([&b"\xFF<eot>"[..], b"\xFF[TOOL_CALLS]", b"\xFF[ARGS]"].map(|w| w.to_vec()));
    let env = GrammarEnv::from_words(words, 256).expect("grammar engine");
    let of = |params: Value| vec![Tool::new("write_the_settings_of_the_current_project", params)];
    let value = json!({"type": "object", "properties": {"settings": flat_enum_schema(96 * KIB)}, "required": ["settings"]});
    for (layout, tools) in [
        // the layout that writes the most text before a value
        (Layout::Dsml, of(value)),
        (Layout::Mistral { calls: 257, args: 258 }, of(flat_enum_schema(96 * KIB))),
    ] {
        let lark = grammar(layout, &tools, true);
        let Err(e) = env.matcher_for_calls(lark, head_bytes(&tools), None, "tool_choice", &Default::default()) else {
            panic!("{layout:?}: admitted")
        };
        assert_eq!((e.status, e.param.as_deref()), (400, Some("tool_choice")), "{layout:?}: {}", e.message);
        assert!(e.message.contains("items"), "{layout:?}: {}", e.message);
    }
}

/// The same flat enums with every property required read one property at a time: within llguidance's limits, so they still compile.
#[test]
fn flat_448_kib_required_enum_schema_still_compiles() {
    let schema = flat_required_enum_schema(448 * KIB);
    let size = serde_json::to_vec(&schema).expect("serializes").len();
    assert!(size < 1 << 20, "{size} bytes is over the schema cap");
    assert!(refusal_as_a_request_does(schema).is_none(), "a flat schema with required properties must compile");
}
