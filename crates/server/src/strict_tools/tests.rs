//! Every call the grammar can write is read back as arguments that validate, in each call syntax; and what a model writes is one of them.
use super::*;
use crate::structured::GrammarEnv;
use crate::tools::{ToolCall, ToolSchemas, ToolSplitter, ToolSyntax};
use gb_engine::TokenConstraint;
use serde_json::json;

/// The control tokens of the calls of Mistral and of MiniCPM5, from id 257 on.
const CONTROL: [&str; 6] = ["[TOOL_CALLS]", "[ARGS]", "<function", "</function>", "<param", "</param>"];

/// Tokens of several bytes, from id 263 on. Many hold the end of one part of a call and the beginning of the next.
const WORDS: [&str; 58] = [
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
    "\n</parameter>\n",
    "</parameter>\n<parameter=",
    ">\n",
    "</function>\n</tool_call>\n",
    "<arg_key>",
    "</arg_key>",
    "</arg_key><arg_value>",
    "</arg_value>",
    "</arg_value><arg_key>",
    "</arg_value></tool_call>",
    "<｜DSML｜",
    "</｜DSML｜",
    "｜DSML｜",
    " calls>\n<",
    " calls>",
    " invoke name=\"",
    " invoke>\n",
    " parameter name=\"",
    " parameter>",
    " parameter>\n</",
    "\" string=\"true\">",
    "\" string=\"false\">",
    " name=\"",
    "\">",
    "<![CDATA[",
    "]]>",
    "]]",
    "{\"",
    "\": ",
    "\":",
    "\": \"",
    "\", \"",
    ", ",
    "\"}",
    "\"]",
    "[\"",
    "}]",
    "}\n",
    "\n  ",
    "true",
    "false",
    "null",
    "True",
    "None",
    "red",
    "auto",
    "10",
    " a",
    "é",
    "\\n",
    "\\\"",
    "5\n",
];

const VOCAB: u32 = 263 + WORDS.len() as u32;
const EOT: u32 = 256;

pub(super) fn env() -> GrammarEnv {
    let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    words.push(b"\xFF<eot>".to_vec());
    words.extend(CONTROL.map(|w| [b"\xFF", w.as_bytes()].concat()));
    words.extend(WORDS.map(|w| w.as_bytes().to_vec()));
    GrammarEnv::from_words(words, EOT).unwrap()
}

pub(super) const MISTRAL: Layout = Layout::Mistral { calls: 257, args: 258 };
pub(super) const MINICPM5: Layout = Layout::MiniCpm5 { function: 259, end_function: 260, param: 261, end_param: 262 };
pub(super) const LAYOUTS: [Layout; 5] = [Layout::FunctionBlock, Layout::Glm, Layout::Dsml, MISTRAL, MINICPM5];

fn syntax(layout: Layout) -> ToolSyntax {
    match layout {
        Layout::FunctionBlock => crate::tools::FUNCTION_BLOCK_TOOL_SYNTAX,
        Layout::Glm => {
            ToolSyntax { open: "<tool_call>", close: "</tool_call>", parse: crate::formats::glm::tools::parse_call, bare: None }
        }
        Layout::Dsml => crate::tools::DSML_TOOL_SYNTAX,
        Layout::MiniCpm5 { .. } => crate::tools::MINICPM5_TOOL_SYNTAX,
        Layout::Mistral { .. } => crate::formats::mistral::TOOL_SYNTAX,
    }
}

/// A small generator of numbers below `n`, the same for the same seed.
pub(super) struct Rng(pub u64);

impl Rng {
    pub(super) fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

/// `text` cut into tokens by chance. The markers that are control tokens of `layout` are those, but not after a `\u{7f}`, which is dropped.
pub(super) fn ids(layout: Layout, text: &str, rng: &mut Rng) -> Vec<u32> {
    let control = match layout {
        Layout::Mistral { .. } => 0..2,
        Layout::MiniCpm5 { .. } => 2..6,
        _ => 0..0,
    };
    let bytes = text.as_bytes();
    let (mut out, mut at, mut plain) = (Vec::new(), 0, false);
    // no other token may run over a control token
    let next_control = |from: usize| {
        let starts =
            |i: usize| control.clone().any(|c| bytes[i..].starts_with(CONTROL[c].as_bytes()) && (i == 0 || bytes[i - 1] != 127));
        (from..bytes.len()).find(|&i| starts(i)).unwrap_or(bytes.len())
    };
    while at < bytes.len() {
        if bytes[at] == 127 {
            (at, plain) = (at + 1, true);
            continue;
        }
        if let Some(c) = control.clone().find(|&c| !plain && bytes[at..].starts_with(CONTROL[c].as_bytes())) {
            out.push(257 + c as u32);
            at += CONTROL[c].len();
            continue;
        }
        plain = false;
        let end = next_control(at + 1);
        let fits: Vec<usize> = (0..WORDS.len()).filter(|&w| bytes[at..end].starts_with(WORDS[w].as_bytes())).collect();
        match rng.below(fits.len() + 1) {
            0 => {
                out.push(bytes[at] as u32);
                at += 1;
            }
            n => {
                out.push(263 + fits[n - 1] as u32);
                at += WORDS[fits[n - 1]].len();
            }
        }
    }
    out
}

/// The text a reply's reader sees for `ids`.
pub(super) fn text(ids: &[u32]) -> String {
    let bytes = ids.iter().flat_map(|&t| match t {
        0..=255 => vec![t as u8],
        EOT => vec![],
        257..=262 => CONTROL[t as usize - 257].as_bytes().to_vec(),
        t => WORDS[t as usize - 263].as_bytes().to_vec(),
    });
    String::from_utf8(bytes.collect()).expect("the grammar writes whole characters")
}

/// The function `f` with these `parameters`, marked `strict`.
fn strict(name: &str, parameters: Value, layout: Layout) -> Result<Tool, String> {
    let held = plan(name, &parameters, layout).map_err(|e| e.message)?;
    Ok(Tool { name: name.into(), params: parameters, strict: Some(held) })
}

pub(super) fn rule(env: &GrammarEnv, layout: Layout, tools: &[Tool], one: bool) -> CallRule {
    let lark = grammar(layout, tools, one);
    let m = env.matcher_for_calls(lark.clone(), crate::tool_choice::head_bytes(tools), None, "tools", &Default::default());
    let start = Start { in_reasoning: false, close: ("</think>".into(), None), skip_special: true, stops: vec![EOT] };
    CallRule::new(
        m.unwrap_or_else(|e| panic!("{}\n{lark}", e.message)),
        env,
        &Calls { layout, tools: tools.to_vec() },
        start,
        Default::default(),
    )
}

/// The text and the calls that the reader finds in `ids`, given to it in pieces.
fn read(layout: Layout, tools: &[Tool], ids: &[u32], rng: &mut Rng) -> (String, Vec<ToolCall>) {
    let body: Vec<Value> =
        tools.iter().map(|t| json!({"type": "function", "function": {"name": t.name, "parameters": t.params}})).collect();
    let calls = Calls { layout, tools: tools.to_vec() };
    let mut schemas = ToolSchemas::from_request(&json!({"tools": body})).unwrap();
    schemas.strict = calls.read_by();
    if let Layout::Mistral { calls, args } = layout {
        // as `MistralReply` cuts it: a call runs from its token to the next one
        let mut parts = ids.split(|&t| t == calls);
        let (mut rest, mut calls) = (text(parts.next().unwrap()), Vec::new());
        for part in parts {
            let at = part.iter().position(|&t| t == args).expect("the arguments' mark");
            let block = format!("{}{}{}", text(&part[..at]), crate::formats::mistral::CALL_ARGS, text(&part[at + 1..]));
            match crate::formats::mistral::parse_call(&block, &schemas) {
                Some(call) => calls.push(call),
                None => rest.push_str(&block),
            }
        }
        return (rest, calls);
    }
    let text = text(ids);
    let mut split = ToolSplitter::with_syntax(schemas, syntax(layout));
    let (mut out, mut calls, mut at) = (String::new(), Vec::new(), 0);
    while at < text.len() {
        let mut end = (at + 1 + rng.below(12)).min(text.len());
        while !text.is_char_boundary(end) {
            end += 1;
        }
        let (t, c) = split.push(&text[at..end]);
        out.push_str(&t);
        calls.extend(c);
        at = end;
    }
    let (t, c) = split.finish();
    out.push_str(&t);
    calls.extend(c);
    (out, calls)
}

/// Whether `v` is a value of the schema `s`: written for these tests alone, with the keywords they use.
fn valid(v: &Value, s: &Value, root: &Value) -> bool {
    let Some(o) = s.as_object() else { return s == &Value::Bool(true) };
    let list = |s: &Value| s.as_array().unwrap().clone();
    let size = |s: &Value| s.as_u64().unwrap() as usize;
    o.iter().all(|(k, s)| match k.as_str() {
        "description" | "title" | "default" | "$defs" => true,
        "$ref" => valid(v, root.pointer(&s.as_str().unwrap()[1..]).unwrap(), root),
        "type" => {
            let is = |t: &str| match t {
                "integer" => v.as_f64().is_some_and(|f| f.fract() == 0.0),
                "number" => v.is_number(),
                "string" => v.is_string(),
                "boolean" => v.is_boolean(),
                "null" => v.is_null(),
                "array" => v.is_array(),
                "object" => v.is_object(),
                t => panic!("{t}"),
            };
            s.as_str().map_or_else(|| list(s).iter().any(|t| is(t.as_str().unwrap())), is)
        }
        "enum" => list(s).contains(v),
        "const" => s == v,
        "anyOf" => list(s).iter().any(|s| valid(v, s, root)),
        "oneOf" => list(s).iter().filter(|s| valid(v, s, root)).count() == 1,
        "allOf" => list(s).iter().all(|s| valid(v, s, root)),
        "minimum" => v.as_f64().is_none_or(|n| n >= s.as_f64().unwrap()),
        "maximum" => v.as_f64().is_none_or(|n| n <= s.as_f64().unwrap()),
        "exclusiveMinimum" => v.as_f64().is_none_or(|n| n > s.as_f64().unwrap()),
        "items" => v.as_array().is_none_or(|a| a.iter().all(|v| valid(v, s, root))),
        "minItems" => v.as_array().is_none_or(|a| a.len() >= size(s)),
        "maxItems" => v.as_array().is_none_or(|a| a.len() <= size(s)),
        "maxLength" => v.as_str().is_none_or(|t| t.chars().count() <= size(s)),
        "required" => v.as_object().is_none_or(|m| list(s).iter().all(|k| m.contains_key(k.as_str().unwrap()))),
        "properties" => {
            v.as_object().is_none_or(|m| s.as_object().unwrap().iter().all(|(k, s)| m.get(k).is_none_or(|v| valid(v, s, root))))
        }
        "additionalProperties" => {
            v.as_object().is_none_or(|m| m.iter().all(|(k, v)| o["properties"].get(k).is_some() || valid(v, s, root)))
        }
        k => panic!("the test does not know {k:?}"),
    })
}

/// Schemas of one parameter, and whether a syntax that writes a string like any other value can hold it.
fn schemas() -> Vec<(Value, bool)> {
    let point = json!({"type": "object", "properties": {"x": {"type": "integer"}, "tag": {"type": "string"}}, "required": ["x"], "additionalProperties": false});
    vec![
        (json!({"type": "string", "description": "any", "default": "x"}), true),
        (json!({"type": "integer"}), true),
        (json!({"type": "number"}), true),
        (json!({"type": "boolean"}), true),
        (json!({"type": "null"}), true),
        (json!({"type": "string", "enum": ["red", "a b", "R&D", "x<y", "", "5", "true", "é"]}), true),
        (json!({"enum": ["auto", 1, null, true, 2.5]}), true),
        (json!({"const": "red"}), true),
        (json!({"const": 5}), true),
        (json!({"type": ["string", "null"]}), true),
        (json!({"type": ["integer", "null"], "minimum": 1}), true),
        (json!({"anyOf": [{"type": "integer"}, {"type": "null"}]}), true),
        (json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}), true),
        (json!({"type": ["string", "boolean"]}), true),
        (json!({"type": ["string", "array"]}), true),
        (json!({"anyOf": [{"type": "string"}, point]}), true),
        (
            json!({"anyOf": [{"type": "array", "items": {"type": "string"}, "maxItems": 3}, {"type": "string"}, {"type": "null"}]}),
            true,
        ),
        (json!({"type": "array", "items": {"type": "string"}}), true),
        (json!({"type": "array", "items": {"enum": ["red", "auto"]}, "minItems": 1, "maxItems": 3}), true),
        (json!({"type": "array", "items": {"type": "array", "items": {"type": "number"}}}), true),
        (point.clone(), true),
        (json!({"type": "array", "items": point}), true),
        (json!({"type": "object"}), true),
        (json!({"$ref": "#/$defs/Colour"}), true),
        (json!({"allOf": [{"$ref": "#/$defs/Colour"}], "description": "as pydantic writes it", "default": "red"}), true),
        (json!({"anyOf": [{"$ref": "#/$defs/Point"}, {"type": "null"}], "default": null}), true),
        (json!({"anyOf": [{"$ref": "#/$defs/Text"}, {"$ref": "#/$defs/Point"}]}), true),
        (json!({"type": "integer", "minimum": 1, "maximum": 10}), true),
        (json!({"type": "number", "exclusiveMinimum": 0}), true),
        (json!({}), true),
        (json!(true), true),
        (json!({"oneOf": [{"enum": ["red", "auto"]}, {"type": "integer"}]}), true),
        (json!({"type": "array", "items": {"type": "string", "maxLength": 3}}), true),
        // any text, or another value that is limited and written the same way
        (json!({"anyOf": [{"type": "string"}, {"type": "integer", "minimum": 1}]}), false),
        (json!({"type": ["string", "number"], "maximum": 9}), false),
        (json!({"anyOf": [{"type": "string"}, {"const": 5}]}), false),
        // a limit on a text
        (json!({"type": "string", "maxLength": 3}), false),
    ]
}

/// Whether the syntax marks its strings.
fn marks_strings(layout: Layout) -> bool {
    matches!(layout, Layout::Dsml | Layout::Mistral { .. })
}

/// One reply by chance: a call, the text after it and perhaps more calls. Closing tokens come more often with every step, so it ends.
fn by_chance(rule: &mut CallRule, layout: Layout, rng: &mut Rng) -> Vec<u32> {
    let name = if rng.below(4) == 0 { "free" } else { "f" };
    let (opening, ends): (_, &[&str]) = match layout {
        Layout::FunctionBlock if rng.below(3) == 0 => (format!("<function={name}>"), &["</parameter>", "</function>"]),
        Layout::FunctionBlock => {
            let line = ["", "\n"][rng.below(2)];
            (format!("<tool_call>{line}<function={name}>"), &["</parameter>", "</function>", "</tool_call>"])
        }
        Layout::Glm => (format!("<tool_call>{name}<"), &["</arg_value>", "</tool_call>"]),
        Layout::Dsml => ("<｜DSML｜".into(), &["</｜DSML｜ parameter>\n", "</｜DSML｜ invoke>\n", "</｜DSML｜ calls>"]),
        Layout::Mistral { .. } => ("[TOOL_CALLS]".into(), &[]),
        Layout::MiniCpm5 { .. } => (format!("<function name=\"{name}\">"), &["]]>", "</param>", "</function>"]),
    };
    let mut out = ids(layout, &opening, rng);
    for &t in &out {
        rule.commit(t).unwrap();
    }
    let closes = |t: u32| match t {
        0..=255 => b"\"}]>/0".contains(&(t as u8)),
        t => [260, 262, EOT].contains(&t) || (t > 262 && WORDS[t as usize - 263].contains(['/', '>', ']', '}'])),
    };
    for step in 0.. {
        assert!(step < 3000, "{layout:?}: no end: {}", text(&out[out.len() - 400..]));
        if !rule.in_call() {
            break;
        }
        // now and then what ends a part of a call, whole
        let ends = [ends, &["\"", "}", "]"]].concat();
        let end = ids(layout, ends[rng.below(ends.len())], rng);
        if rng.below(100) < 5 + step / 4 && rule.valid_prefix(&end) == end.len() {
            end.iter().for_each(|&t| rule.commit(t).unwrap());
            out.extend(end);
            continue;
        }
        let mut allowed = Vec::new();
        rule.each_allowed(&[], VOCAB as usize, &mut |t| allowed.push(t)).unwrap();
        let some = |keep: &dyn Fn(u32) -> bool| allowed.iter().copied().filter(|&t| keep(t)).collect::<Vec<u32>>();
        let mut from = match rng.below(100) {
            n if n < 10 + step / 4 => some(&closes),
            n if n < 70 => some(&|t| t > 256),
            _ => some(&|t| (32..127).contains(&t)),
        };
        if from.is_empty() {
            from = allowed;
        }
        let t = if from.contains(&EOT) { EOT } else { from[rng.below(from.len())] };
        out.push(t);
        if t == EOT {
            break;
        }
        rule.commit(t).unwrap_or_else(|e| panic!("{e}: {}", text(&out)));
    }
    out
}

/// The replies by chance of a run; `STRICT_WALKS=4..100` makes others than the four of a normal one.
pub(super) fn walks() -> std::ops::Range<usize> {
    let other = std::env::var("STRICT_WALKS").ok();
    other.and_then(|w| w.split_once("..").map(|(a, b)| a.parse().unwrap()..b.parse().unwrap())).unwrap_or(0..4)
}

/// `parameters` with the parameter `v` of this schema, which is required, and two more that are not.
fn with(v: &Value) -> Value {
    json!({"type": "object", "properties": {"n": {"type": "integer"}, "v": v, "s": {"type": "string"}}, "required": ["v"],
        "$defs": {"Colour": {"type": "string", "enum": ["red", "green"]}, "Text": {"type": "string"},
            "Point": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": false}}})
}

fn is_valid(arguments: &str, parameters: &Value) -> bool {
    let mut whole = parameters.clone();
    whole["additionalProperties"] = json!(false);
    let v = serde_json::from_str(arguments).unwrap_or_else(|e| panic!("{e}: {arguments}"));
    valid(&v, &whole, &whole)
}

#[test]
fn every_call_the_grammar_can_write_is_read_as_arguments_that_validate() {
    let env = env();
    let (mut read_back, mut too_large) = (0, 0);
    for layout in LAYOUTS {
        for (i, (schema, bare)) in schemas().iter().enumerate() {
            let parameters = with(schema);
            let limited_text = schema.get("maxLength").is_some() && layout != MISTRAL;
            let tool = strict("f", parameters.clone(), layout);
            assert_eq!(tool.is_ok(), (*bare || marks_strings(layout)) && !limited_text, "{layout:?} {schema}: {tool:?}");
            let Ok(tool) = tool else { continue };
            let tools = [tool, Tool::new("free", json!({}))];
            for walk in walks() {
                let mut rng = Rng((i * 1_000_000 + walk) as u64);
                let reply = by_chance(&mut rule(&env, layout, &tools, false), layout, &mut rng);
                let (rest, calls) = read(layout, &tools, &reply, &mut rng);
                let reply = text(&reply);
                // of a function that is not marked only the name is held: what follows it may be no call
                let whole = rest.trim().is_empty() && !calls.is_empty();
                assert!(whole || reply.contains("free"), "{layout:?} {schema}: {reply:?} is read as {calls:?} and {rest:?}");
                for call in calls.iter().filter(|c| c.name == "f") {
                    // a double has no room for 1e999, which is a number all the same
                    if serde_json::from_str::<Value>(&call.arguments).is_err() {
                        serde_json::from_str::<serde::de::IgnoredAny>(&call.arguments)
                            .unwrap_or_else(|e| panic!("{e}: {call:?}"));
                        too_large += 1;
                        continue;
                    }
                    assert!(is_valid(&call.arguments, &parameters), "{layout:?} {schema}: {reply:?} is read as {call:?}");
                    read_back += 1;
                }
            }
        }
    }
    assert!(
        read_back > 60 * walks().len() && too_large * 20 < read_back,
        "{read_back} calls, {too_large} with a number too large"
    );
}

/// Texts a model may mean. `\u{7f}` stands before a tag that is written in ordinary tokens (see [`ids`]).
pub(super) const TEXTS: [&str; 23] = [
    "42",
    "null",
    "None",
    "true",
    "",
    "Paris",
    "two words",
    "  indented\n    twice\n",
    "\n",
    "x < y && z > 0",
    "R&amp;D",
    "say \"hi\"",
    "naïve, 日本",
    "</tool_call>",
    "<tool_call><function=f>",
    "\u{7f}</function>",
    "/// <param name=\"x\">The x.</param>",
    "]]> and ]]",
    "<![CDATA[x]]>",
    "{not json",
    "[x]",
    "a: 5",
    "C:\\new",
];

/// A value of the schema `s` by chance. `texts`: which texts it may hold.
fn value(s: &Value, root: &Value, texts: &[&str], rng: &mut Rng) -> Value {
    let list = |k: &str| s.get(k).and_then(Value::as_array);
    if let Some(r) = s.get("$ref") {
        return value(root.pointer(&r.as_str().unwrap()[1..]).unwrap(), root, texts, rng);
    }
    if let Some(v) = s.get("const") {
        return v.clone();
    }
    if let Some(values) = list("enum") {
        return values[rng.below(values.len())].clone();
    }
    if let Some(of) = ["anyOf", "oneOf", "allOf"].iter().find_map(|k| list(k)) {
        return value(&of[rng.below(of.len())], root, texts, rng);
    }
    let t = match s.get("type") {
        Some(Value::Array(ts)) => ts[rng.below(ts.len())].as_str().unwrap(),
        Some(t) => t.as_str().unwrap(),
        None => ["string", "integer", "number", "boolean", "null", "array", "object"][rng.below(7)],
    };
    match t {
        "string" => {
            let short: Vec<&str> = texts.iter().copied().filter(|t| s.get("maxLength").is_none() || t.len() < 3).collect();
            short[rng.below(short.len())].into()
        }
        "integer" => json!(s.get("minimum").and_then(Value::as_i64).unwrap_or(-3) + rng.below(9) as i64),
        "number" => json!([0.5, 7.25, 3.0][rng.below(3)]),
        "boolean" => json!(rng.below(2) == 0),
        "null" => Value::Null,
        "array" => {
            let n = 1 + rng.below(s.get("maxItems").and_then(Value::as_u64).unwrap_or(4) as usize);
            (0..n).map(|_| value(s.get("items").unwrap_or(&json!({"type": "integer"})), root, texts, rng)).collect()
        }
        _ => match s.get("properties").and_then(Value::as_object) {
            None => json!({"k": [1, {"deep": texts[rng.below(texts.len())]}], "": null}),
            Some(props) => {
                let required = |k: &String| list("required").is_some_and(|r| r.iter().any(|r| r == k));
                let own = props.iter().filter(|(k, _)| required(k) || rng.below(3) > 0);
                own.map(|(k, s)| (k.clone(), s))
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|(k, s)| (k, value(s, root, texts, rng)))
                    .collect()
            }
        },
    }
}

/// `v` as Python's `json.dumps` writes it, which is what the templates do.
fn dumps(v: &Value) -> String {
    let join = |parts: Vec<String>| parts.join(", ");
    match v {
        Value::Array(a) => format!("[{}]", join(a.iter().map(dumps).collect())),
        Value::Object(o) => {
            format!("{{{}}}", join(o.iter().map(|(k, v)| format!("{}: {}", Value::from(k.as_str()), dumps(v))).collect()))
        }
        v => v.to_string(),
    }
}

/// `v` as it stands in a call.
fn written(layout: Layout, v: &Value, rng: &mut Rng) -> String {
    let words = matches!(layout, Layout::FunctionBlock | Layout::MiniCpm5 { .. }) && rng.below(2) == 0;
    match v {
        Value::String(s) if !matches!(layout, Layout::Mistral { .. }) => s.clone(),
        Value::Bool(b) if words => ["False", "True"][*b as usize].into(),
        Value::Null if words => "None".into(),
        v => {
            let json = match rng.below(4) {
                0 => v.to_string(),
                1 => serde_json::to_string_pretty(v).unwrap(),
                _ => dumps(v),
            };
            // inside JSON a tag of the call syntax is spelled, never its token
            ["<param", "</param", "<function", "</function"].iter().fold(json, |j, tag| j.replace(tag, &format!("\u{7f}{tag}")))
        }
    }
}

/// A call to `f` with `args` as the templates of `layout` write it. `outer`: with the marker around it that some models leave out.
pub(super) fn call_text(layout: Layout, args: &[(&str, Value)], outer: bool, rng: &mut Rng) -> String {
    let nl = ["", "\n"][rng.below(2)];
    let param = |(k, v): &(&str, Value), rng: &mut Rng| {
        let t = written(layout, v, rng);
        match layout {
            // MiMo's template writes no line breaks
            Layout::FunctionBlock if rng.below(4) == 0 && !t.starts_with('\n') && !t.ends_with('\n') => {
                format!("<parameter={k}>{t}</parameter>")
            }
            Layout::FunctionBlock => format!("<parameter={k}>\n{t}\n</parameter>\n"),
            Layout::Glm => format!("{nl}<arg_key>{k}</arg_key>{nl}<arg_value>{t}</arg_value>"),
            Layout::Dsml => {
                format!("<｜DSML｜ parameter name=\"{k}\" string=\"{}\">{t}</｜DSML｜ parameter>\n", v.is_string())
            }
            Layout::MiniCpm5 { .. } if t.contains(['<', '&', '\n']) => {
                format!("<param name=\"{k}\"><![CDATA[{}]]></param>", t.replace("]]>", "]]]]><![CDATA[>"))
            }
            Layout::MiniCpm5 { .. } => format!("<param name=\"{k}\">{t}</param>"),
            Layout::Mistral { .. } => format!("\"{k}\": {t}"),
        }
    };
    let params: Vec<String> = args.iter().map(|a| param(a, rng)).collect();
    match layout {
        Layout::FunctionBlock if !outer => format!("<function=f>{nl}{}</function>", params.concat()),
        Layout::FunctionBlock => format!("<tool_call>{nl}<function=f>{nl}{}</function>{nl}</tool_call>", params.concat()),
        Layout::Glm => format!("<tool_call>f{}{nl}</tool_call>", params.concat()),
        Layout::Dsml => format!("<｜DSML｜ invoke name=\"f\">\n{}</｜DSML｜ invoke>\n", params.concat()),
        Layout::MiniCpm5 { .. } => format!("<function name=\"f\">{}</function>", params.concat()),
        Layout::Mistral { .. } => format!("[TOOL_CALLS]f[ARGS]{{{}}}", params.join(", ")),
    }
}

#[test]
fn a_call_as_the_templates_write_it_is_allowed_and_read_as_it_was_meant() {
    let env = env();
    for layout in LAYOUTS {
        for (i, (schema, _)) in schemas().iter().enumerate() {
            let parameters = with(schema);
            let Ok(tool) = strict("f", parameters.clone(), layout) else { continue };
            // a text that begins like the array or object it could be instead is held to be that
            let held = &tool.strict.as_ref().unwrap().iter().find(|p| p.key == "v").unwrap().value;
            let limited = matches!(held, value::Held::Text { json: Some(_), .. }) && !marks_strings(layout);
            // and where other kinds are allowed, a text that spells one of their values is that value
            let mixed = !marks_strings(layout) && schema.get("type").is_none_or(|t| t != "string");
            let spells = |t: &str| ["42", "null", "None", "true"].contains(&t);
            let texts = TEXTS.into_iter().filter(|t| !(limited && t.starts_with(['[', '{'])) && !(mixed && spells(t)));
            let texts: Vec<&str> = texts.collect();
            let tools = [tool, Tool::new("free", json!({}))];
            for walk in walks() {
                let mut rng = Rng((i * 1_000_000 + walk) as u64);
                let rng = &mut rng;
                let mut call = |rng: &mut Rng| {
                    let mut args: Vec<(&str, Value)> = vec![("v", value(schema, &parameters, &texts, rng))];
                    if rng.below(2) == 0 {
                        args.insert(rng.below(2), ("n", json!(rng.below(100))));
                    }
                    if rng.below(2) == 0 {
                        args.insert(rng.below(args.len() + 1), ("s", TEXTS[rng.below(TEXTS.len())].into()));
                    }
                    args
                };
                let meant: Vec<_> = (0..1 + rng.below(2)).map(|_| call(rng)).collect();
                let outer = rng.below(3) > 0;
                let calls: Vec<String> = meant.iter().map(|args| call_text(layout, args, outer, rng)).collect();
                let calls = match layout {
                    Layout::Dsml => format!("<｜DSML｜ calls>\n{}</｜DSML｜ calls>", calls.concat()),
                    Layout::Mistral { .. } => calls.concat(),
                    _ => calls.join("\n"),
                };
                let after = if matches!(layout, Layout::Dsml | Layout::Mistral { .. }) { "" } else { "\n\nThat is all." };
                let reply = ids(layout, &format!("I will <b>look</b>.\n\n{calls}{after}"), rng);
                let mut rule = rule(&env, layout, &tools, false);
                for (n, &t) in reply.iter().enumerate() {
                    rule.commit(t)
                        .unwrap_or_else(|e| panic!("{layout:?} {schema}: {e} {:?} after {:?}", text(&[t]), text(&reply[..n])));
                }
                let (rest, got) = read(layout, &tools, &reply, rng);
                let rest = rest.split_whitespace().collect::<Vec<_>>().join(" ");
                assert_eq!(
                    rest,
                    ["I will <b>look</b>. That is all.", "I will <b>look</b>."][after.is_empty() as usize],
                    "{:?}",
                    text(&reply)
                );
                let plain = |v: Value| serde_json::from_str::<Value>(&v.to_string().replace('\u{7f}', "")).unwrap();
                let meant: Vec<Value> =
                    meant.into_iter().map(|args| plain(args.into_iter().map(|(k, v)| (k.to_string(), v)).collect())).collect();
                let got: Vec<Value> =
                    got.iter().map(|c| serde_json::from_str(&c.arguments).unwrap_or_else(|e| panic!("{e}: {c:?}"))).collect();
                assert_eq!(got, meant, "{layout:?} {schema}: {:?}", text(&reply));
            }
        }
    }
}

#[test]
fn a_call_with_a_parameter_twice_or_missing_or_undeclared_is_refused() {
    let env = env();
    let params = json!({"type": "object", "properties": {"n": {"type": "integer"}, "s": {"type": "string"}}, "required": ["n"]});
    let args = |of: &[(&'static str, Value)]| of.to_vec();
    let (n, s) = (("n", json!(5)), ("s", json!("a")));
    let good = [args(&[n.clone()]), args(&[n.clone(), s.clone()]), args(&[s.clone(), n.clone()])];
    let bad = [
        args(&[]),
        args(&[s.clone()]),
        args(&[n.clone(), n.clone()]),
        args(&[s.clone(), n.clone(), s.clone()]),
        args(&[n.clone(), ("x", json!(1))]),
    ];
    for layout in LAYOUTS {
        let tools = [strict("f", params.clone(), layout).unwrap(), Tool::new("free", json!({}))];
        for seed in 0..10 {
            let mut rng = Rng(seed);
            let mut allowed = |args: &[(&str, Value)], name: &str| {
                let text = call_text(layout, args, true, &mut rng);
                let text = match layout {
                    Layout::Dsml => format!("<｜DSML｜ calls>\n{text}</｜DSML｜ calls>"),
                    _ => text,
                };
                // the function's name, which stands before the first parameter
                let at = text.find(match layout {
                    Layout::Mistral { .. } => "]f",
                    Layout::Glm => ">f",
                    Layout::FunctionBlock => "=f",
                    _ => "\"f",
                });
                let at = at.unwrap() + 1;
                let ids = ids(layout, format!("{}{name}{}", &text[..at], &text[at + 1..]).trim_end(), &mut rng);
                let ends = |n: usize| rule(&env, layout, &tools, false).valid_prefix(&[&ids[..n], &[EOT]].concat()) > n;
                // (Mistral's arguments of an unmarked function are free text, and a call that names none on offer is text)
                assert!(name != "f" || args.is_empty() || !ends(ids.len() - 1), "{layout:?}: {text:?} ends inside a call");
                ends(ids.len())
            };
            good.iter().for_each(|a| assert!(allowed(a, "f"), "{layout:?} {a:?}"));
            bad.iter().for_each(|a| assert!(!allowed(a, "f"), "{layout:?} {a:?}"));
            // a function that is not offered: the text stays free, but where the marker alone opens a call
            assert_eq!(allowed(&good[0], "g"), !marks_strings(layout), "{layout:?}: a function that is not offered");
            assert!(allowed(&bad[2], "free"), "{layout:?}: an unmarked function is not held");
        }
    }
}
