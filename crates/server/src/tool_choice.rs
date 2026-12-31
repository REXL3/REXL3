//! `tool_choice` `"required"` and a named function (`{"type": "function", "function": {"name": ...}}`) on chat completions: the reply after
//! the reasoning block is held, token by token, to one or more tool calls in the family's own call syntax (`ChatFormat::tool_syntax`),
//! through the same engine constraint as `response_format` (`structured::GrammarRule`).
//!
//! **The grammar.** One call is the family's block with the function name taken from the allowed set (every tool for `"required"`, the
//! named one otherwise) and that function's parameters in their declared order: every `required` parameter present, each optional one
//! present or not, no undeclared one. A value is typed from its schema: `integer`, `number` and `boolean` as JSON literals, `object` and
//! `array` as JSON values of that schema, anything else (a string, a union, an untyped value) as text that cannot contain the block's
//! closing tag. A function marked `strict` is held closer: to its whole schema, with its parameters in any order (`strict_tools`). Calls follow
//! one another as the template writes them; `parallel_tool_calls: false` allows exactly one, and so does a function
//! called by name, as OpenAI's API has it: a model held to one function that does not fit the question would otherwise go on calling it
//! until `max_tokens`. Nothing else is allowed after the reasoning block: no text before, between or after the calls.
//!
//! **What the client gets.** The calls (`finish_reason` `tool_calls`), never free text. A reply that `max_tokens` cuts inside a call ends with
//! `finish_reason` `length` and no complete call, as OpenAI's does.
//!
//! **A model that writes its own reasoning block** may still open it first (`structured::OwnBlocks`), as in a `response_format` reply.
//!
//! The call syntaxes are recognised by what the family's own parser reads (so a new family that reuses one needs nothing here): the function
//! block (Qwen, MiMo, MiniCPM-V, Nemotron, LFM3), the GLM block (GLM, Ling), DeepSeek's DSML block, MiniCPM5's tags, which are control
//! tokens, and Mistral's calls (NemoChonk), whose arguments are one JSON object between control tokens.
use crate::api::ApiError;
use crate::field_policy::bad;
use crate::formats::mistral;
use crate::tools::{ToolSchemas, ToolSyntax, DSML_OPEN, MINICPM5_OPEN};
use serde_json::Value;

/// A request's `tool_choice`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

impl ToolChoice {
    /// Read and check `tool_choice` against the request's `tools` (absent or null is `auto`).
    pub fn parse(body: &Value) -> Result<Self, ApiError> {
        const P: &str = "tool_choice";
        let names: Vec<&str> = body
            .get("tools")
            .and_then(Value::as_array)
            .map(|t| t.iter().filter_map(|t| t.get("function")?.get("name")?.as_str()).collect())
            .unwrap_or_default();
        let choice = match body.get(P) {
            None | Some(Value::Null) => return Ok(Self::Auto),
            Some(Value::String(s)) => match s.as_str() {
                "auto" => return Ok(Self::Auto),
                "none" => return Ok(Self::None),
                "required" => Self::Required,
                other => {
                    return Err(bad(P, format!("tool_choice {other:?} is not supported; use auto, none, required or a function")))
                }
            },
            Some(Value::Object(o)) => {
                if o.get("type").and_then(Value::as_str) != Some("function") {
                    return Err(bad(P, "tool_choice object must have type \"function\""));
                }
                if let Some(k) = o.keys().find(|k| !["type", "function"].contains(&k.as_str())) {
                    return Err(bad(P, format!("tool_choice.{k} is not supported")));
                }
                let f = o
                    .get("function")
                    .and_then(Value::as_object)
                    .ok_or_else(|| bad(P, "tool_choice.function must be an object"))?;
                if let Some(k) = f.keys().find(|k| k.as_str() != "name") {
                    return Err(bad(P, format!("tool_choice.function.{k} is not supported")));
                }
                let name =
                    f.get("name").and_then(Value::as_str).ok_or_else(|| bad(P, "tool_choice.function.name must be a string"))?;
                if !names.contains(&name) {
                    return Err(bad(P, format!("tool_choice names function {name:?}, which is not in tools")));
                }
                Self::Named(name.to_string())
            }
            Some(_) => return Err(bad(P, "tool_choice must be a string or an object")),
        };
        if names.is_empty() {
            return Err(bad(P, "tool_choice required or a named function needs a non-empty tools list"));
        }
        Ok(choice)
    }

    /// Whether the reply must be tool calls.
    pub fn forces(&self) -> bool {
        matches!(self, Self::Required | Self::Named(_))
    }

    /// Whether the reply is exactly one call, whatever `parallel_tool_calls` says: a function called by name.
    pub fn calls_once(&self) -> bool {
        matches!(self, Self::Named(_))
    }
}

/// A function the reply may call.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    /// Its `parameters` schema.
    pub params: Value,
    /// What the arguments of a function marked `strict` are held to.
    pub strict: Option<Vec<crate::strict_tools::Param>>,
}

impl Tool {
    /// A function that is not marked `strict`.
    pub fn new(name: impl Into<String>, params: Value) -> Self {
        Self { name: name.into(), params, strict: None }
    }
}

/// The call syntaxes this module writes grammars for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`
    FunctionBlock,
    /// `<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value></tool_call>`
    Glm,
    /// `<｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n<｜DSML｜ parameter name="KEY" string="true|false">VALUE</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>`
    Dsml,
    /// `[TOOL_CALLS]NAME[ARGS]{"KEY": VALUE}`, the two markers being the control tokens of these ids.
    Mistral { calls: u32, args: u32 },
    /// `<function name="NAME"><param name="KEY">VALUE</param></function>`: `<function`, `</function>`, `<param` and `</param>` are the control
    /// tokens of these ids. A value that holds `<` stands in `<![CDATA[...]]>`.
    MiniCpm5 { function: u32, end_function: u32, param: u32, end_param: u32 },
}

impl Layout {
    /// Which syntax `syntax` is, by what its own parser reads; `None` for one this module has no grammar for. `control` gives the id of a
    /// marker that is a control token in the model's tokenizer (`Tok::control_id`).
    pub fn of(syntax: &ToolSyntax, control: &dyn Fn(&str) -> Option<u32>) -> Option<Self> {
        if syntax.open == mistral::TOOL_SYNTAX.open {
            return Some(Self::Mistral { calls: control(mistral::CALLS)?, args: control(mistral::ARGS)? });
        }
        if syntax.open == MINICPM5_OPEN {
            return Some(Self::MiniCpm5 {
                function: control("<function")?,
                end_function: control("</function>")?,
                param: control("<param")?,
                end_param: control("</param>")?,
            });
        }
        let layout = Self::of_text(syntax)?;
        // these grammars write the markers as text, which never matches a control token
        layout.markers().iter().all(|m| control(m).is_none()).then_some(layout)
    }

    /// Whether the calls are read by the ids of their markers: a reply returned as raw text (`skip_special_tokens: false`) has no readable
    /// call. (MiniCPM5's markers are control tokens too, but its reader writes them out and reads the calls from the text.)
    pub fn by_id(self) -> bool {
        matches!(self, Self::Mistral { .. })
    }

    /// The markers that open a call in the text of a reply, as its reader finds them.
    pub(crate) fn openings(self) -> &'static [&'static str] {
        match self {
            // a model may leave the outer marker out (`ToolSyntax::bare`)
            Self::FunctionBlock => &["<tool_call>", "<function="],
            Self::Glm => &["<tool_call>"],
            Self::Dsml => &["<｜DSML｜"],
            Self::MiniCpm5 { .. } => &[MINICPM5_OPEN],
            Self::Mistral { .. } => &[],
        }
    }

    /// The control token that opens a call.
    pub(crate) fn opening_token(self) -> Option<u32> {
        match self {
            Self::Mistral { calls, .. } => Some(calls),
            Self::MiniCpm5 { function, .. } => Some(function),
            _ => None,
        }
    }

    /// The markers its grammar writes as text.
    fn markers(self) -> &'static [&'static str] {
        match self {
            Self::FunctionBlock => &["<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>"],
            Self::Glm => &["<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"],
            Self::Dsml => &["｜DSML｜"],
            Self::Mistral { .. } | Self::MiniCpm5 { .. } => &[],
        }
    }

    fn of_text(syntax: &ToolSyntax) -> Option<Self> {
        if syntax.open == DSML_OPEN {
            return Some(Self::Dsml);
        }
        if syntax.open != "<tool_call>" || syntax.close != "</tool_call>" {
            return None;
        }
        let probe = ToolSchemas::default();
        let read = |block: &str| (syntax.parse)(block, &probe).map(|c| (c.name, c.arguments));
        let want = Some(("f".to_string(), "{\"k\":\"v\"}".to_string()));
        if read("\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n") == want {
            Some(Self::FunctionBlock)
        } else if read("f<arg_key>k</arg_key><arg_value>v</arg_value>") == want {
            Some(Self::Glm)
        } else {
            None
        }
    }
}

/// A Lark string literal of `s`.
pub(crate) fn lit(s: &str) -> String {
    serde_json::to_string(s).expect("a string serializes")
}

/// The JSON kinds a parameter schema names, when it names exactly one simple `type`.
fn simple_type(schema: &Value) -> Option<&str> {
    schema.get("type").and_then(Value::as_str)
}

/// How a syntax writes one parameter.
struct Item {
    /// The grammar of what precedes the value.
    head: String,
    /// What ends the value.
    tail: Tail,
    /// Whether a line break may stand on each side of the value and after `tail`, as its parser reads it.
    breaks: bool,
}

/// What ends a value.
enum Tail {
    /// This text, wherever it comes first.
    Text(&'static str),
    /// The control token of this id, which no text matches. A value may stand in `<![CDATA[...]]>`, and one that holds `<` must: its parser
    /// reads the reply as text, where a tag spelled inside a value would end it.
    Token(u32),
}

/// An optional line break.
pub(crate) const BREAK: &str = "\"\\n\"?";

/// What encloses a value that is read as written.
pub(crate) const CDATA: &str = "<![CDATA[";
pub(crate) const CDATA_END: &str = "]]>";

/// The grammar of one value and what ends it: typed from its schema, or text that ends at the first `tail` (a lazy rule, so a value can hold
/// anything but the closing tag itself). Returns the expansion to put in the call's sequence.
fn value_rule(schema: &Value, root: &Value, item: &Item, rule: &str, out: &mut Vec<String>) -> String {
    let breaks = item.breaks;
    let tail = match item.tail {
        Tail::Text(t) => lit(t),
        Tail::Token(id) => format!("<[{id}]>"),
    };
    let cdata = matches!(item.tail, Tail::Token(_));
    let typed = |value: &str| if breaks { format!("{BREAK} {value} {BREAK} {tail}") } else { format!("{value} {tail}") };
    // a typed literal is a token: an UPPERCASE terminal
    let terminal = |re: &str, out: &mut Vec<String>| {
        let name = rule.to_uppercase();
        out.push(format!("{name}: {re}"));
        typed(&name)
    };
    // a string enum: one of its values, written as the template writes a string (verbatim)
    let enum_strings: Option<Vec<&str>> = schema
        .get("enum")
        .and_then(Value::as_array)
        .filter(|_| simple_type(schema).is_none_or(|t| t == "string"))
        .and_then(|a| a.iter().map(Value::as_str).collect());
    if let Some(values) = enum_strings.filter(|v| !v.is_empty()) {
        // where a value may stand in CDATA, the ones its template puts there do
        let spelled =
            |v: &&str| if cdata && v.contains(['<', '&', '\n']) { lit(&format!("{CDATA}{v}{CDATA_END}")) } else { lit(v) };
        return terminal(&values.iter().map(spelled).collect::<Vec<_>>().join(" | "), out);
    }
    match simple_type(schema) {
        Some("integer") => terminal("/-?(0|[1-9][0-9]*)/", out),
        Some("number") => terminal("/-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?/", out),
        // as the family parsers read them: JSON, or Python's spelling, which some templates write (Nemotron's renders `True`)
        Some("boolean") => terminal("\"true\" | \"false\" | \"True\" | \"False\"", out),
        Some("null") => terminal("\"null\" | \"None\"", out),
        Some("object") | Some("array") => {
            let mut s = schema.clone();
            if let Some(o) = s.as_object_mut() {
                // the function's own definitions, so a `$ref` inside the value resolves as it does in the whole `parameters` schema
                for defs in ["$defs", "definitions"] {
                    if let Some(d) = root.get(defs).filter(|_| !o.contains_key(defs)) {
                        o.insert(defs.into(), d.clone());
                    }
                }
                o.remove("description");
            }
            out.push(json_rule(rule, s));
            if cdata {
                typed(&format!("({rule} | {} {rule} {})", lit(CDATA), lit(CDATA_END)))
            } else {
                typed(rule)
            }
        }
        _ if cdata => {
            let plain = format!("{}_TEXT", rule.to_uppercase());
            out.push(format!("{plain}: /[^<]+/"));
            // one section after another is how XML writes a text that holds the end of a section
            out.push(format!("{rule}[suffix={}]: /(?s:.*)/", lit(CDATA_END)));
            typed(&format!("({plain}? | ({} {rule})+)", lit(CDATA)))
        }
        _ => {
            out.push(format!("{rule}[suffix={tail}]: /(?s:.*)/"));
            rule.to_string()
        }
    }
}

/// The rule of a JSON value of `schema`, on one line with the separators of Python's `json.dumps`, which the templates write.
pub(crate) fn json_rule(rule: &str, mut schema: Value) -> String {
    if let Some(o) = schema.as_object_mut() {
        o.insert(
            "x-guidance".into(),
            serde_json::json!({"item_separator": ", ", "key_separator": ": ", "whitespace_flexible": false}),
        );
    }
    format!("{rule}: %json {}", serde_json::to_string(&schema).expect("a value serializes"))
}

/// A function's `parameters` as the schema of one JSON object. As in the other syntaxes an undeclared parameter is not written, unless the
/// schema says what else it takes (`additionalProperties`).
fn arguments_schema(params: &Value) -> Value {
    let mut o = params.as_object().cloned().unwrap_or_default();
    o.insert("type".into(), "object".into());
    o.entry("additionalProperties").or_insert(Value::Bool(false));
    Value::Object(o)
}

/// The parameters of one call in a syntax that writes each on its own, in their declared order: `write` gives how, from the key and its
/// schema.
fn parameters(call: usize, params: &Value, rules: &mut Vec<String>, write: impl Fn(&str, &Value) -> Item) -> String {
    let required: Vec<&str> = params
        .get("required")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let props = params.get("properties").and_then(Value::as_object);
    let items: Vec<String> = props
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(j, (key, schema))| {
            let item = write(key, schema);
            let value = value_rule(schema, params, &item, &format!("v{call}_{j}"), rules);
            let item = format!("{} {value}{}", item.head, if item.breaks { format!(" {BREAK}") } else { String::new() });
            if required.contains(&key.as_str()) {
                item
            } else {
                format!("({item})?")
            }
        })
        .collect();
    items.join(" ")
}

/// The Lark grammar of a forced reply in `layout`: calls to `tools`, one or more (`one`: exactly one).
pub fn grammar(layout: Layout, tools: &[Tool], one: bool) -> String {
    let mut rules: Vec<String> = Vec::new();
    let mut calls: Vec<String> = Vec::new();
    for (i, Tool { name, params, strict }) in tools.iter().enumerate() {
        let held = strict.as_ref().map(|p| crate::strict_tools::call(layout, i, name, p, &mut rules));
        let call = match (layout, held) {
            (Layout::FunctionBlock, Some(call)) => format!("\"<tool_call>\" {BREAK} {call} {BREAK} \"</tool_call>\""),
            (Layout::Glm, Some(call)) => format!("\"<tool_call>\" {call} {BREAK} \"</tool_call>\""),
            (_, Some(call)) => call,
            (Layout::FunctionBlock, None) => {
                // most templates of this syntax put each tag and value on a line of its own; MiMo's writes no line break
                let p = parameters(i, params, &mut rules, |key, _| Item {
                    head: lit(&format!("<parameter={key}>")),
                    tail: Tail::Text("</parameter>"),
                    breaks: true,
                });
                format!(
                    "\"<tool_call>\" {BREAK} {} {BREAK} {p} \"</function>\" {BREAK} \"</tool_call>\"",
                    lit(&format!("<function={name}>"))
                )
            }
            (Layout::Glm, None) => {
                // GLM writes no whitespace; Ling's template (same syntax) puts a newline before each key and value: the parser takes both
                let p = parameters(i, params, &mut rules, |key, _| {
                    let key = lit(&format!("<arg_key>{key}</arg_key>"));
                    Item {
                        head: format!("{BREAK} {key} {BREAK} \"<arg_value>\""),
                        tail: Tail::Text("</arg_value>"),
                        breaks: false,
                    }
                });
                format!("{} {p} {BREAK} \"</tool_call>\"", lit(&format!("<tool_call>{name}")))
            }
            (Layout::Dsml, None) => {
                let p = parameters(i, params, &mut rules, |key, schema| {
                    let is_str = simple_type(schema).is_none_or(|t| t == "string");
                    let head = lit(&format!("<｜DSML｜ parameter name=\"{key}\" string=\"{is_str}\">"));
                    Item { head, tail: Tail::Text("</｜DSML｜ parameter>\n"), breaks: false }
                });
                format!("{} {p} {}", lit(&format!("<｜DSML｜ invoke name=\"{name}\">\n")), lit("</｜DSML｜ invoke>\n"))
            }
            (Layout::Mistral { calls, args }, None) => {
                rules.push(json_rule(&format!("args{i}"), arguments_schema(params)));
                format!("<[{calls}]> {} <[{args}]> args{i}", lit(name))
            }
            (Layout::MiniCpm5 { function, end_function, param, end_param }, None) => {
                let named = |name: &str| lit(&format!(" name=\"{name}\">"));
                let p = parameters(i, params, &mut rules, |key, _| Item {
                    head: format!("<[{param}]> {}", named(key)),
                    tail: Tail::Token(end_param),
                    breaks: false,
                });
                format!("<[{function}]> {} {p} <[{end_function}]>", named(name))
            }
        };
        calls.push(format!("call{i}"));
        rules.push(format!("call{i}: {call}"));
    }
    let call = format!("call: {}", calls.join(" | "));
    // the separator the templates put after the reasoning close (`</think>\n\n`, DeepSeek's `\n\n` before its calls block) may come first
    let start = match (layout, one) {
        (Layout::Dsml, true) => format!("start: LEAD? {} call {}", lit("<｜DSML｜ calls>\n"), lit("</｜DSML｜ calls>")),
        (Layout::Dsml, false) => format!("start: LEAD? {} call+ {}", lit("<｜DSML｜ calls>\n"), lit("</｜DSML｜ calls>")),
        // a line break after a call may also be the last thing in the reply: Nemotron's template writes one before the end of the turn
        (Layout::FunctionBlock | Layout::Glm | Layout::MiniCpm5 { .. }, false) => {
            format!("start: LEAD? call ({BREAK} call)* {BREAK}")
        }
        // nothing stands between Mistral's reasoning close and its calls, or between two calls
        (Layout::Mistral { .. }, false) => "start: call+".to_string(),
        (Layout::Mistral { .. }, true) => "start: call".to_string(),
        (_, true) => "start: LEAD? call".to_string(),
    };
    let mut g = vec![start, crate::structured::LEAD.to_string(), call];
    g.extend(rules);
    if tools.iter().any(|t| t.strict.is_some()) {
        g.push(crate::strict_tools::blanks());
    }
    g.join("\n")
}

/// The most bytes a call to one of `tools` writes before its first value: the fixed text of a layout (DSML's is the longest, 92 bytes), the
/// function's name and a parameter's.
pub fn head_bytes(tools: &[Tool]) -> usize {
    let key = |params: &Value| {
        let props = params.get("properties").and_then(Value::as_object);
        props.into_iter().flatten().map(|(k, _)| k.len()).max().unwrap_or(0)
    };
    92 + tools.iter().map(|t| t.name.len() + key(&t.params)).max().unwrap_or(0)
}

/// The tools the reply may call: the named one when `tool_choice` names one, every tool otherwise. One marked `strict` is held to its schema
/// in `layout`; `Err` names the part of it that cannot be.
pub fn allowed_tools(body: &Value, choice: &ToolChoice, layout: Layout) -> Result<Vec<Tool>, ApiError> {
    let functions = body.get("tools").and_then(Value::as_array).into_iter().flatten().filter_map(|t| t.get("function"));
    functions
        .filter_map(|f| Some((f, f.get("name")?.as_str()?)))
        .filter(|(_, name)| !matches!(choice, ToolChoice::Named(want) if want != name))
        .map(|(f, name)| {
            let params = f.get("parameters").cloned().filter(|p| !p.is_null()).unwrap_or_else(|| serde_json::json!({}));
            let strict = match crate::strict_tools::marked(f) {
                false => None,
                true => Some(crate::strict_tools::plan(name, &params, layout)?),
            };
            Ok(Tool { name: name.to_string(), params, strict })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structured::GrammarEnv;
    use gb_engine::TokenConstraint;
    use llguidance::api::TopLevelGrammar;
    use serde_json::json;

    /// The control tokens of the calls of Mistral and of MiniCPM5, from id 257 on.
    const CONTROL: [&str; 6] = ["[TOOL_CALLS]", "[ARGS]", "<function", "</function>", "<param", "</param>"];

    /// A byte-level vocabulary, the end-of-turn token (id 256) and `CONTROL`.
    fn env() -> GrammarEnv {
        let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        words.push(b"\xFF<eot>".to_vec());
        words.extend(CONTROL.map(|w| [b"\xFF", w.as_bytes()].concat()));
        GrammarEnv::from_words(words, 256).unwrap()
    }

    const MISTRAL: Layout = Layout::Mistral { calls: 257, args: 258 };
    const MINICPM5: Layout = Layout::MiniCpm5 { function: 259, end_function: 260, param: 261, end_param: 262 };

    /// `text` as this vocabulary's tokens: the markers of a layout that has control tokens for them, every other text as bytes.
    fn ids(layout: Layout, text: &str) -> Vec<u32> {
        let markers = match layout {
            Layout::Mistral { .. } => 0..2,
            Layout::MiniCpm5 { .. } => 2..6,
            _ => 0..0,
        };
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            match markers.clone().map(|i| (CONTROL[i], 257 + i as u32)).find(|(m, _)| rest.starts_with(m)) {
                Some((m, id)) => {
                    out.push(id);
                    rest = &rest[m.len()..];
                }
                None => {
                    out.push(rest.as_bytes()[0] as u32);
                    rest = match rest.char_indices().nth(1) {
                        Some((n, _)) => {
                            out.extend(rest.as_bytes()[1..n].iter().map(|&b| b as u32));
                            &rest[n..]
                        }
                        None => {
                            out.extend(rest.as_bytes()[1..].iter().map(|&b| b as u32));
                            ""
                        }
                    };
                }
            }
        }
        out
    }

    fn tools() -> Vec<Tool> {
        vec![
            Tool::new(
                "get_weather",
                json!({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "celsius": {"type": "boolean"}}, "required": ["city"]}),
            ),
            Tool::new(
                "add",
                json!({"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}),
            ),
            Tool::new(
                "codes",
                json!({"type": "object", "properties": {"codes": {"type": "array", "items": {"type": "string"}}}, "required": ["codes"]}),
            ),
            Tool::new("now", json!({})),
            Tool::new(
                "paint",
                json!({"type": "object", "$defs": {"Rgb": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3}},
                "properties": {"colour": {"type": "string", "enum": ["red", "green"]}, "rgb": {"type": "object", "properties": {"v": {"$ref": "#/$defs/Rgb"}}, "required": ["v"]}},
                "required": ["colour", "rgb"]}),
            ),
        ]
    }

    /// Whether `text` then the end of turn is a complete reply under the grammar.
    fn accepts(layout: Layout, tools: &[Tool], one: bool, text: &str) -> bool {
        let e = env();
        let lark = grammar(layout, tools, one);
        let m = match e.compile(TopLevelGrammar::from_lark(lark.clone()), "tool_choice") {
            Ok(m) => m,
            Err(err) => panic!("{}\n{lark}", err.message),
        };
        let mut r = crate::structured::GrammarRule::new(m, &e, false, None, vec![256], Default::default());
        for t in ids(layout, text) {
            if r.valid_prefix(&[t]) != 1 {
                return false;
            }
            r.commit(t).unwrap();
        }
        r.valid_prefix(&[256]) == 1
    }

    #[test]
    fn the_templates_own_renderings_are_accepted_and_nothing_else() {
        let t = tools();
        let fb = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis, \"FR\"\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        assert!(accepts(Layout::FunctionBlock, &t, false, fb));
        assert!(accepts(Layout::FunctionBlock, &t, false, &format!("{fb}\n{fb}")));
        assert!(accepts(Layout::FunctionBlock, &t, false, &format!("{fb}\n")), "a line break before the end of the turn");
        assert!(accepts(Layout::FunctionBlock, &t, false, &format!("{fb}\n{fb}\n")));
        assert!(!accepts(Layout::FunctionBlock, &t, false, &format!("{fb}\nDone.")), "no text after");
        assert!(!accepts(Layout::FunctionBlock, &t, true, &format!("{fb}\n{fb}")), "one call only");
        assert!(!accepts(Layout::FunctionBlock, &t, false, &format!("Sure.\n{fb}")), "no text before");
        assert!(
            !accepts(Layout::FunctionBlock, &t, false, &fb.replace("<parameter=days>\n3", "<parameter=days>\nthree")),
            "typed"
        );
        assert!(!accepts(Layout::FunctionBlock, &t, false, &fb.replace("city", "town")), "undeclared and missing required");
        assert!(!accepts(Layout::FunctionBlock, &t[1..2], false, fb), "only the allowed function");
        let add = "<tool_call>\n<function=add>\n<parameter=a>\n2.5\n</parameter>\n<parameter=b>\n-3\n</parameter>\n</function>\n</tool_call>";
        assert!(accepts(Layout::FunctionBlock, &t, true, add));
        let codes = "<tool_call>\n<function=codes>\n<parameter=codes>\n[\"A1\", \"B2\"]\n</parameter>\n</function>\n</tool_call>";
        assert!(accepts(Layout::FunctionBlock, &t, true, codes));
        assert!(accepts(Layout::FunctionBlock, &t, true, "<tool_call>\n<function=now>\n</function>\n</tool_call>"));
        let paint = "<tool_call>\n<function=paint>\n<parameter=colour>\nred\n</parameter>\n<parameter=rgb>\n{\"v\": [1, 2, 3]}\n</parameter>\n</function>\n</tool_call>";
        assert!(accepts(Layout::FunctionBlock, &t, true, paint), "string enum and a $ref to the function's own $defs");
        assert!(!accepts(Layout::FunctionBlock, &t, true, &paint.replace("red", "blue")), "outside the enum");
        assert!(!accepts(Layout::FunctionBlock, &t, true, &paint.replace("[1, 2, 3]", "[1, 2]")), "the referenced schema holds");
        // the same syntax without line breaks, as MiMo's template writes it: the value ends at the first closing tag, where the parser ends it
        let compact = |s: &str| s.replace('\n', "");
        assert!(accepts(Layout::FunctionBlock, &t, false, &format!("{0}{0}", compact(fb))));
        assert!(accepts(Layout::FunctionBlock, &t, true, &compact(paint)));
        assert!(!accepts(Layout::FunctionBlock, &t, true, &compact(paint).replace("red", "blue")), "outside the enum");
        let twice = compact(fb).replace("FR\"", "FR\"</parameter>");
        assert!(!accepts(Layout::FunctionBlock, &t, false, &twice), "a closing tag inside a value");

        let glm = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>celsius</arg_key><arg_value>true</arg_value></tool_call>";
        assert!(accepts(Layout::Glm, &t, false, glm));
        assert!(accepts(Layout::Glm, &t, false, &format!("{glm}{glm}")));
        assert!(accepts(Layout::Glm, &t, true, "<tool_call>now</tool_call>"));
        assert!(!accepts(Layout::Glm, &t, true, &glm.replace("true", "yes")));

        let dsml = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"add\">\n<｜DSML｜ parameter name=\"a\" string=\"false\">1</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"b\" string=\"false\">2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        assert!(accepts(Layout::Dsml, &t, true, dsml));
        assert!(!accepts(Layout::Dsml, &t, true, &dsml.replace("string=\"false\">1", "string=\"true\">1")));

        let call = |name: &str, args: &str| format!("[TOOL_CALLS]{name}[ARGS]{args}");
        let weather = call("get_weather", "{\"city\": \"Paris, \\\"FR\\\"\", \"days\": 3}");
        assert!(accepts(MISTRAL, &t, false, &weather));
        assert!(
            accepts(MISTRAL, &t, false, &format!("{weather}{}", call("now", "{}"))),
            "a function without parameters takes {{}}"
        );
        assert!(!accepts(MISTRAL, &t, true, &format!("{weather}{weather}")), "one call only");
        assert!(!accepts(MISTRAL, &t, false, &format!("Sure.{weather}")), "no text before");
        assert!(!accepts(MISTRAL, &t, false, &format!("\n{weather}")), "nor a separator, which its template does not write");
        assert!(!accepts(MISTRAL, &t, false, &weather.replace("3}", "\"three\"}")), "typed");
        assert!(!accepts(MISTRAL, &t, false, &call("get_weather", "{\"days\": 3}")), "missing required");
        assert!(!accepts(MISTRAL, &t, false, &call("get_weather", "{\"city\": \"Paris\", \"town\": 1}")), "undeclared");
        assert!(!accepts(MISTRAL, &t[1..2], false, &weather), "only the allowed function");
        assert!(
            accepts(MISTRAL, &t, true, &call("paint", "{\"colour\": \"red\", \"rgb\": {\"v\": [1, 2, 3]}}")),
            "a $ref to its own $defs"
        );
        assert!(!accepts(MISTRAL, &t, true, &call("paint", "{\"colour\": \"red\", \"rgb\": {\"v\": [1, 2]}}")));
        let open = vec![Tool::new("any", json!({"type": "object", "additionalProperties": true}))];
        assert!(accepts(MISTRAL, &open, true, &call("any", "{\"k\": 1}")), "a schema that takes other parameters");

        let call = |name: &str, params: &[(&str, &str)]| {
            let params: String = params.iter().map(|(k, v)| format!("<param name=\"{k}\">{v}</param>")).collect();
            format!("<function name=\"{name}\">{params}</function>")
        };
        let weather = call("get_weather", &[("city", "Paris, \"FR\" & Lyon"), ("days", "3")]);
        assert!(accepts(MINICPM5, &t, false, &weather));
        assert!(
            accepts(MINICPM5, &t, false, &format!("\n\n{weather}\n{}", call("now", &[]))),
            "after a reasoning block, and two calls"
        );
        assert!(!accepts(MINICPM5, &t, true, &format!("{weather}\n{weather}")), "one call only");
        assert!(!accepts(MINICPM5, &t, false, &format!("Sure.{weather}")), "no text before");
        assert!(!accepts(MINICPM5, &t[1..2], false, &weather), "only the allowed function");
        for (params, ok, why) in [
            (vec![("city", "<![CDATA[a < b\n& </parameter>]]>")], true, "a section holds any text"),
            (vec![("city", "<![CDATA[a]]]]><![CDATA[>b]]>")], true, "sections one after another"),
            (vec![("city", "")], true, "an empty text"),
            (vec![("city", "a < b")], false, "outside a section `<` could open a tag"),
            (vec![("city", "<![CDATA[Paris")], false, "a section is closed before its value"),
            (vec![("city", "<![CDATA[Paris]]>, FR")], false, "nothing beside a section"),
            (vec![("city", "Paris"), ("days", "three")], false, "typed"),
            (vec![("days", "3")], false, "missing required"),
            (vec![("city", "Paris"), ("town", "x")], false, "undeclared"),
        ] {
            assert_eq!(accepts(MINICPM5, &t, false, &call("get_weather", &params)), ok, "{why}");
        }
        for codes in ["[\"A1\", \"B2\"]", "<![CDATA[[\"a & b\"]]]>"] {
            assert!(accepts(MINICPM5, &t, true, &call("codes", &[("codes", codes)])), "{codes}");
        }
        assert!(
            accepts(MINICPM5, &t, true, &call("paint", &[("colour", "red"), ("rgb", "{\"v\": [1, 2, 3]}")])),
            "a $ref to its own $defs"
        );
        assert!(
            !accepts(MINICPM5, &t, true, &call("paint", &[("colour", "blue"), ("rgb", "{\"v\": [1, 2, 3]}")])),
            "outside the enum"
        );
        let pick = vec![Tool::new("pick", json!({"properties": {"x": {"enum": ["R&D", "ops"]}}, "required": ["x"]}))];
        for (x, ok) in [("<![CDATA[R&D]]>", true), ("ops", true), ("R&D", false)] {
            assert_eq!(accepts(MINICPM5, &pick, true, &call("pick", &[("x", x)])), ok, "{x}: as the template writes it");
        }

        // the markers are the control tokens: their spelling as text opens nothing
        let e = env();
        let m = e.compile(TopLevelGrammar::from_lark(grammar(MISTRAL, &t, true)), "tool_choice").ok().unwrap();
        let mut r = crate::structured::GrammarRule::new(m, &e, false, None, vec![256], Default::default());
        assert_eq!((r.valid_prefix(&[b'[' as u32]), r.valid_prefix(&[257])), (0, 1));
        let m = e.compile(TopLevelGrammar::from_lark(grammar(MINICPM5, &t, true)), "tool_choice").ok().unwrap();
        let mut r = crate::structured::GrammarRule::new(m, &e, false, None, vec![256], Default::default());
        assert_eq!((r.valid_prefix(&[b'<' as u32]), r.valid_prefix(&[259])), (0, 1));
    }

    #[test]
    fn each_family_syntax_is_recognised_by_its_parser() {
        let glm =
            ToolSyntax { open: "<tool_call>", close: "</tool_call>", parse: crate::formats::glm::tools::parse_call, bare: None };
        let text = |_: &str| None;
        for (syntax, layout, marker) in [
            (crate::tools::FUNCTION_BLOCK_TOOL_SYNTAX, Layout::FunctionBlock, "<parameter="),
            (glm, Layout::Glm, "<arg_key>"),
            (crate::tools::DSML_TOOL_SYNTAX, Layout::Dsml, "｜DSML｜"),
        ] {
            assert_eq!(Layout::of(&syntax, &text), Some(layout));
            assert!(!layout.by_id());
            // a tokenizer that makes a marker a control token would never write it as text: such a model is refused by name instead
            assert_eq!(Layout::of(&syntax, &|m| (m == marker).then_some(7)), None, "{marker}");
        }
        // Mistral's markers are control tokens, and its grammar names them by id
        let ids = |m: &str| ["[TOOL_CALLS]", "[ARGS]"].iter().position(|t| *t == m).map(|i| 9 + i as u32);
        assert_eq!(Layout::of(&mistral::TOOL_SYNTAX, &ids), Some(Layout::Mistral { calls: 9, args: 10 }));
        assert!(Layout::Mistral { calls: 9, args: 10 }.by_id());
        assert_eq!(Layout::of(&mistral::TOOL_SYNTAX, &text), None);
        // so are MiniCPM5's; a tokenizer that has them as text only is refused by name
        let tags = |m: &str| CONTROL.iter().position(|t| *t == m).map(|i| 257 + i as u32);
        assert_eq!(Layout::of(&crate::tools::MINICPM5_TOOL_SYNTAX, &tags), Some(MINICPM5));
        assert!(!MINICPM5.by_id(), "its calls are read from the text");
        assert_eq!(Layout::of(&crate::tools::MINICPM5_TOOL_SYNTAX, &text), None);
        let other = ToolSyntax { open: "<|content_invoke_tool_json|>", ..mistral::TOOL_SYNTAX };
        assert_eq!(Layout::of(&other, &ids), None, "no grammar for this one");
    }

    #[test]
    fn tool_choice_forms_are_checked_by_name() {
        let tools = json!([{"type": "function", "function": {"name": "add"}}]);
        let p = |c: Value| ToolChoice::parse(&json!({"tools": tools, "tool_choice": c}));
        assert_eq!(p(json!("required")).unwrap(), ToolChoice::Required);
        assert_eq!(p(json!({"type": "function", "function": {"name": "add"}})).unwrap(), ToolChoice::Named("add".into()));
        assert_eq!(p(Value::Null).unwrap(), ToolChoice::Auto);
        for (c, want) in [
            (json!("any"), "\"any\" is not supported"),
            (json!({"type": "function", "function": {"name": "sub"}}), "not in tools"),
            (json!({"type": "custom", "function": {"name": "add"}}), "type \"function\""),
            (json!({"type": "function", "function": {"name": "add", "strict": true}}), "function.strict"),
            (json!(3), "string or an object"),
        ] {
            let e = p(c.clone()).unwrap_err();
            assert_eq!(e.param.as_deref(), Some("tool_choice"));
            assert!(e.message.contains(want), "{c}: {}", e.message);
        }
        let e = ToolChoice::parse(&json!({"tool_choice": "required"})).unwrap_err();
        assert!(e.message.contains("non-empty tools"), "{}", e.message);
    }
}
