//! Tools marked `"strict": true` on chat completions: the `arguments` of every call to one validate against its `parameters`.
//!
//! **What is held.** The model decides whether to call, and its text and its reasoning are free. Once it opens a call by naming a function the
//! request offers ([`heads`]), the call is held token by token to the family's own call syntax ([`grammar`], [`CallRule`]): a function the request offers, and for a strict one every `required`
//! parameter, no undeclared one, none twice, in any order, each value one its schema takes. After the call the text is free again. Under a
//! forced `tool_choice` the same calls are the whole reply (`tool_choice::grammar`). Of an unmarked function in the same request only the
//! name is held. The mark itself never reaches the prompt.
//!
//! **Values.** Most syntaxes write a string bare, and `5`, `null` and `[1]` are also how other values look. The schema decides, in the grammar
//! and in the reader alike (`value::Held`): JSON where no string is possible; the listed texts of an `enum`; else any text, which is another
//! value when it reads as one the schema takes. DeepSeek's syntax marks each value as a string or as JSON, and Mistral's arguments are JSON
//! altogether, so nothing is ambiguous there.
//!
//! **The reader is the grammar's inverse** ([`Reader`]). It ends each value where the grammar does: a closing tag inside a JSON string is part
//! of the string, and a call that `max_tokens` cuts is no call. JSON is returned as the model wrote it, so no number is rounded.
//!
//! **Refused by name (400, `tools`).** What the promise cannot be kept for: `parameters` that are more than an object of declared
//! properties; a limit on a bare string (`pattern`, `minLength`, `maxLength`); a choice between any text and a value that is written
//! the same way but limited, such as a number with a `minimum`; a keyword llguidance does not know; a model whose call syntax has no grammar
//! here.
use crate::api::ApiError;
use crate::field_policy::bad;
use crate::tool_choice::{lit, Layout, Tool, BREAK};
use serde_json::{Map, Value};
use std::sync::Arc;
use value::Held;

mod heads;
mod reader;
mod value;
mod watch;

pub use reader::Reader;
pub use watch::{CallRule, Start};

/// The most parameters a strict function may declare: the grammar keeps one bit for each.
const MAX_PARAMS: usize = 64;

/// One parameter of a strict function.
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    key: String,
    required: bool,
    value: Held,
}

/// The calls a reply may make: what its grammar writes and its [`Reader`] reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Calls {
    pub layout: Layout,
    pub tools: Vec<Tool>,
}

impl Calls {
    /// These calls when the reply is read by them ([`Reader`]): its text holds the calls, and one of the functions is strict.
    pub fn read_by(&self) -> Option<Arc<Self>> {
        (!self.layout.by_id() && self.tools.iter().any(|t| t.strict.is_some())).then(|| Arc::new(self.clone()))
    }
}

/// Whether `function` of a request's `tools` is marked.
pub fn marked(function: &Value) -> bool {
    function.get("strict") == Some(&Value::Bool(true))
}

/// Whether a request offers a marked function.
pub fn asked(body: &Value) -> bool {
    let tools = body.get("tools").and_then(Value::as_array);
    tools.into_iter().flatten().filter_map(|t| t.get("function")).any(marked)
}

/// What the calls of the marked function `name` with these `parameters` are held to.
pub fn plan(name: &str, parameters: &Value, layout: Layout) -> Result<Vec<Param>, ApiError> {
    let refused = |why| bad("tools", format!("function {name:?} cannot be strict: {why}; leave out strict or send false"));
    parameters_of(name, parameters, layout).map_err(refused)
}

fn parameters_of(name: &str, parameters: &Value, layout: Layout) -> Result<Vec<Param>, String> {
    if !writable(name) || name.contains(char::is_whitespace) {
        return Err("its name has a character a call cannot carry".into());
    }
    let none = Map::new();
    let root = parameters.as_object().unwrap_or(&none);
    for (k, v) in root {
        match k.as_str() {
            "properties" | "required" => {}
            "type" if v == "object" => {}
            "additionalProperties" if v == &Value::Bool(false) => {}
            "additionalProperties" => return Err("`additionalProperties` must be false or left out".into()),
            k if value::about(k).is_some() => {
                return Err(format!("`{k}` is not supported beside its `properties`: `parameters` must be a plain object"))
            }
            _ => {}
        }
    }
    let props = match root.get("properties") {
        None => &none,
        Some(Value::Object(p)) => p,
        Some(_) => return Err("`properties` must be an object".into()),
    };
    let required: Vec<&str> = match root.get("required") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => v
            .as_array()
            .and_then(|a| a.iter().map(Value::as_str).collect())
            .ok_or("`required` must be a list of parameter names")?,
    };
    if let Some(k) = required.iter().find(|k| !props.contains_key(**k)) {
        return Err(format!("`required` names {k:?}, which `properties` does not declare"));
    }
    if props.len() > MAX_PARAMS {
        return Err(format!("it has more than {MAX_PARAMS} parameters"));
    }
    let param = |(key, schema): (&String, &Value)| {
        if !writable(key) {
            return Err(format!("the name of parameter {key:?} has a character a call cannot carry"));
        }
        let value = Held::of(schema, parameters, layout).map_err(|e| format!("parameter {key:?}: {e}"))?;
        Ok(Param { key: key.clone(), required: required.contains(&key.as_str()), value })
    };
    props.iter().map(param).collect()
}

/// A name that every syntax can write and read back.
fn writable(name: &str) -> bool {
    !name.is_empty() && name.trim() == name && !name.contains(['<', '>', '"', '｜']) && !name.contains(char::is_control)
}

/// The rule of the blanks a call may hold outside its values.
pub fn blanks() -> String {
    format!("BLANKS: /{}/", value::BLANKS)
}

/// The grammar of a call's beginning, up to its function's name; the marker around it in some syntaxes is the caller's.
fn head(layout: Layout, name: &str) -> String {
    match layout {
        Layout::FunctionBlock => lit(&format!("<function={name}>")),
        Layout::Glm => lit(name),
        Layout::Dsml => lit(&format!("<｜DSML｜ invoke name=\"{name}\">")),
        Layout::Mistral { calls, args } => format!("<[{calls}]> {} <[{args}]>", lit(name)),
        Layout::MiniCpm5 { function, .. } => format!("<[{function}]> {}", lit(&format!(" name=\"{name}\">"))),
    }
}

/// The grammar of one call to a strict function, without the marker around it. Its rules go to `rules`; `i` keeps their names apart from the
/// other functions'.
pub fn call(layout: Layout, i: usize, name: &str, params: &[Param], rules: &mut Vec<String>) -> String {
    // the required ones first: whether all of them are there is then a look at the lowest bits
    let (need, may): (Vec<_>, Vec<_>) = params.iter().partition(|p| p.required);
    for (j, p) in need.iter().chain(&may).enumerate() {
        let item = p.value.parameter(layout, &p.key, &format!("s{i}_{j}"), rules);
        rules.push(format!("i{i}_{j}: {item}"));
    }
    let complete = if need.is_empty() { String::new() } else { format!(" %if is_ones([0:{}])", need.len()) };
    // each parameter at most once, in any order: one bit says that it has been written
    let mut any_order = |rule: &str, next: &str, before: &str| {
        let more = |j| format!(" | {before}i{i}_{j} {next}::set_bit({j}) %if bit_clear({j})");
        rules.push(format!("{rule}::_: \"\"{complete}{}", (0..params.len()).map(more).collect::<String>()));
    };
    let (first, more) = (format!("p{i}"), format!("q{i}"));
    let list = match layout {
        _ if params.is_empty() => String::new(),
        Layout::Mistral { .. } => {
            any_order(&first, &more, "");
            any_order(&more, &more, "\",\" BLANKS? ");
            format!("{first}::0x0")
        }
        _ => {
            any_order(&first, &first, "");
            format!("{first}::0x0")
        }
    };
    let head = head(layout, name);
    match layout {
        Layout::FunctionBlock => format!("{head} {BREAK} {list} \"</function>\""),
        Layout::Glm => format!("{head} {list}"),
        Layout::Dsml => format!("{head} \"\\n\" {list} \"</｜DSML｜ invoke>\\n\""),
        Layout::Mistral { .. } => format!("{head} \"{{\" BLANKS? {list} \"}}\""),
        Layout::MiniCpm5 { end_function, .. } => format!("{head} {list} <[{end_function}]>"),
    }
}

/// The Lark grammar of a reply from the opening of a call to its end, where the reply is free text again. In Mistral's syntax the arguments run
/// to the end of the reply, so there it is one or more calls (`one`: exactly one) and nothing after them.
pub fn grammar(layout: Layout, tools: &[Tool], one: bool) -> String {
    let mut rules: Vec<String> = Vec::new();
    let (mut held, mut free) = (Vec::new(), Vec::new());
    for (i, t) in tools.iter().enumerate() {
        match &t.strict {
            Some(params) => {
                let call = call(layout, i, &t.name, params, &mut rules);
                rules.push(format!("call{i}: {call}"));
                held.push(format!("call{i}"));
            }
            None => free.push(head(layout, &t.name)),
        }
    }
    // the rest of a call to a function that is not marked: any text up to what the family's parser ends it at
    let rest = |marker: &str| format!("[suffix={}]: /(?s:.*)/", lit(marker));
    if !free.is_empty() {
        rules.extend(match layout {
            Layout::FunctionBlock => vec![format!("free{}", rest("</tool_call>")), format!("bare{}", rest("</function>"))],
            // a name may be the beginning of another one: it ends at a tag or a blank
            Layout::Glm => vec!["free[suffix=\"</tool_call>\"]: /(?s:([<\\s].*)?)/".to_string()],
            Layout::Dsml => vec![format!("free{}", rest("</｜DSML｜ invoke>"))],
            Layout::Mistral { .. } => vec!["free: TEXT?".into(), "TEXT: /(?s:.+)/".into()],
            Layout::MiniCpm5 { end_function, param, end_param, .. } => {
                vec![format!("free: (TEXT | <[{param}]> | <[{end_param}]>)* <[{end_function}]>"), "TEXT: /(?s:.+)/".into()]
            }
        });
    }
    let one_of = |calls: &[String]| format!("({})", calls.join(" | "));
    let mut forms = Vec::new();
    if !held.is_empty() {
        let call = one_of(&held);
        match layout {
            Layout::FunctionBlock => {
                forms.push(format!("\"<tool_call>\" {BREAK} {call} {BREAK} \"</tool_call>\""));
                forms.push(call);
            }
            Layout::Glm => forms.push(format!("\"<tool_call>\" {call} {BREAK} \"</tool_call>\"")),
            _ => forms.push(call),
        }
    }
    if !free.is_empty() {
        let name = one_of(&free);
        match layout {
            Layout::FunctionBlock => {
                forms.push(format!("\"<tool_call>\" {BREAK} {name} free"));
                forms.push(format!("{name} bare"));
            }
            Layout::Glm => forms.push(format!("\"<tool_call>\" {name} free")),
            Layout::Dsml => forms.push(format!("{name} free \"\\n\"")),
            _ => forms.push(format!("{name} free")),
        }
    }
    let start = match layout {
        // a token may hold the end of a call and the blanks after it
        Layout::FunctionBlock | Layout::Glm => "start: call BLANKS?",
        Layout::Dsml => "start: \"<｜DSML｜ calls>\\n\" call+ \"</｜DSML｜ calls>\" BLANKS?",
        Layout::Mistral { .. } if !one => "start: call+",
        Layout::Mistral { .. } | Layout::MiniCpm5 { .. } => "start: call",
    };
    let mut lark = vec![start.to_string(), format!("call: {}", forms.join(" | ")), blanks()];
    lark.extend(rules);
    lark.join("\n")
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod pack_tests;

#[cfg(test)]
mod client_tests;
