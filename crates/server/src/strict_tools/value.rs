//! One value of a strict call: how its parameter's schema is written in a model's call syntax ([`Held::parameter`]) and read back
//! ([`Held::read`]). The two are each other's inverse.
use super::Param;
use crate::formats::glm::tools::{kinds, Kinds};
use crate::tool_choice::{lit, Layout, BREAK, CDATA, CDATA_END};
use crate::tools::{minicpm5_param_text, unwrap_pure_cdata};
use serde::de::IgnoredAny;
use serde_json::{json, Value};

/// What a parameter's value may be, and how it is told from its text.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Held {
    /// JSON of this schema.
    Json { schema: Value, words: Words },
    /// One of these strings, or JSON of the schema.
    OneOf { strings: Vec<String>, json: Option<Value>, words: Words },
    /// Any string. Where strings are not marked as such, a text that reads as a value of `kinds` is that value, and one that begins like the
    /// arrays or objects of `json` is held to it.
    Text { kinds: u8, json: Option<Value>, words: Words },
}

/// The values here that some templates write in Python's words: `True`, `False` and `None`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Words {
    yes: bool,
    no: bool,
    none: bool,
}

/// `format` is not one of them: JSON Schema makes it a note unless a validator is told to check it. Inside JSON llguidance holds a value to the
/// formats it knows.
const OF_STRINGS: [&str; 3] = ["pattern", "minLength", "maxLength"];
const OF_NUMBERS: [&str; 5] = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"];
const OF_ARRAYS: [&str; 10] = [
    "items",
    "prefixItems",
    "additionalItems",
    "unevaluatedItems",
    "minItems",
    "maxItems",
    "uniqueItems",
    "contains",
    "minContains",
    "maxContains",
];
const OF_OBJECTS: [&str; 11] = [
    "properties",
    "patternProperties",
    "additionalProperties",
    "unevaluatedProperties",
    "propertyNames",
    "required",
    "minProperties",
    "maxProperties",
    "dependentRequired",
    "dependentSchemas",
    "dependencies",
];
const OF_ANY: [&str; 13] =
    ["type", "enum", "const", "$ref", "$dynamicRef", "$recursiveRef", "anyOf", "oneOf", "allOf", "not", "if", "then", "else"];

/// The type a keyword of JSON Schema is about, `any` for one that is about them all. `None`: the keyword is a note, which limits nothing.
pub(super) fn about(keyword: &str) -> Option<&'static str> {
    let sets: [(&[&str], _); 5] =
        [(&OF_ANY, "any"), (&OF_STRINGS, "string"), (&OF_NUMBERS, "number"), (&OF_ARRAYS, "array"), (&OF_OBJECTS, "object")];
    sets.iter().find(|(set, _)| set.contains(&keyword)).map(|&(_, of)| of)
}

/// The keywords of `schema` that say which values it takes.
fn says(schema: &Value) -> Vec<&str> {
    schema.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).filter(|k| about(k).is_some()).collect()
}

/// Whether the syntax itself tells a string from any other value.
fn marks_strings(layout: Layout) -> bool {
    matches!(layout, Layout::Dsml | Layout::Mistral { .. })
}

/// What may stand between the parts of a JSON value: any layout of it, with an end.
pub(super) const BLANKS: &str = "[ \\t\\r\\n]{1,64}";

/// The rule of a JSON value of `schema`, as `tool_choice::json_rule` but in any spelling: the model opened this call by itself, and is held to
/// the schema only.
fn json_rule(rule: &str, mut schema: Value) -> String {
    drop_idle_property_names(&mut schema);
    if let Some(o) = schema.as_object_mut() {
        let spelling = json!({"whitespace_pattern": BLANKS, "json_allow_general_unicode_escapes": true});
        o.insert("x-guidance".into(), spelling);
    }
    format!("{rule}: %json {schema}")
}

/// Take out each `propertyNames` that every name fits, which zod 4 writes for a record: llguidance refuses the keyword whatever it says.
fn drop_idle_property_names(schema: &mut Value) {
    match schema {
        Value::Object(o) => {
            let idle = |names: &Value| names == &json!({"type": "string"}) || names == &json!({}) || names == &Value::Bool(true);
            if o.get("propertyNames").is_some_and(idle) {
                o.remove("propertyNames");
            }
            for (k, v) in o {
                match (k.as_str(), v) {
                    // names to schemas: a name is no keyword
                    ("properties" | "patternProperties" | "dependentSchemas" | "$defs" | "definitions", Value::Object(named)) => {
                        named.values_mut().for_each(drop_idle_property_names)
                    }
                    // values, not schemas
                    ("enum" | "const" | "default" | "examples", _) => {}
                    (_, v) => drop_idle_property_names(v),
                }
            }
        }
        Value::Array(a) => a.iter_mut().for_each(drop_idle_property_names),
        _ => {}
    }
}

/// The text that ends a value, as the reader finds it.
fn end(layout: Layout) -> &'static str {
    match layout {
        Layout::FunctionBlock => "</parameter>",
        Layout::Glm => "</arg_value>",
        Layout::Dsml => "</｜DSML｜ parameter>",
        Layout::MiniCpm5 { .. } => "</param>",
        Layout::Mistral { .. } => "",
    }
}

/// The JSON text of a string.
fn quoted(s: &str) -> String {
    Value::from(s).to_string()
}

/// Whether `text` is one whole JSON value, a number of any size included.
fn is_json(text: &str) -> bool {
    serde_json::from_str::<IgnoredAny>(text).is_ok()
}

/// The kind of the values a schema of one `type` takes.
fn kind_of(schema: &Value) -> Option<u8> {
    Some(match schema.get("type")?.as_str()? {
        "null" => Kinds::NULL,
        "boolean" => Kinds::BOOL,
        "integer" => Kinds::INTEGER,
        "number" => Kinds::NUMBER,
        "array" => Kinds::ARRAY,
        "object" => Kinds::OBJECT,
        _ => return None,
    })
}

/// Whether `schema`, or one of its alternatives, takes values of `kind`.
fn takes(schema: &Option<Value>, kind: u8) -> bool {
    let of = |s: &Value| kind_of(s) == Some(kind);
    schema.as_ref().is_some_and(|s| of(s) || s.get("anyOf").and_then(Value::as_array).is_some_and(|a| a.iter().any(of)))
}

/// `schema` with the definitions of the function's `parameters` at its root, where every `$ref` points.
fn with_defs(mut schema: Value, parameters: &Value) -> Value {
    if let Some(o) = schema.as_object_mut() {
        o.remove("description");
        for defs in ["$defs", "definitions"] {
            match parameters.get(defs) {
                Some(d) => drop(o.insert(defs.into(), d.clone())),
                None => drop(o.remove(defs)),
            }
        }
    }
    schema
}

/// Every `$ref` of a value's schema must lead to the function's definitions: that is all of its `parameters` a value's grammar has.
fn refs_reach(schema: &Value) -> Result<(), String> {
    match schema {
        Value::Object(o) => o.iter().try_for_each(|(k, v)| match (k.as_str(), v) {
            ("$ref", Value::String(r)) if !["#/$defs/", "#/definitions/"].iter().any(|d| r.starts_with(d)) => {
                Err(format!("`$ref` {r:?} does not lead to the `$defs` of its `parameters`"))
            }
            // values, not schemas
            ("enum" | "const" | "default" | "examples", _) => Ok(()),
            (_, v) => refs_reach(v),
        }),
        Value::Array(a) => a.iter().try_for_each(refs_reach),
        _ => Ok(()),
    }
}

impl Held {
    /// What a parameter of this schema is held to. `Err` says what of it cannot be held.
    pub(super) fn of(schema: &Value, parameters: &Value, layout: Layout) -> Result<Self, String> {
        refs_reach(schema)?;
        let whole = |words| Self::Json { schema: with_defs(schema.clone(), parameters), words };
        if let Layout::Mistral { .. } = layout {
            return Ok(whole(Words::default()));
        }
        let mut parts = Parts::default();
        if let Err(e) = parts.add(schema, parameters, 0) {
            // where no string is possible the schema is one of JSON, whatever its form
            let any = kinds(schema, parameters, 0).has(Kinds::STRING | Kinds::UNKNOWN);
            return if any { Err(e) } else { Ok(whole(Words::default())) };
        }
        let words = match layout {
            Layout::Dsml | Layout::Glm => Words::default(),
            _ => Words { yes: parts.takes(&json!(true)), no: parts.takes(&json!(false)), none: parts.takes(&Value::Null) },
        };
        let Parts { strings, others } = parts;
        let join = |mut others: Vec<Value>| match others.len() {
            0 => None,
            1 => others.pop().map(|o| with_defs(o, parameters)),
            _ => Some(with_defs(json!({"anyOf": others}), parameters)),
        };
        match strings {
            Strings::None => Ok(whole(words)),
            Strings::OneOf(strings) => {
                let trimmed = |s: &str| layout == Layout::FunctionBlock && (s.starts_with('\n') || s.ends_with('\n'));
                let cut = |s: &str| s.contains(end(layout)) || (is_xml(layout) && s.contains(CDATA_END));
                match strings.iter().find(|s| trimmed(s) || cut(s)) {
                    Some(s) => Err(format!("this model's calls cannot carry the value {s:?}")),
                    None => Ok(Self::OneOf { strings, json: join(others), words }),
                }
            }
            Strings::Any if marks_strings(layout) => Ok(Self::Text { kinds: 0, json: join(others), words }),
            Strings::Any => {
                let (mut kinds, mut limited) = (0, Vec::new());
                for o in others {
                    let kind = kind_of(&o).unwrap_or(0);
                    kinds |= kind;
                    if says(&o) == ["type"] {
                        continue; // every value of its kind
                    }
                    if kind & (Kinds::ARRAY | Kinds::OBJECT) == 0 {
                        return Err(
                            "it takes any text or a limited other value, which this model's calls write the same way".into()
                        );
                    }
                    limited.push(o);
                }
                Ok(Self::Text { kinds, json: join(limited), words })
            }
        }
    }

    /// The grammar of the parameter `key` with this value: its tags, the value and the blanks its reader takes. `id` names its rules.
    pub(super) fn parameter(&self, layout: Layout, key: &str, id: &str, rules: &mut Vec<String>) -> String {
        match layout {
            Layout::FunctionBlock => {
                format!("{} {} {BREAK}", lit(&format!("<parameter={key}>")), self.value(layout, id, rules))
            }
            Layout::Glm => {
                let key = lit(&format!("<arg_key>{key}</arg_key>"));
                format!("{BREAK} {key} {BREAK} \"<arg_value>\" {}", self.value(layout, id, rules))
            }
            Layout::MiniCpm5 { param, .. } => {
                format!("<[{param}]> {} {}", lit(&format!(" name=\"{key}\">")), self.value(layout, id, rules))
            }
            Layout::Mistral { .. } => {
                format!("{} BLANKS? \":\" BLANKS? {} BLANKS?", lit(&quoted(key)), self.value(layout, id, rules))
            }
            Layout::Dsml => self.marked(key, id, rules),
        }
    }

    /// The grammar of the value and what ends it, in a syntax that writes a string like any other value.
    fn value(&self, layout: Layout, id: &str, rules: &mut Vec<String>) -> String {
        let (upper, xml) = (id.to_uppercase(), is_xml(layout));
        let tail = match layout {
            Layout::MiniCpm5 { end_param, .. } => format!("<[{end_param}]>"),
            Layout::Mistral { .. } => String::new(),
            _ => lit(end(layout)),
        };
        let mut any: Vec<String> = Vec::new();
        let (json, words) = match self {
            Self::Json { schema, words } => (Some(schema), *words),
            Self::OneOf { json, words, .. } | Self::Text { json, words, .. } => (json.as_ref(), *words),
        };
        if let Some(schema) = json {
            rules.push(json_rule(id, schema.clone()));
            any.push(id.to_string());
            if xml {
                any.push(format!("{} {id} {}", lit(CDATA), lit(CDATA_END)));
            }
        }
        match self {
            Self::Text { json, .. } if xml => {
                rules.push(format!("{upper}_T: {}", bare(json, "[^<]", false)));
                any.push(format!("{upper}_T?"));
                // a section holds any text, in which the model writes a tag of the call syntax by its token (not so inside JSON, where it
                // has to spell it); one section after another is how XML writes a text that holds the end of a section
                let within = |id: &str, first: String, more: String, rules: &mut Vec<String>| {
                    rules.push(format!("{id}[suffix={}]: {first}", lit(CDATA_END)));
                    rules.push(format!("{}_P: {more} & ~/(?s:.*\\]\\]>.*)/", id.to_uppercase()));
                };
                within(&format!("{id}_a"), bare(json, ".", true), bare(json, ".", false), rules);
                within(&format!("{id}_b"), "/(?s:.*)/".into(), "/(?s:.+)/".into(), rules);
                let tags = tags(layout);
                rules.push(format!("{id}_more: ({upper}_B_P | {tags})* {id}_b"));
                any.push(format!("{0} ({id}_a | {upper}_A_P? {tags} {id}_more) ({0} {id}_more)*", lit(CDATA)));
            }
            Self::Text { json, .. } => rules.push(format!("{id}_t[suffix={tail}]: {}", bare(json, ".", true))),
            Self::OneOf { strings, .. } => any.push(listed(strings, &upper, xml, rules)),
            Self::Json { .. } => {}
        }
        // a text takes every word: only the reader tells them apart
        if !matches!(self, Self::Text { .. }) {
            any.extend(words.rule(&upper, rules));
        }
        let around = match (layout, any.is_empty()) {
            (_, true) => None,
            (Layout::FunctionBlock, _) => Some(format!("{BREAK} ({}) {BREAK} {tail}", any.join(" | "))),
            _ => Some(format!("({}) {tail}", any.join(" | "))),
        };
        // a bare text ends at its closing tag, wherever that comes first
        let text = matches!(self, Self::Text { .. } if !xml).then(|| format!("{id}_t"));
        format!("({})", text.into_iter().chain(around).collect::<Vec<_>>().join(" | "))
    }

    /// The grammar of the whole parameter in DeepSeek's syntax, whose opening tag says whether the value is a string or JSON.
    fn marked(&self, key: &str, id: &str, rules: &mut Vec<String>) -> String {
        let head = |string: bool| lit(&format!("<｜DSML｜ parameter name=\"{key}\" string=\"{string}\">"));
        let tail = lit(end(Layout::Dsml));
        let mut any: Vec<String> = Vec::new();
        let json = match self {
            Self::Json { schema, .. } => Some(schema),
            Self::OneOf { strings, json, .. } => {
                any.push(format!("{} {} {tail}", head(true), listed(strings, &id.to_uppercase(), false, rules)));
                json.as_ref()
            }
            Self::Text { json, .. } => {
                rules.push(format!("{id}_t[suffix={tail}]: /(?s:.*)/"));
                any.push(format!("{} {id}_t", head(true)));
                json.as_ref()
            }
        };
        if let Some(schema) = json {
            rules.push(json_rule(id, schema.clone()));
            any.push(format!("{} {id} {tail}", head(false)));
        }
        format!("({}) \"\\n\"", any.join(" | "))
    }

    /// The JSON of the value that `raw`, the text up to one of its closing tags, is. `string`: what DeepSeek's opening tag says it is. `None`:
    /// the value goes on after that tag.
    fn read(&self, layout: Layout, string: Option<bool>, raw: &str) -> Option<String> {
        let xml = is_xml(layout);
        let json = |words: Words| {
            let whole = |t: &str| words.read(t).or_else(|| is_json(t).then_some(t)).map(String::from);
            let text = raw.trim();
            // sections one after another are one text; a model may also leave the end of a section in a string as it is
            let sections = xml.then(|| unwrap_pure_cdata(text)).flatten();
            let section = text.strip_prefix(CDATA).and_then(|t| t.strip_suffix(CDATA_END)).filter(|_| xml);
            sections.and_then(|t| whole(&t)).or_else(|| whole(section.unwrap_or(text)))
        };
        // the string `raw` spells
        let text = || match layout {
            Layout::FunctionBlock => {
                let raw = raw.strip_prefix('\n').unwrap_or(raw);
                Some(raw.strip_suffix('\n').unwrap_or(raw).to_string())
            }
            Layout::MiniCpm5 { .. } => (!raw.starts_with(CDATA) || raw.ends_with(CDATA_END)).then(|| minicpm5_param_text(raw)),
            _ => Some(raw.to_string()),
        };
        match (self, string) {
            (_, Some(true)) => Some(quoted(raw)),
            (_, Some(false)) => json(Words::default()),
            (Self::Json { words, .. }, _) => json(*words),
            (Self::OneOf { strings, words, .. }, _) => {
                text().filter(|t| strings.contains(t)).map(|t| quoted(&t)).or_else(|| json(*words))
            }
            (Self::Text { kinds, json: limited, words }, _) => {
                if let Some(value) = json(*words).filter(|v| kinds & kind_of_text(v) != 0) {
                    return Some(value);
                }
                let body = raw.strip_prefix(CDATA).filter(|_| xml).unwrap_or(raw).trim_start();
                let whole = |bracket, kind| !(body.starts_with(bracket) && takes(limited, kind));
                text().filter(|_| whole('[', Kinds::ARRAY) && whole('{', Kinds::OBJECT)).map(|t| quoted(&t))
            }
        }
    }
}

/// Whether values stand between XML tags that are control tokens, where a text may need a section of its own.
fn is_xml(layout: Layout) -> bool {
    matches!(layout, Layout::MiniCpm5 { .. })
}

/// The control tokens of a call syntax, any of them.
fn tags(layout: Layout) -> String {
    match layout {
        Layout::MiniCpm5 { function, end_function, param, end_param } => {
            format!("(<[{function}]> | <[{end_function}]> | <[{param}]> | <[{end_param}]>)")
        }
        _ => String::new(),
    }
}

/// The kinds a JSON text is of. A quoted string is none: strings are written bare, so its quotes are part of the text.
fn kind_of_text(json: &str) -> u8 {
    match json.as_bytes().first() {
        Some(b'n') => Kinds::NULL,
        Some(b't' | b'f') => Kinds::BOOL,
        Some(b'[') => Kinds::ARRAY,
        Some(b'{') => Kinds::OBJECT,
        None | Some(b'"') => 0,
        Some(_) if json.contains(['.', 'e', 'E']) => Kinds::NUMBER,
        Some(_) => Kinds::NUMBER | Kinds::INTEGER,
    }
}

/// The regex of a text of characters `any` whose first one after the blanks opens no array or object of `json`.
fn bare(json: &Option<Value>, any: &str, may_be_empty: bool) -> String {
    let brackets: String =
        [("\\[", Kinds::ARRAY), ("\\{", Kinds::OBJECT)].into_iter().filter(|&(_, k)| takes(json, k)).map(|(b, _)| b).collect();
    let but = any.trim_matches(['[', ']', '^', '.']); // what `any` leaves out
    match (brackets.is_empty(), may_be_empty) {
        (true, true) => format!("/(?s:{any}*)/"),
        (true, false) => format!("/(?s:{any}+)/"),
        (false, true) => format!("/(?s:\\s*([^\\s{but}{brackets}]{any}*)?)/"),
        (false, false) => format!("/(?s:\\s+|\\s*[^\\s{but}{brackets}]{any}*)/"),
    }
}

/// The grammar of a list of strings, as the model's template writes them.
fn listed(strings: &[String], id: &str, xml: bool, rules: &mut Vec<String>) -> String {
    let section = |s: &str| xml && s.contains(['<', '&', '\n']);
    let spelled = |s: &String| if section(s) { lit(&format!("{CDATA}{s}{CDATA_END}")) } else { lit(s) };
    let texts: Vec<String> = strings.iter().filter(|s| !s.is_empty()).map(spelled).collect();
    // an empty text is no token
    let empty = texts.len() < strings.len();
    if texts.is_empty() {
        return "\"\"".into();
    }
    rules.push(format!("{id}_L: {}", texts.join(" | ")));
    format!("{id}_L{}", if empty { "?" } else { "" })
}

impl Words {
    /// Each word and the JSON of its value.
    fn all(self) -> impl Iterator<Item = (&'static str, &'static str)> {
        let words = [(self.yes, "True", "true"), (self.no, "False", "false"), (self.none, "None", "null")];
        words.into_iter().filter(|w| w.0).map(|(_, word, json)| (word, json))
    }

    /// The rule of these words, by its name.
    fn rule(self, id: &str, rules: &mut Vec<String>) -> Option<String> {
        let words: Vec<String> = self.all().map(|(word, _)| lit(word)).collect();
        if words.is_empty() {
            return None;
        }
        rules.push(format!("{id}_W: {}", words.join(" | ")));
        Some(format!("{id}_W"))
    }

    /// The JSON of the word `text`.
    fn read(self, text: &str) -> Option<&'static str> {
        self.all().find(|(word, _)| *word == text).map(|(_, json)| json)
    }
}

/// A schema taken apart into the strings it takes and its other values.
#[derive(Default)]
struct Parts {
    strings: Strings,
    /// Schemas of one `type` each, or of one value (`const`).
    others: Vec<Value>,
}

#[derive(Default)]
enum Strings {
    #[default]
    None,
    OneOf(Vec<String>),
    Any,
}

impl Parts {
    /// Whether `v`, a boolean or null, is one of its values.
    fn takes(&self, v: &Value) -> bool {
        let of_type = |o: &Value| says(o) == ["type"] && o["type"].as_str().is_some_and(|t| is_of(t, v));
        self.others.iter().any(|o| o.get("const") == Some(v) || of_type(o))
    }

    fn string(&mut self, s: &str) {
        match &mut self.strings {
            Strings::None => self.strings = Strings::OneOf(vec![s.to_string()]),
            Strings::OneOf(list) if !list.iter().any(|l| l == s) => list.push(s.to_string()),
            _ => {}
        }
    }

    fn join(&mut self, own: Parts) {
        match own.strings {
            Strings::None => {}
            Strings::Any => self.strings = Strings::Any,
            Strings::OneOf(list) => list.iter().for_each(|s| self.string(s)),
        }
        self.others.extend(own.others);
    }

    /// Whether some value is one of both.
    fn overlaps(&self, own: &Parts) -> bool {
        let strings = match (&self.strings, &own.strings) {
            (Strings::None, _) | (_, Strings::None) => false,
            (Strings::OneOf(a), Strings::OneOf(b)) => a.iter().any(|s| b.contains(s)),
            _ => true,
        };
        // an integer is a number
        let kind = |o: &Value| kind_of(o).map(|k| if k == Kinds::INTEGER { Kinds::NUMBER } else { k });
        let meet = |a: &Value, b: &Value| kind(a).zip(kind(b)).is_none_or(|(a, b)| a == b);
        strings || self.others.iter().any(|a| own.others.iter().any(|b| meet(a, b)))
    }

    fn add(&mut self, schema: &Value, root: &Value, depth: usize) -> Result<(), String> {
        if depth > 16 {
            return Err("its schema refers to itself".into());
        }
        let any = json!({});
        let schema = if schema == &Value::Bool(true) { &any } else { schema };
        let o = schema.as_object().ok_or("its schema takes no value")?;
        let says = says(schema);
        let alone = |k: &str| match says.iter().find(|s| **s != k) {
            None => Ok(()),
            Some(s) => Err(format!("`{s}` beside `{k}` is not supported for a value that may be a string")),
        };
        if let Some(r) = o.get("$ref") {
            alone("$ref")?;
            let target = r.as_str().and_then(|r| root.pointer(r.strip_prefix('#')?));
            return self.add(target.ok_or_else(|| format!("`$ref` {r} leads nowhere"))?, root, depth + 1);
        }
        for k in ["anyOf", "oneOf", "allOf"] {
            let Some(list) = o.get(k) else { continue };
            alone(k)?;
            let list = list.as_array().filter(|l| !l.is_empty()).ok_or_else(|| format!("`{k}` must be a list of schemas"))?;
            if k == "allOf" && list.len() > 1 {
                return Err("`allOf` of several schemas is not supported for a value that may be a string".into());
            }
            for part in list {
                let mut own = Parts::default();
                own.add(part, root, depth + 1)?;
                if k == "oneOf" && self.overlaps(&own) {
                    return Err("two schemas of its `oneOf` may take the same value".into());
                }
                self.join(own);
            }
            return Ok(());
        }
        let types: Option<Vec<&str>> = match o.get("type") {
            None => None,
            Some(Value::String(t)) => Some(vec![t]),
            Some(t) => Some(
                t.as_array()
                    .and_then(|ts| ts.iter().map(Value::as_str).collect())
                    .ok_or("`type` must be a name or a list of names")?,
            ),
        };
        if let Some(values) = o.get("const").map(std::slice::from_ref).or_else(|| o.get("enum")?.as_array().map(Vec::as_slice)) {
            if let Some(k) = says.iter().find(|k| !["type", "enum", "const"].contains(k)) {
                return Err(format!("`{k}` beside a list of values is not supported for a value that may be a string"));
            }
            for v in values.iter().filter(|v| types.as_ref().is_none_or(|ts| ts.iter().any(|t| is_of(t, v)))) {
                match v {
                    Value::String(s) => self.string(s),
                    Value::Null => self.others.push(json!({"type": "null"})),
                    v => self.others.push(json!({"const": v})),
                }
            }
            return Ok(());
        }
        let types = match types {
            Some(t) => t,
            None if says.is_empty() => vec!["null", "boolean", "number", "string", "array", "object"],
            // a shape without a type is meant as one
            None => match says.iter().find(|k| about(k) == Some("any") || about(k) != about(says[0])) {
                Some(k) => return Err(format!("`{k}` without a `type` is not supported for a value that may be a string")),
                None => vec![about(says[0]).unwrap_or("any")],
            },
        };
        for t in types {
            if t == "string" {
                if let Some(k) = says.iter().find(|k| OF_STRINGS.contains(k) || (OF_ANY.contains(k) && **k != "type")) {
                    return Err(format!("`{k}` is not supported on a string in this model's calls"));
                }
                self.strings = Strings::Any;
                continue;
            }
            // only what limits this type: `minimum` beside `["string", "integer"]` says nothing about the strings
            let mut one = o.clone();
            one.insert("type".into(), t.into());
            let of = if t == "integer" { "number" } else { t };
            one.retain(|k, _| about(k).is_none_or(|a| a == "any" || a == of));
            self.others.push(Value::Object(one));
        }
        Ok(())
    }
}

/// Whether `v` is of the JSON Schema type `t`.
fn is_of(t: &str, v: &Value) -> bool {
    match t {
        "null" => v.is_null(),
        "boolean" => v.is_boolean(),
        "integer" => v.as_f64().is_some_and(|f| f.fract() == 0.0),
        "number" => v.is_number(),
        "string" => v.is_string(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        _ => false,
    }
}

/// The arguments of a strict call from the text of its parameters, and what follows them. `None`: the text ends inside one.
pub(super) fn arguments<'a>(layout: Layout, params: &[Param], text: &'a str) -> Option<(String, &'a str)> {
    let (open, close) = match layout {
        Layout::FunctionBlock => ("<parameter=", ">"),
        Layout::Glm => ("<arg_key>", "</arg_key>"),
        Layout::Dsml => ("<｜DSML｜ parameter name=\"", "\" string=\""),
        Layout::MiniCpm5 { .. } | Layout::Mistral { .. } => ("<param name=\"", "\">"),
    };
    let end = end(layout);
    let mut args: Vec<String> = Vec::new();
    let mut rest = text;
    loop {
        rest = rest.trim_start_matches('\n');
        let Some(after) = rest.strip_prefix(open) else {
            return Some((format!("{{{}}}", args.join(",")), rest));
        };
        let (key, after) = after.split_once(close)?;
        let value = &params.iter().find(|p| p.key == key)?.value;
        let (string, after) = match layout {
            Layout::Dsml => after.split_once("\">").map(|(string, after)| (Some(string == "true"), after))?,
            Layout::Glm => (None, after.trim_start_matches('\n').strip_prefix("<arg_value>")?),
            _ => (None, after),
        };
        let mut ends = after.match_indices(end);
        let (json, at) = ends.find_map(|(at, _)| Some((value.read(layout, string, &after[..at])?, at)))?;
        args.push(format!("{}:{json}", quoted(key)));
        rest = &after[at + end.len()..];
    }
}
