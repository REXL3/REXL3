//! MiniCPM5's calls in a notation its template does not define.
//!
//! After a long text the model names the right function and the right arguments and often wraps them in tags of its own choice. Replies seen
//! (the original bf16 weights write such forms too), each a whole reply after the reasoning block:
//!
//! ```text
//! <tool_call>{"name": "f", "arguments": {"k": 1}}</tool_call>          the object alone, or in a code block, may be the whole reply
//! <tool_call><name>f</name><arguments>{"k": 1}</arguments></tool_call>
//! <invoke name="f"><parameter name="k">1</parameter></invoke>
//! <tool_calls><tool_call name="f"><parameter name="k">1</parameter></tool_call></tool_calls>
//! <tool_calls><tool_call name="f" arguments={"k": 1} /></tool_calls>
//! <tool_call>{'name': 'f', 'arguments': {'k': True}}</tool_call>      an object the way Python prints it, wherever one may stand
//! ```
//!
//! [`crate::tools::ToolSplitter`] holds the text from [`begins`] on until the reply ends and gives it to [`read`]. A call is one only when it is
//! complete and the request offers a function of exactly that name; every other text stays text.

use crate::pyliteral;
use crate::tools::{minicpm5_param_text, outside_cdata, parse_minicpm5_call, ToolCall, ToolSchemas};
use serde_json::{Map, Value};

/// The tags one call may stand in.
const CALL: [&str; 3] = ["tool_call", "invoke", "function_call"];
/// The tags that may enclose the calls of a reply.
const LIST: [&str; 2] = ["tool_calls", "function_calls"];
/// What opens and closes a code block.
const FENCE: &str = "```";
/// How the arguments are named.
const ARGUMENTS: [&str; 3] = ["arguments", "parameters", "args"];

/// Whether a call in another notation begins in a text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Begins {
    No,
    /// At this byte.
    At(usize),
    /// The text from this byte on may still become one.
    Maybe(usize),
}

/// The first place in `text` where a call in another notation begins: one of the tags, or, when nothing but whitespace was written before
/// (`first`), a JSON object that names an offered function.
pub fn begins(text: &str, first: bool, schemas: &ToolSchemas) -> Begins {
    if first {
        let at = text.len() - text.trim_start().len();
        match json_head(&text[at..], schemas) {
            Some(true) => return Begins::At(at),
            Some(false) if at < text.len() => return Begins::Maybe(at),
            _ => {}
        }
    }
    for (at, _) in text.match_indices('<') {
        let rest = &text[at + 1..];
        let ends = |r: &str| r.starts_with(|c: char| c == '>' || c == '/' || c.is_whitespace());
        if CALL.iter().chain(&LIST).any(|t| rest.strip_prefix(t).is_some_and(ends)) {
            return Begins::At(at);
        }
        if CALL.iter().chain(&LIST).any(|t| t.starts_with(rest)) {
            return Begins::Maybe(at);
        }
    }
    Begins::No
}

/// Whether `text` begins as `{"name": "f"` with an offered function, in either quote, after a `[` as a list of calls has it, or in a code
/// block: `Some(false)` while it may still become that.
fn json_head(text: &str, schemas: &ToolSchemas) -> Option<bool> {
    let mut rest = text;
    if FENCE.starts_with(rest) {
        return Some(false);
    }
    if let Some(block) = rest.strip_prefix(FENCE) {
        if "json".starts_with(block) {
            return Some(false);
        }
        rest = block.strip_prefix("json").unwrap_or(block).trim_start();
    }
    rest = rest.strip_prefix('[').unwrap_or(rest).trim_start();
    // JSON's quotes, or the ones Python prints: nothing, "not yet" and "yes" are in this order
    named(rest, '"', schemas).max(named(rest, '\'', schemas))
}

/// [`json_head`] of an object whose key and name stand in `quote`.
fn named(text: &str, quote: char, schemas: &ToolSchemas) -> Option<bool> {
    let mut rest = text;
    for want in ["{", &format!("{quote}name{quote}"), ":"] {
        if want.starts_with(rest) && rest.len() < want.len() {
            return Some(false);
        }
        rest = rest.strip_prefix(want)?.trim_start();
    }
    if rest.is_empty() {
        return Some(false);
    }
    let name = rest.strip_prefix(quote)?;
    match name.split_once(quote) {
        Some((name, _)) => schemas.offers(name).then_some(true),
        None => schemas.names().any(|n| n.starts_with(name)).then_some(false),
    }
}

/// The calls `text` begins with, after any whitespace, and the text after them. A text that does not begin with a whole call is returned as it
/// is, and so is one that begins with a call written as plain JSON when anything else follows: JSON in a longer text may be an example.
pub fn read(text: &str, schemas: &ToolSchemas) -> (Vec<ToolCall>, String) {
    if let Some(value) = plain_json(text) {
        let calls = whole(value).and_then(|v| from_json(v, schemas));
        return calls.map_or_else(|| (Vec::new(), text.to_string()), |calls| (calls, String::new()));
    }
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some((mut found, after)) = next(between(rest).trim_start(), schemas) {
        calls.append(&mut found);
        rest = after;
    }
    if !calls.is_empty() {
        rest = between(rest);
        if rest.trim().is_empty() {
            rest = "";
        }
    }
    (calls, rest.to_string())
}

/// The JSON a reply consists of: the whole text, or what a code block that is the whole text holds.
fn plain_json(text: &str) -> Option<&str> {
    let text = text.trim();
    let json = match text.strip_prefix(FENCE) {
        Some(block) => block.strip_prefix("json").unwrap_or(block).strip_suffix(FENCE)?.trim(),
        None => text,
    };
    json.starts_with(['{', '[']).then_some(json)
}

/// `text` after the tags that stand around calls.
fn between(mut text: &str) -> &str {
    let tag = |t: &str| {
        let inner = t.strip_prefix("</").or_else(|| t.strip_prefix('<'))?;
        LIST.iter().find_map(|word| inner.strip_prefix(word)?.trim_start().strip_prefix('>').map(str::len))
    };
    while let Some(left) = tag(text.trim_start()) {
        text = &text[text.len() - left..];
    }
    text
}

/// The call in tags (or the calls, where its tag holds a list) that `text` begins with, and what follows it.
fn next<'a>(text: &'a str, schemas: &ToolSchemas) -> Option<(Vec<ToolCall>, &'a str)> {
    let tag = open_tag(text)?;
    CALL.contains(&tag.word).then_some(())?;
    let mut call = Written { name: tag.text("name"), ..Default::default() };
    for (_, value) in tag.attributes.iter().filter(|(key, _)| ARGUMENTS.contains(key)) {
        call.object(value.clone())?;
    }
    if tag.closed {
        return Some((vec![call.finish(schemas)?], tag.after));
    }
    let mut rest = tag.after.trim_start();
    loop {
        if let Some(after) = closing(rest, tag.word) {
            return Some((vec![call.finish(schemas)?], after));
        }
        if rest.starts_with(['{', '[']) {
            let (value, after) = value(rest)?;
            let names_itself = value.get("name").is_some() || value.is_array();
            if names_itself && call.name.is_none() {
                let calls = from_json(value, schemas)?;
                return Some((calls, closing(after.trim_start(), tag.word)?));
            }
            call.object(value)?;
            rest = after.trim_start();
            continue;
        }
        let part = open_tag(rest)?;
        if part.word == "function" {
            // the template's own call in a tag it does not need
            let end = outside_cdata(part.head, "</function>")?;
            let native = parse_minicpm5_call(&part.head[..end], schemas)?;
            let after = part.head[end + "</function>".len()..].trim_start();
            return Some((vec![native], closing(after, tag.word)?));
        }
        let end = format!("</{}>", part.word);
        let at = outside_cdata(part.after, &end)?;
        let inner = &part.after[..at];
        match part.word {
            "name" if call.name.is_none() => call.name = Some(inner.trim().to_string()),
            "parameter" | "param" => call.values.push((part.text("name")?, minicpm5_param_text(inner))),
            word if ARGUMENTS.contains(&word) => call.inside(inner)?,
            _ => return None,
        }
        rest = part.after[at + end.len()..].trim_start();
    }
}

/// What follows the closing tag of `word` that `text` begins with. A reply may also end without it.
fn closing<'a>(text: &'a str, word: &str) -> Option<&'a str> {
    if text.is_empty() {
        return Some(text);
    }
    text.strip_prefix("</")?.strip_prefix(word)?.trim_start().strip_prefix('>')
}

/// A call as far as it was read.
#[derive(Default)]
struct Written {
    name: Option<String>,
    /// Arguments that came as JSON.
    object: Option<Map<String, Value>>,
    /// Arguments that came as text, one by one.
    values: Vec<(String, String)>,
}

impl Written {
    /// Take the arguments as one JSON object, or as the text of one.
    fn object(&mut self, value: Value) -> Option<()> {
        let value = match value {
            Value::String(text) => whole(&text)?,
            other => other,
        };
        let Value::Object(object) = value else { return None };
        self.object.get_or_insert_default().extend(object);
        Some(())
    }

    /// Take what stands in an `<arguments>` tag: an object, or parameters one by one.
    fn inside(&mut self, text: &str) -> Option<()> {
        let mut rest = text.trim();
        if rest.is_empty() || rest.starts_with('{') {
            return if rest.is_empty() { Some(()) } else { self.object(whole(rest)?) };
        }
        while !rest.is_empty() {
            let part = open_tag(rest)?;
            let end = format!("</{}>", part.word);
            let at = outside_cdata(part.after, &end)?;
            matches!(part.word, "parameter" | "param").then_some(())?;
            self.values.push((part.text("name")?, minicpm5_param_text(&part.after[..at])));
            rest = part.after[at + end.len()..].trim_start();
        }
        Some(())
    }

    fn finish(self, schemas: &ToolSchemas) -> Option<ToolCall> {
        let name = self.name.filter(|n| schemas.offers(n))?;
        let mut arguments = self.object.unwrap_or_default();
        for (key, text) in self.values {
            arguments.entry(&key).or_insert_with(|| schemas.typed_or_python(&name, &key, &text));
        }
        Some(ToolCall { name, arguments: Value::Object(arguments).to_string() })
    }
}

/// The call an object with `name` and its arguments is, or the calls of a list of them.
fn from_json(value: Value, schemas: &ToolSchemas) -> Option<Vec<ToolCall>> {
    match value {
        Value::Array(list) if !list.is_empty() => {
            let calls: Option<Vec<_>> = list.into_iter().map(|v| from_json(v, schemas)).collect();
            Some(calls?.into_iter().flatten().collect())
        }
        Value::Object(mut object) => {
            let mut call = Written { name: Some(object.get("name")?.as_str()?.to_string()), ..Default::default() };
            call.object(ARGUMENTS.iter().find_map(|key| object.remove(*key))?)?;
            Some(vec![call.finish(schemas)?])
        }
        _ => None,
    }
}

/// The value `text` begins with, as JSON or else the way Python prints it, and what follows it.
fn value(text: &str) -> Option<(Value, &str)> {
    let mut values = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    match values.next()? {
        Ok(value) => Some((value, &text[values.byte_offset()..])),
        Err(_) => pyliteral::begin(text),
    }
}

/// The one value `text` is, as JSON or else the way Python prints it.
fn whole(text: &str) -> Option<Value> {
    serde_json::from_str(text).ok().or_else(|| pyliteral::parse(text))
}

/// An opening tag.
struct Tag<'a> {
    word: &'a str,
    attributes: Vec<(&'a str, Value)>,
    /// Whether it closes itself (`/>`).
    closed: bool,
    /// The text after the tag's word, attributes included.
    head: &'a str,
    /// The text after the tag.
    after: &'a str,
}

impl Tag<'_> {
    fn text(&self, key: &str) -> Option<String> {
        self.attributes.iter().find(|(k, _)| *k == key).and_then(|(_, v)| v.as_str()).map(|v| v.trim().to_string())
    }
}

/// The opening tag `text` begins with. An attribute is quoted text or, as the model writes `arguments={...}`, an object.
fn open_tag(text: &str) -> Option<Tag<'_>> {
    let rest = text.strip_prefix('<')?;
    let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))?;
    let (word, head) = rest.split_at(end);
    let mut tag = Tag { word, attributes: Vec::new(), closed: false, head, after: head };
    if word.is_empty() {
        return None;
    }
    let mut rest = head.trim_start();
    loop {
        if let Some(after) = rest.strip_prefix("/>") {
            (tag.closed, tag.after) = (true, after);
            return Some(tag);
        }
        if let Some(after) = rest.strip_prefix('>') {
            tag.after = after;
            return Some(tag);
        }
        let (key, given) = rest.split_once('=')?;
        let given = given.trim_start();
        let (given, after) = match given.chars().next()? {
            '{' => value(given)?,
            quote @ ('"' | '\'') => {
                let (inner, after) = given[1..].split_once(quote)?;
                (Value::from(inner), after)
            }
            _ => return None,
        };
        tag.attributes.push((key.trim(), given));
        rest = after.trim_start();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{ToolSplitter, MINICPM5_TOOL_SYNTAX};
    use serde_json::json;

    fn schemas() -> ToolSchemas {
        ToolSchemas::from_request(&json!({"tools": [
            {"type": "function", "function": {"name": "report_codes", "parameters": {"type": "object", "properties": {
                "codes": {"type": "array", "items": {"type": "string"}}, "note": {"type": "string"}, "n": {"type": "integer"}}}}},
            {"type": "function", "function": {"name": "now"}}
        ]}))
        .unwrap()
    }

    /// The text and the calls of a reply that arrives `step` bytes at a time (every text here is ASCII).
    fn stream(mut split: ToolSplitter, reply: &str, step: usize) -> (String, Vec<(String, Value)>) {
        let (mut text, mut calls) = (String::new(), Vec::new());
        for piece in reply.as_bytes().chunks(step) {
            let (t, c) = split.push(std::str::from_utf8(piece).unwrap());
            text.push_str(&t);
            calls.extend(c);
        }
        let (t, c) = split.finish();
        text.push_str(&t);
        calls.extend(c);
        (text, calls.into_iter().map(|c| (c.name, serde_json::from_str(&c.arguments).unwrap())).collect())
    }

    fn all_ways(reply: &str) -> (String, Vec<(String, Value)>) {
        let new = || ToolSplitter::with_syntax(schemas(), MINICPM5_TOOL_SYNTAX);
        let whole = stream(new(), reply, reply.len().max(1));
        for step in 1..12 {
            assert_eq!(stream(new(), reply, step), whole, "{step} bytes at a time: {reply}");
        }
        whole
    }

    const TWO: &str = r#"["A1", "B2"]"#;

    /// Every form is one the model wrote in our tests, with its whitespace.
    fn seen() -> Vec<String> {
        vec![
            format!("<tool_call>\n{{\"name\": \"report_codes\", \"arguments\": {{\"codes\": {TWO}}}}}\n</tool_call>"),
            r#"{"name":"report_codes","arguments":{"codes":["A1","B2"]}}"#.to_string(),
            format!("<tool_call>\n  <name>report_codes</name>\n  <arguments>\n    {{\"codes\": {TWO}}}\n  </arguments>\n</tool_call>"),
            format!("<invoke name=\"report_codes\">\n<parameter name=\"codes\">{TWO}</parameter>\n</invoke>"),
            format!(
                "<tool_calls>\n<tool_call name=\"report_codes\">\n<parameter name=\"codes\">{TWO}</parameter>\n</tool_call>\n</tool_calls>"
            ),
            format!("<tool_calls>\n<tool_call name=\"report_codes\" arguments={{\"codes\": {TWO}}} />\n</tool_calls>"),
            format!("```json\n{{\n  \"name\": \"report_codes\",\n  \"arguments\": {{\n    \"codes\": {TWO}\n  }}\n}}\n```"),
            "<tool_call>\n{'name': 'report_codes', 'arguments': {'codes': ['A1', 'B2']}}\n</tool_call>".to_string(),
        ]
    }

    fn call(arguments: Value) -> (String, Value) {
        ("report_codes".to_string(), arguments)
    }

    #[test]
    fn a_call_in_any_form_the_model_wrote_is_a_call() {
        let want = vec![call(json!({"codes": ["A1", "B2"]}))];
        for reply in seen() {
            assert_eq!(all_ways(&reply), (String::new(), want.clone()), "{reply}");
            assert_eq!(all_ways(&format!("\n\n{reply}\n")), (String::new(), want.clone()), "whitespace around {reply}");
        }
    }

    #[test]
    fn several_calls_text_around_them_and_the_template_s_own_calls_are_read_too() {
        let two = "<tool_calls><tool_call name=\"now\" /><tool_call name=\"report_codes\"><param name=\"n\">3</param></tool_call></tool_calls>";
        let calls = vec![("now".to_string(), json!({})), call(json!({"n": 3}))];
        assert_eq!(all_ways(two), (String::new(), calls.clone()));
        let list = r#"[{"name": "now", "arguments": {}}, {"name": "report_codes", "parameters": "{\"n\": 3}"}]"#;
        assert_eq!(all_ways(list), (String::new(), calls.clone()));
        let printed = "[{'name': 'now', 'arguments': {}}, {'name': 'report_codes', 'arguments': \"{'n': 3}\"}]";
        assert_eq!(all_ways(printed), (String::new(), calls.clone()));
        let tags = "<tool_calls><tool_call name='now' arguments={} /><tool_call><name>report_codes</name>\
                    <arguments>{'n': 3}</arguments></tool_call></tool_calls>";
        assert_eq!(all_ways(tags), (String::new(), calls.clone()));
        assert_eq!(all_ways(&format!("Here it is.\n{two}\nDone.")), ("Here it is.\nDone.".to_string(), calls));
        let own = "<function name=\"report_codes\"><param name=\"n\">3</param></function>";
        let one = vec![call(json!({"n": 3}))];
        assert_eq!(all_ways(&format!("<tool_call>\n{own}\n</tool_call>")), (String::new(), one.clone()));
        assert_eq!(all_ways(&format!("<tool_call> is a tag. {own}")), ("<tool_call> is a tag.".to_string(), one.clone()));
        let (_, calls) = all_ways(&format!("{}\n{own}", seen()[0]));
        assert_eq!(calls, [call(json!({"codes": ["A1", "B2"]})), call(json!({"n": 3}))]);
        // a parameter's text is typed as in the template's own calls, and a section holds any text
        let texts = "<invoke name=\"report_codes\"><parameter name=\"note\"><![CDATA[a </parameter> b]]></parameter>\
                     <parameter name=\"codes\">['x']</parameter></invoke>";
        assert_eq!(all_ways(texts).1, [call(json!({"note": "a </parameter> b", "codes": ["x"]}))]);
    }

    #[test]
    fn text_stays_text() {
        for reply in [
            "Write <tool_call> around a call.",
            "<tool_call>\n{\"name\": \"other\", \"arguments\": {}}\n</tool_call>",
            "<invoke name=\"other\"></invoke>",
            "{\"name\": \"Paris\", \"country\": \"France\"}",
            "{\"name\": \"report_codes\"}",
            "{'name': 'Paris', 'country': 'France'}",
            "{'name': 'report_codes'}",
            "{'name': 'report_codes', 'arguments': {}} is how a call looks.",
            "<tool_call>\n{'name': 'report_codes', 'arguments': {'codes': ['A1'}}\n</tool_call>",
            "<tool_call>\n{'name': 'report_codes', 'arguments': dict(codes=['A1'])}\n</tool_call>",
            "The codes are {\"name\": \"report_codes\", \"arguments\": {}}",
            "[1, 2]",
            "{\"name\": \"report_codes\", \"arguments\": {}} is how a call looks.",
            "```json\n{\"name\": \"report_codes\", \"arguments\": {}}\n```\nThis is how a call looks.",
            "```json\n{\"n\": 1}\n```",
            "```rust\nfn main() {}\n```",
            "<tool_call>\n{\"name\": \"report_codes\", \"arguments\": {\"codes\": [\"A1\"",
            "<tool_call name=\"report_codes\"><parameter name=\"codes\">[\"A1\"]",
            "<tool_call name=\"report_codes\"> what is this? </tool_call>",
            "a <toolbox> and 1 < 2",
        ] {
            assert_eq!(all_ways(reply), (reply.to_string(), vec![]), "{reply}");
        }
    }

    #[test]
    fn text_that_cannot_be_a_call_is_not_held_back() {
        let mut split = ToolSplitter::with_syntax(schemas(), MINICPM5_TOOL_SYNTAX);
        for (piece, out) in [("{\"na", ""), ("me\": \"re", ""), ("d\", ", "{\"name\": \"red\","), ("1}", " 1}")] {
            assert_eq!(split.push(piece).0, out, "{piece}");
        }
        let mut printed = ToolSplitter::with_syntax(schemas(), MINICPM5_TOOL_SYNTAX);
        for (piece, out) in [("{", ""), ("'name'", ""), (": 'n", ""), ("ew', ", "{'name': 'new',")] {
            assert_eq!(printed.push(piece).0, out, "{piece}");
        }
        assert_eq!(split.push(" <tool").0, "");
        assert_eq!(split.push("box> x").0, " <toolbox> x");
        assert_eq!(split.finish(), (String::new(), vec![]));
    }

    #[test]
    fn one_call_only_when_the_request_asks_for_one() {
        let split = ToolSplitter::with_syntax(schemas(), MINICPM5_TOOL_SYNTAX).at_most_one_call();
        let two = "<tool_call name=\"now\" /><tool_call name=\"now\" /> and more";
        assert_eq!(stream(split, two, 5), (String::new(), vec![("now".to_string(), json!({}))]));
    }
}
