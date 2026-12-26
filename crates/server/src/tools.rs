//! Tool calls for the chat templates: parsing the model's XML-style calls into OpenAI `tool_calls`, and normalizing
//! tool-call history so the template can render it. This file holds the shared machinery (the request's tool schemas, the
//! streaming splitter that finds the tool-call blocks) and the function-block syntax; a family with other markers or another block
//! syntax plugs into the same splitter through [`ToolSyntax`].
//!
//! A model that uses the function-block syntax is told (by its template) to answer with
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! Parameter values are text; they are typed from the request's tool schema (`integer`, `number`, `boolean`, `object`, `array`,
//! `null`, `string`), falling back to JSON when the parameter is not in the schema.

use serde_json::{json, Map, Value};
use std::collections::HashMap;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

/// One parsed call: the function name and its arguments as a JSON object text (the OpenAI `arguments` string).
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

/// Parameter types by function and parameter name, from the request's `tools`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolSchemas {
    /// The simple `type` of each parameter (the function-block typing rule).
    types: HashMap<String, HashMap<String, String>>,
    /// Each function's whole `parameters` schema (a typing rule that reads unions, enums and `$ref`s uses it).
    params: HashMap<String, Value>,
}

impl ToolSchemas {
    /// Schemas of the request's tools; `None` when the request offers none or sets `tool_choice` to `"none"`.
    pub fn from_request(body: &Value) -> Option<Self> {
        let tools = body.get("tools")?.as_array()?;
        if tools.is_empty() || body.get("tool_choice").and_then(|c| c.as_str()) == Some("none") {
            return None;
        }
        let mut types: HashMap<String, HashMap<String, String>> = HashMap::new();
        let mut params: HashMap<String, Value> = HashMap::new();
        for t in tools {
            let f = t.get("function").unwrap_or(t);
            let Some(name) = f.get("name").and_then(|n| n.as_str()) else { continue };
            let props = f.get("parameters").and_then(|p| p.get("properties")).and_then(|p| p.as_object());
            let m = types.entry(name.to_string()).or_default();
            for (k, v) in props.into_iter().flatten() {
                if let Some(ty) = v.get("type").and_then(|t| t.as_str()) {
                    m.insert(k.clone(), ty.to_string());
                }
            }
            if let Some(p) = f.get("parameters") {
                params.insert(name.to_string(), p.clone());
            }
        }
        Some(Self { types, params })
    }

    /// The declared schema of parameter `key` of function `func`, and the function's whole `parameters` schema (the root that a
    /// `$ref` such as `#/$defs/Unit` points into). `None` when the function or the parameter is not declared.
    pub fn resolve_name(&self, func: &str) -> Option<String> {
        if self.types.contains_key(func) || self.params.contains_key(func) {
            return Some(func.to_string());
        }
        let low = func.to_ascii_lowercase();
        let bare = low.rsplit("::").next().unwrap_or(&low);
        for k in self.types.keys().chain(self.params.keys()) {
            let kl = k.to_ascii_lowercase();
            if kl == low || kl == bare {
                return Some(k.clone());
            }
        }
        None
    }

    pub fn param_schema(&self, func: &str, key: &str) -> Option<(&Value, &Value)> {
        let root = self.params.get(func)?;
        Some((root.get("properties")?.get(key)?, root))
    }

    fn typed(&self, func: &str, key: &str, raw: &str) -> Value {
        let ty = self.types.get(func).and_then(|m| m.get(key)).map(String::as_str);
        let parsed = || serde_json::from_str::<Value>(raw.trim()).ok();
        match ty {
            Some("string") => Value::String(raw.to_string()),
            Some("integer") => parsed().filter(|v| v.is_i64() || v.is_u64()).unwrap_or_else(|| Value::String(raw.to_string())),
            Some("number") => parsed().filter(|v| v.is_number()).unwrap_or_else(|| Value::String(raw.to_string())),
            Some("boolean") => match raw.trim().to_ascii_lowercase().as_str() {
                "true" => Value::Bool(true),
                "false" => Value::Bool(false),
                _ => Value::String(raw.to_string()),
            },
            Some("null") => Value::Null,
            Some("object") | Some("array") => parsed().unwrap_or_else(|| Value::String(raw.to_string())),
            // not in the schema (or an exotic type): JSON when it parses to something structured, else the text
            _ => parsed().filter(|v| !v.is_string()).unwrap_or_else(|| Value::String(raw.to_string())),
        }
    }
}

/// Parse the inside of one `<tool_call>` block. `None` when it has no `<function=NAME>`.
pub fn parse_call(block: &str, schemas: &ToolSchemas) -> Option<ToolCall> {
    let at = block.find("<function=")?;
    let rest = &block[at + "<function=".len()..];
    let end = rest.find('>')?;
    let name = rest[..end].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let body = &rest[end + 1..];
    let body = body.split("</function>").next().unwrap_or(body);
    let mut args = Map::new();
    let mut cur = body;
    while let Some(p) = cur.find("<parameter=") {
        let after = &cur[p + "<parameter=".len()..];
        let Some(close) = after.find('>') else { break };
        let key = after[..close].trim().to_string();
        let val_start = &after[close + 1..];
        let (val, next) = match val_start.find("</parameter>") {
            Some(e) => (&val_start[..e], &val_start[e + "</parameter>".len()..]),
            None => (val_start, ""), // an unterminated value runs to the end of the block
        };
        // the template puts exactly one newline on each side of the value
        let val = val.strip_prefix('\n').unwrap_or(val);
        let val = val.strip_suffix('\n').unwrap_or(val);
        args.insert(key.clone(), schemas.typed(&name, &key, val));
        cur = next;
    }
    Some(ToolCall { arguments: Value::Object(args).to_string(), name })
}

/// Splits streamed assistant text into visible text and completed tool calls, holding back anything that might still turn
/// into a marker.
pub struct ToolSplitter {
    schemas: ToolSchemas,
    syntax: ToolSyntax,
    buf: String,
    in_call: bool,
    closed: bool,
    /// The most calls one reply may carry (`parallel_tool_calls: false` is 1); `None` is no cap.
    max_calls: Option<usize>,
    /// Calls completed so far.
    n_calls: usize,
    /// Incremental CDATA close-tag scanner state while `in_call` is true for MiniCPM5 syntax.
    cdata_scan: CdataScanner,
    /// Maximum unclosed CDATA bytes held back before treating the CDATA section as malformed.
    cdata_holdback: usize,
}

/// A family's parser for the inside of one tool-call block: `None` when it is not a call the family's template would produce.
pub type ParseCall = fn(&str, &ToolSchemas) -> Option<ToolCall>;

/// How a family writes tool calls in its reply: the text that opens and closes one call, and the reader of what is between them. Families
/// may share the `<tool_call>`..`</tool_call>` markers and differ inside, or use other markers.
#[derive(Clone, Copy)]
pub struct ToolSyntax {
    pub open: &'static str,
    pub close: &'static str,
    pub parse: ParseCall,
}

/// The function-block syntax (`<tool_call><function=NAME><parameter=KEY>`).
pub const FUNCTION_BLOCK_TOOL_SYNTAX: ToolSyntax = ToolSyntax { open: OPEN, close: CLOSE, parse: parse_call };

pub const DSML_OPEN: &str = "<｜DSML｜ invoke";
pub const DSML_CLOSE: &str = "</｜DSML｜ invoke>";

/// DeepSeek-V4.1 DSML tool syntax (`<｜DSML｜ calls><｜DSML｜ invoke name="..."><｜DSML｜ parameter name="..." string="true|false">...`).
pub const DSML_TOOL_SYNTAX: ToolSyntax = ToolSyntax { open: DSML_OPEN, close: DSML_CLOSE, parse: parse_dsml_call };

/// MiniCPM5-MoE's tool syntax: a bare `<function name="NAME">...<param name="KEY">VALUE</param>...</function>` call
/// (values needing it are CDATA-wrapped). The splitter leaves the opening tag's attributes with the param list for the parser.
pub const MINICPM5_OPEN: &str = "<function name=\"";
pub const MINICPM5_CLOSE: &str = "</function>";
pub const MINICPM5_TOOL_SYNTAX: ToolSyntax =
    ToolSyntax { open: MINICPM5_OPEN, close: MINICPM5_CLOSE, parse: parse_minicpm5_call };

pub fn parse_minicpm5_call(block: &str, schemas: &ToolSchemas) -> Option<ToolCall> {
    // The splitter consumes only `<function`, so the opening tag's remainder is still here (` name = "f">`). Older
    // callers pass what the exact `<function name="` marker left (`f">`); accept both spellings.
    let gt = unquoted_gt(block)?;
    let header = &block[..gt];
    let raw_name = name_attribute(header).map(str::trim).filter(|n| !n.is_empty()).or_else(|| {
        let legacy = header.trim().trim_matches(|c| c == '"' || c == '\'');
        (!legacy.is_empty() && !legacy.contains(char::is_whitespace)).then_some(legacy)
    })?;
    let name = schemas.resolve_name(raw_name)?;
    let body = &block[gt + 1..];
    let mut args = Map::new();
    let mut cur = body;
    while let Some(p) = minicpm5_param_at(cur) {
        let after = &cur[p + "<param".len()..];
        let Some(gt) = unquoted_gt(after) else { break };
        let Some(raw_key) = name_attribute(&after[..gt]) else { break };
        let key = raw_key.trim().to_string();
        if key.is_empty() {
            break;
        }
        let val_start = &after[gt + 1..];
        let (val, next) = match scan_outside_cdata(val_start, "</param>", 0) {
            CdataScan::Found(e) => (&val_start[..e], &val_start[e + "</param>".len()..]),
            CdataScan::PendingCdata | CdataScan::NotFound { .. } => (val_start, ""), // an unterminated value runs to the end of the block
        };
        let raw = minicpm5_param_text(val);
        if !args.contains_key(&key) {
            args.insert(key.clone(), schemas.typed(&name, &key, &raw));
        }
        cur = next;
    }
    Some(ToolCall { name, arguments: Value::Object(args).to_string() })
}

pub fn parse_dsml_call(raw_block: &str, schemas: &ToolSchemas) -> Option<ToolCall> {
    let norm_block = raw_block
        .replace("<parameter ", "<｜DSML｜ parameter ")
        .replace("</parameter>", "</｜DSML｜ parameter>")
        .replace("<｜DSML｜parameter", "<｜DSML｜ parameter")
        .replace("</｜DSML｜parameter>", "</｜DSML｜ parameter>");
    let block = norm_block.as_str();
    let name_pos = block.find("name=\"")?;
    let after_name = &block[name_pos + "name=\"".len()..];
    let name_end = after_name.find('"')?;
    let raw_name = after_name[..name_end].trim();
    if raw_name.is_empty() {
        return None;
    }
    let name = schemas.resolve_name(raw_name)?;
    let close_tag = after_name[name_end..].find('>')?;
    let mut cur = &after_name[name_end + close_tag + 1..];
    let mut args = Map::new();
    while let Some(p) = cur.find("<｜DSML｜") {
        let after_dsml = &cur[p + "<｜DSML｜".len()..];
        let trimmed = after_dsml.trim_start_matches(' ');
        if !trimmed.starts_with("parameter") {
            cur = after_dsml;
            continue;
        }
        let param_rest = &trimmed["parameter".len()..];
        let Some(gt) = param_rest.find('>') else { break };
        let header = &param_rest[..gt];
        let Some(k_pos) = header.find("name=\"") else {
            cur = &param_rest[gt + 1..];
            continue;
        };
        let k_after = &header[k_pos + "name=\"".len()..];
        let Some(k_end) = k_after.find('"') else { break };
        let key = k_after[..k_end].to_string();
        let is_str = if let Some(s_pos) = header.find("string=\"") {
            let s_after = &header[s_pos + "string=\"".len()..];
            s_after.starts_with("true")
        } else {
            true
        };
        let val_start = &param_rest[gt + 1..];
        let (val, next_cur) = if let Some(e1) = val_start.find("</｜DSML｜ parameter>") {
            (&val_start[..e1], &val_start[e1 + "</｜DSML｜ parameter>".len()..])
        } else if let Some(e2) = val_start.find("</｜DSML｜parameter>") {
            (&val_start[..e2], &val_start[e2 + "</｜DSML｜parameter>".len()..])
        } else {
            (val_start, "")
        };
        if !args.contains_key(&key) {
            let typed_val = if is_str {
                schemas.typed(&name, &key, val)
            } else {
                serde_json::from_str::<Value>(val.trim()).unwrap_or_else(|_| schemas.typed(&name, &key, val))
            };
            args.insert(key, typed_val);
        }
        cur = next_cur;
    }
    Some(ToolCall { name, arguments: Value::Object(args).to_string() })
}

/// The first `>` outside a single- or double-quoted attribute value.
fn unquoted_gt(s: &str) -> Option<usize> {
    let mut quote = None;
    for (i, c) in s.char_indices() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (None, '"' | '\'') => quote = Some(c),
            (None, '>') => return Some(i),
            _ => {}
        }
    }
    None
}

/// Maximum bytes held back while waiting for `<function` + whitespace to become `<function name="`.
const MAX_MINICPM5_OPEN_HOLDBACK: usize = 64;

/// Maximum bytes held back after an unclosed `<![CDATA[` inside a MiniCPM5 call before treating it as malformed so
/// the rest of the stream does not stall until EOF. Sized well above any realistic tool-call argument (e.g. writing
/// large files) while still bounding memory on an unterminated CDATA section.
const MAX_MINICPM5_CDATA_HOLDBACK: usize = 16 * 1024 * 1024;

/// Outcome of scanning for a closing tag outside `<![CDATA[...]]>` sections.
enum CdataScan {
    Found(usize),
    /// An unclosed `<![CDATA[` is still within `max_unclosed` bytes; wait for `]]>`.
    PendingCdata,
    /// Not found; `abandoned_cdata` is true when an unclosed `<![CDATA[` exceeded `max_unclosed`.
    NotFound {
        abandoned_cdata: bool,
    },
}

/// Incremental scanner state for finding a closing tag outside `<![CDATA[...]]>` sections without rescanning
/// `ToolSplitter::buf` from byte 0 on every push.
#[derive(Default)]
struct CdataScanner {
    /// Byte offset in `s` where scanning resumes on the next push (always a UTF-8 char boundary).
    cursor: usize,
    /// Payload start offset (right after `<![CDATA[`) when currently inside an open CDATA section.
    cdata_start: Option<usize>,
}

impl CdataScanner {
    fn reset(&mut self) {
        self.cursor = 0;
        self.cdata_start = None;
    }

    /// Resume scanning `s` for `needle` outside `<![CDATA[...]]>` sections. An unclosed `<![CDATA[` hides later
    /// markers only up to `max_unclosed` bytes so an unterminated CDATA cannot hold back the rest of a stream forever.
    fn scan(&mut self, s: &str, needle: &str, max_unclosed: usize) -> CdataScan {
        let mut abandoned_cdata = false;
        while self.cursor < s.len() {
            if let Some(after_start) = self.cdata_start {
                if let Some(end) = s[self.cursor..].find("]]>") {
                    self.cursor += end + "]]>".len();
                    self.cdata_start = None;
                } else if s.len() - after_start <= max_unclosed {
                    let hold = partial_marker(&s[self.cursor..], "]]>");
                    self.cursor = s.len() - hold;
                    return CdataScan::PendingCdata;
                } else {
                    abandoned_cdata = true;
                    self.cdata_start = None;
                    self.cursor = after_start;
                }
            } else {
                let rest = &s[self.cursor..];
                let next_needle = rest.find(needle);
                let next_cdata = rest.find("<![CDATA[");
                match (next_needle, next_cdata) {
                    (Some(n), None) => return CdataScan::Found(self.cursor + n),
                    (Some(n), Some(c)) if n < c => return CdataScan::Found(self.cursor + n),
                    (_, Some(c)) => {
                        let after_start = self.cursor + c + "<![CDATA[".len();
                        self.cdata_start = Some(after_start);
                        self.cursor = after_start;
                    }
                    (None, None) => {
                        let hold = partial_marker(rest, needle).max(partial_marker(rest, "<![CDATA["));
                        self.cursor = s.len() - hold;
                        return CdataScan::NotFound { abandoned_cdata };
                    }
                }
            }
        }
        if self.cdata_start.is_some() {
            CdataScan::PendingCdata
        } else {
            CdataScan::NotFound { abandoned_cdata }
        }
    }
}

/// Find the first occurrence of `needle` outside `<![CDATA[...]]>` sections. An unclosed `<![CDATA[` hides later
/// markers only up to `max_unclosed` bytes so an unterminated CDATA cannot hold back the rest of a stream forever.
fn scan_outside_cdata(s: &str, needle: &str, max_unclosed: usize) -> CdataScan {
    CdataScanner::default().scan(s, needle, max_unclosed)
}

/// The `name` attribute of an XML-ish opening tag's inside text, tolerant of whitespace and either quote.
fn name_attribute(header: &str) -> Option<&str> {
    let s = header.trim_start();
    let s = s.strip_prefix("name")?;
    let s = s.trim_start().strip_prefix('=')?.trim_start();
    let quote = s.chars().next().filter(|c| matches!(c, '"' | '\''))?;
    let rest = &s[quote.len_utf8()..];
    let end = rest.find(quote)?;
    Some(&rest[..end])
}

/// Concatenate the payloads when `s` consists solely of one or more adjacent `<![CDATA[...]]>` sections (including the
/// standard XML `]]]]><![CDATA[>` escape for `]]>`).
fn unwrap_pure_cdata(s: &str) -> Option<String> {
    let mut rest = s;
    let mut out = String::new();
    let mut count = 0usize;
    while let Some(after) = rest.strip_prefix("<![CDATA[") {
        let end = after.find("]]>")?;
        out.push_str(&after[..end]);
        rest = &after[end + "]]>".len()..];
        count += 1;
    }
    (count > 0 && rest.is_empty()).then_some(out)
}

/// The literal text of a MiniCPM5 parameter value: whitespace around one or more CDATA wrappers is not part of the
/// value, while CDATA contents are byte-for-byte literal. Entity references outside CDATA are XML-unescaped.
fn minicpm5_param_text(raw: &str) -> String {
    if let Some(inner) = unwrap_pure_cdata(raw.trim()) {
        return inner;
    }
    // the template puts exactly one newline on each side of an ordinary value
    let raw = raw.strip_prefix('\n').unwrap_or(raw);
    let mut rest = raw.strip_suffix('\n').unwrap_or(raw);
    if !rest.contains("<![CDATA[") {
        return xml_unescape(rest);
    }
    let mut out = String::with_capacity(rest.len());
    while let Some(pos) = rest.find("<![CDATA[") {
        out.push_str(&xml_unescape(&rest[..pos]));
        let after = &rest[pos + "<![CDATA[".len()..];
        let Some(end) = after.find("]]>") else {
            out.push_str(&xml_unescape(&rest[pos..]));
            return out;
        };
        out.push_str(&after[..end]);
        rest = &after[end + "]]>".len()..];
    }
    out.push_str(&xml_unescape(rest));
    out
}

/// XML's five named entities plus decimal and hexadecimal numeric character references. Unknown or malformed references
/// are data, exactly as written.
fn xml_unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        let Some(semi) = after.find(';') else {
            out.push_str(&rest[amp..]);
            return out;
        };
        let entity = &after[..semi];
        let decoded = match entity {
            "lt" => Some("<".to_string()),
            "gt" => Some(">".to_string()),
            "amp" => Some("&".to_string()),
            "quot" => Some("\"".to_string()),
            "apos" => Some("'".to_string()),
            _ => entity
                .strip_prefix("#x")
                .or_else(|| entity.strip_prefix("#X"))
                .and_then(|h| u32::from_str_radix(h, 16).ok())
                .or_else(|| entity.strip_prefix('#').and_then(|d| d.parse::<u32>().ok()))
                .and_then(char::from_u32)
                .map(|c| c.to_string()),
        };
        if let Some(decoded) = decoded {
            out.push_str(&decoded);
            rest = &after[semi + 1..];
        } else {
            out.push('&');
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// Where a MiniCPM5 `<function ...>` opening tag starts, tolerant of whitespace and either quote. The splitter consumes
/// only `<function`; the parser then sees the rest of the opening tag, which also keeps malformed calls reproducible.
fn minicpm5_open_at(s: &str) -> Option<usize> {
    let mut at = 0;
    while let Some(rel) = s[at..].find("<function") {
        let pos = at + rel;
        let tail = &s[pos + "<function".len()..];
        let valid = tail.chars().next().is_some_and(char::is_whitespace)
            && tail
                .trim_start()
                .strip_prefix("name")
                .and_then(|v| v.trim_start().strip_prefix('='))
                .map(|v| v.trim_start())
                .is_some_and(|v| v.starts_with('"') || v.starts_with('\''));
        if valid {
            return Some(pos);
        }
        at = pos + 1;
    }
    None
}

/// Where the next MiniCPM5 `<param ...>` opening tag starts. The whitespace keeps a longer tag name from masquerading as
/// a parameter.
fn minicpm5_param_at(s: &str) -> Option<usize> {
    let mut at = 0;
    while let Some(rel) = s[at..].find("<param") {
        let pos = at + rel;
        let tail = &s[pos + "<param".len()..];
        if tail.chars().next().is_some_and(char::is_whitespace) {
            return Some(pos);
        }
        at = pos + 1;
    }
    None
}

/// Whether `after` (the text immediately following `<function`) can still become a valid MiniCPM5 opening tag
/// (`whitespace+ "name" whitespace* "=" whitespace* ('"' | '\'')`) once more bytes arrive.
fn could_be_minicpm5_open(after: &str) -> bool {
    if after.is_empty() {
        return true;
    }
    if !after.starts_with(char::is_whitespace) {
        return false;
    }
    let rest = after.trim_start();
    if rest.is_empty() || "name".starts_with(rest) {
        return true;
    }
    let Some(rest) = rest.strip_prefix("name") else { return false };
    let rest = rest.trim_start();
    if rest.is_empty() {
        return true;
    }
    let Some(rest) = rest.strip_prefix('=') else { return false };
    rest.trim_start().is_empty()
}

/// How much of a buffer suffix could still become a MiniCPM5 opening tag. Only a bounded prefix of
/// `<function` + whitespace + `name =` is held, so prose like `<function don't ...` streams immediately.
fn minicpm5_open_holdback(s: &str) -> usize {
    let mut hold = partial_marker(s, "<function");
    if let Some(pos) = s.rfind("<function") {
        let tail = &s[pos..];
        if tail.len() <= MAX_MINICPM5_OPEN_HOLDBACK && could_be_minicpm5_open(&tail["<function".len()..]) {
            hold = hold.max(tail.len());
        }
    }
    hold
}

/// Length of the longest suffix of `s` that is a proper prefix of `marker`.
fn partial_marker(s: &str, marker: &str) -> usize {
    (1..marker.len())
        .rev()
        .find(|&n| s.len() >= n && s.is_char_boundary(s.len() - n) && marker.starts_with(&s[s.len() - n..]))
        .unwrap_or(0)
}

impl ToolSplitter {
    /// A splitter for the function-block syntax (`<function=NAME><parameter=KEY>`).
    pub fn new(schemas: ToolSchemas) -> Self {
        Self::with_syntax(schemas, FUNCTION_BLOCK_TOOL_SYNTAX)
    }

    /// A splitter for a family's own markers and block syntax.
    pub fn with_syntax(schemas: ToolSchemas, syntax: ToolSyntax) -> Self {
        Self {
            schemas,
            syntax,
            buf: String::new(),
            in_call: false,
            closed: false,
            max_calls: None,
            n_calls: 0,
            cdata_scan: CdataScanner::default(),
            cdata_holdback: MAX_MINICPM5_CDATA_HOLDBACK,
        }
    }

    #[cfg(test)]
    fn with_cdata_holdback(mut self, limit: usize) -> Self {
        self.cdata_holdback = limit;
        self
    }

    /// Close the splitter once its first call completes (`parallel_tool_calls: false`): later text, and any later call, is dropped,
    /// and [`ToolSplitter::is_closed`] turns true so the server ends the reply there. Text before the call and the call itself are
    /// exactly what the uncapped splitter returns.
    pub fn at_most_one_call(mut self) -> Self {
        self.max_calls = Some(1);
        self
    }

    /// Count one completed call; true when that reached the cap.
    fn count_call(&mut self) -> bool {
        self.n_calls += 1;
        self.max_calls.is_some_and(|m| self.n_calls >= m)
    }

    /// True once an outer DSML calls container (`</｜DSML｜function_calls>` / `</｜DSML｜ calls>`) has closed, or the call cap of
    /// [`ToolSplitter::at_most_one_call`] is reached.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Feed more text; returns the text that is now known to be plain content and the calls completed by it.
    pub fn push(&mut self, text: &str) -> (String, Vec<ToolCall>) {
        if self.closed {
            return (String::new(), Vec::new());
        }
        let ToolSyntax { open, close, parse } = self.syntax;
        self.buf.push_str(text);
        if open == DSML_OPEN {
            for cw in [
                "</｜DSML｜ calls>",
                "</｜DSML｜calls>",
                "</｜DSML｜ tool_calls>",
                "</｜DSML｜tool_calls>",
                "</｜DSML｜ function_calls>",
                "</｜DSML｜function_calls>",
                "</tool calls>",
                "</function_calls>",
                "</calls>",
            ] {
                if let Some(pos) = self.buf.find(cw) {
                    self.buf.truncate(pos);
                    self.closed = true;
                    break;
                }
            }
            for w in [
                "<｜DSML｜ calls>",
                "</｜DSML｜ calls>",
                "<｜DSML｜calls>",
                "</｜DSML｜calls>",
                "<｜DSML｜ tool_calls>",
                "</｜DSML｜ tool_calls>",
                "<｜DSML｜tool_calls>",
                "</｜DSML｜tool_calls>",
                "<｜DSML｜ function_calls>",
                "</｜DSML｜ function_calls>",
                "<｜DSML｜function_calls>",
                "</｜DSML｜function_calls>",
                "<tool calls>",
                "</tool calls>",
                "<function_calls>",
                "</function_calls>",
                "</call>",
                "</calls>",
            ] {
                if self.buf.contains(w) {
                    self.buf = self.buf.replace(w, "");
                }
            }
            for (from, to) in [
                ("<｜DSML｜invoke", "<｜DSML｜ invoke"),
                ("<invoke ", "<｜DSML｜ invoke "),
                ("<tool ", "<｜DSML｜ invoke "),
                ("</｜DSML｜invoke>", "</｜DSML｜ invoke>"),
                ("</invoke>", "</｜DSML｜ invoke>"),
                ("</tool>", "</｜DSML｜ invoke>"),
                ("<｜DSML｜parameter", "<｜DSML｜ parameter"),
                ("<parameter ", "<｜DSML｜ parameter "),
                ("</｜DSML｜parameter>", "</｜DSML｜ parameter>"),
                ("</parameter>", "</｜DSML｜ parameter>"),
            ] {
                if self.buf.contains(from) {
                    self.buf = self.buf.replace(from, to);
                }
            }
        }
        let (mut out, mut calls) = (String::new(), Vec::new());
        loop {
            if self.in_call {
                let close_at = if close == MINICPM5_CLOSE {
                    match self.cdata_scan.scan(&self.buf, close, self.cdata_holdback) {
                        CdataScan::Found(e) => Some(e),
                        CdataScan::NotFound { abandoned_cdata: true } => {
                            // An unclosed CDATA exceeded the holdback bound with no closing tag: release the malformed
                            // call prefix so the rest of the stream flushes instead of stalling until EOF.
                            out.push_str("<function");
                            self.in_call = false;
                            self.cdata_scan.reset();
                            continue;
                        }
                        CdataScan::PendingCdata | CdataScan::NotFound { abandoned_cdata: false } => None,
                    }
                } else {
                    self.buf.find(close)
                };
                let Some(e) = close_at else {
                    if self.closed && self.syntax.open == DSML_OPEN {
                        let call = (self.syntax.parse)(&self.buf, &self.schemas);
                        self.buf.clear();
                        self.in_call = false;
                        self.cdata_scan.reset();
                        if let Some(c) = call {
                            calls.push(c);
                            self.count_call();
                        }
                    }
                    break;
                };
                let block: String = self.buf[..e].to_string();
                self.buf = self.buf[e + close.len()..].to_string();
                self.in_call = false;
                self.cdata_scan.reset();
                match parse(&block, &self.schemas) {
                    Some(c) => {
                        calls.push(c);
                        if self.count_call() {
                            // the cap is reached: whatever follows the call is not part of this reply
                            self.closed = true;
                            self.buf.clear();
                            break;
                        }
                    }
                    None => {
                        let shown_open = if open == MINICPM5_OPEN { "<function" } else { open };
                        out.push_str(&format!("{shown_open}{block}{close}")); // not a call we understand: keep it visible
                    }
                }
            } else if let Some((o, open_len)) = if open == MINICPM5_OPEN {
                minicpm5_open_at(&self.buf).map(|o| (o, "<function".len()))
            } else {
                self.buf.find(open).map(|o| (o, open.len()))
            } {
                // trailing whitespace before a call is separator, not content
                out.push_str(self.buf[..o].trim_end());
                self.buf = self.buf[o + open_len..].to_string();
                self.in_call = true;
                self.cdata_scan.reset();
            } else {
                // hold back a possible marker prefix and any trailing whitespace (it may precede a marker)
                let mut partial =
                    if open == MINICPM5_OPEN { minicpm5_open_holdback(&self.buf) } else { partial_marker(&self.buf, open) };
                if open == DSML_OPEN {
                    for w in [
                        "<｜DSML｜ calls>",
                        "</｜DSML｜ calls>",
                        "<｜DSML｜calls>",
                        "</｜DSML｜calls>",
                        "<｜DSML｜invoke",
                        "<｜DSML｜ tool_calls>",
                        "<｜DSML｜ function_calls>",
                        "<invoke ",
                        "<tool ",
                        "<tool calls>",
                        "</call>",
                        "</calls>",
                        "</invoke>",
                    ] {
                        partial = partial.max(partial_marker(&self.buf, w));
                    }
                }
                let before = &self.buf[..self.buf.len() - partial];
                let hold = partial + (before.len() - before.trim_end().len());
                let cut = self.buf.len() - hold;
                if self.closed {
                    self.buf.clear();
                } else {
                    out.push_str(&self.buf[..cut]);
                    self.buf = self.buf[cut..].to_string();
                }
                break;
            }
        }
        (out, calls)
    }

    /// End of the text: whatever is still held is plain content (an unterminated call is shown as written).
    pub fn finish(&mut self) -> (String, Vec<ToolCall>) {
        self.cdata_scan.reset();
        if self.closed {
            self.buf.clear();
            return (String::new(), Vec::new());
        }
        let rest = std::mem::take(&mut self.buf);
        if self.in_call {
            self.in_call = false;
            if self.syntax.open == DSML_OPEN {
                if let Some(c) = (self.syntax.parse)(&rest, &self.schemas) {
                    return (String::new(), vec![c]);
                }
            }
            let shown_open = if self.syntax.open == MINICPM5_OPEN { "<function" } else { self.syntax.open };
            return (format!("{shown_open}{rest}"), Vec::new());
        }
        (rest, Vec::new())
    }
}

/// Make assistant tool-call history renderable by the chat template, which iterates `tool_call.arguments|items`: OpenAI clients send
/// `arguments` as a JSON string. Also turns a null assistant `content` into an empty string, and a `developer` role into `system`.
pub fn normalize_messages(messages: &mut Value) -> Result<(), String> {
    let Some(list) = messages.as_array_mut() else { return Ok(()) };
    for (i, m) in list.iter_mut().enumerate() {
        // a `developer` message is a system message under its newer OpenAI name; no shipped chat template knows the role
        if m.get("role").and_then(|r| r.as_str()) == Some("developer") {
            m["role"] = json!("system");
        }
        if m.get("role").and_then(|r| r.as_str()) != Some("assistant") {
            continue;
        }
        if m.get("content").is_some_and(|c| c.is_null()) {
            m["content"] = json!("");
        }
        let Some(calls) = m.get_mut("tool_calls").and_then(|c| c.as_array_mut()) else { continue };
        for (j, c) in calls.iter_mut().enumerate() {
            let f = if c.get("function").is_some() { c.get_mut("function").unwrap() } else { c };
            if let Some(Value::String(s)) = f.get("arguments") {
                let parsed: Value = serde_json::from_str(s)
                    .map_err(|e| format!("messages[{i}].tool_calls[{j}].function.arguments is not JSON: {e}"))?;
                if !parsed.is_object() {
                    return Err(format!("messages[{i}].tool_calls[{j}].function.arguments must be a JSON object"));
                }
                f["arguments"] = parsed;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schemas() -> ToolSchemas {
        ToolSchemas::from_request(&json!({"tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"},
            "ratio": {"type": "number"}, "tags": {"type": "array"}, "opts": {"type": "object"}}}}}]}))
        .unwrap()
    }

    const CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>";

    #[test]
    fn parses_a_call_and_types_parameters_from_the_schema() {
        let c = parse_call(&CALL[OPEN.len()..CALL.len() - CLOSE.len()], &schemas()).unwrap();
        assert_eq!(c.name, "get_weather");
        let a: Value = serde_json::from_str(&c.arguments).unwrap();
        assert_eq!(a, json!({"city": "Paris", "days": 3, "metric": true, "tags": ["a", "b"]}));
    }

    #[test]
    fn a_string_parameter_stays_a_string_even_when_it_looks_like_a_number() {
        let b = "\n<function=get_weather>\n<parameter=city>\n12345\n</parameter>\n</function>\n";
        let a: Value = serde_json::from_str(&parse_call(b, &schemas()).unwrap().arguments).unwrap();
        assert_eq!(a["city"], json!("12345"));
        // an integer parameter that is not an integer is kept as text rather than coerced
        let b = "\n<function=get_weather>\n<parameter=days>\nthree\n</parameter>\n</function>\n";
        assert_eq!(serde_json::from_str::<Value>(&parse_call(b, &schemas()).unwrap().arguments).unwrap()["days"], json!("three"));
    }

    #[test]
    fn multiline_values_keep_their_inner_newlines() {
        let b = "\n<function=f>\n<parameter=code>\nline one\nline two\n</parameter>\n</function>\n";
        let c = parse_call(b, &ToolSchemas::default()).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&c.arguments).unwrap()["code"], json!("line one\nline two"));
    }

    #[test]
    fn splits_text_and_calls_however_the_stream_is_chunked() {
        let full = format!("Let me check.\n\n{CALL}\n\n{CALL}");
        for step in [1usize, 2, 3, 5, 7, 16, 1000] {
            let mut sp = ToolSplitter::new(schemas());
            let (mut text, mut calls) = (String::new(), Vec::new());
            let chars: Vec<char> = full.chars().collect();
            for ch in chars.chunks(step) {
                let (t, c) = sp.push(&ch.iter().collect::<String>());
                text.push_str(&t);
                calls.extend(c);
            }
            let (t, c) = sp.finish();
            text.push_str(&t);
            calls.extend(c);
            assert_eq!(text, "Let me check.", "step {step}");
            assert_eq!(calls.len(), 2, "step {step}");
            assert_eq!(calls[0], calls[1]);
        }
    }

    /// Feed `full` in `step`-char pieces then finish; (visible text, calls, closed after the last push).
    fn run_split(mut sp: ToolSplitter, full: &str, step: usize) -> (String, Vec<ToolCall>, bool) {
        let (mut text, mut calls) = (String::new(), Vec::new());
        let chars: Vec<char> = full.chars().collect();
        for ch in chars.chunks(step) {
            let (t, c) = sp.push(&ch.iter().collect::<String>());
            text.push_str(&t);
            calls.extend(c);
        }
        let closed = sp.is_closed();
        let (t, c) = sp.finish();
        text.push_str(&t);
        calls.extend(c);
        (text, calls, closed)
    }

    #[test]
    fn at_most_one_call_keeps_the_first_call_and_closes_however_the_stream_is_chunked() {
        let second = CALL.replace("Paris", "Lyon");
        let full = format!("Let me check.\n\n{CALL}\n\nand also\n\n{second}\n\ndone");
        for step in [1usize, 2, 3, 5, 7, 16, 1000] {
            // uncapped: what the server returns today (both calls, the text between them, the tail)
            let (text, calls, closed) = run_split(ToolSplitter::new(schemas()), &full, step);
            assert_eq!(text, "Let me check.\n\nand also\n\ndone", "step {step}");
            assert_eq!(calls.len(), 2, "step {step}");
            assert!(!closed, "step {step}");
            // capped: the text before the first call and the first call, byte for byte the same; nothing after it
            let (one_text, one_calls, one_closed) = run_split(ToolSplitter::new(schemas()).at_most_one_call(), &full, step);
            assert_eq!(one_text, "Let me check.", "step {step}");
            assert_eq!(one_calls, calls[..1], "step {step}");
            assert!(one_closed, "step {step}: the server ends the reply on is_closed");
        }
    }

    #[test]
    fn at_most_one_call_counts_only_parsed_calls() {
        // an unparseable block stays visible text and does not use up the one call
        let full = format!("<tool_call>\nnot a function\n</tool_call> then {CALL} after");
        let (text, calls, closed) = run_split(ToolSplitter::new(schemas()).at_most_one_call(), &full, 4);
        assert!(text.contains("not a function") && !text.contains("after"), "{text:?}");
        assert_eq!(calls.len(), 1);
        assert!(closed);
        // no call at all: the splitter never closes and the text is unchanged
        let (text, calls, closed) = run_split(ToolSplitter::new(schemas()).at_most_one_call(), "just text", 3);
        assert_eq!((text.as_str(), calls.len(), closed), ("just text", 0, false));
    }

    #[test]
    fn at_most_one_call_closes_a_dsml_reply_after_its_first_invoke() {
        let invoke = |city: &str| {
            format!("<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">{city}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n")
        };
        let full = format!("Checking.\n\n<｜DSML｜ calls>\n{}{}</｜DSML｜ calls>", invoke("Paris"), invoke("Lyon"));
        for step in [1usize, 3, 1000] {
            let (_, calls, _) = run_split(ToolSplitter::with_syntax(schemas(), DSML_TOOL_SYNTAX), &full, step);
            assert_eq!(calls.len(), 2, "step {step}");
            let sp = ToolSplitter::with_syntax(schemas(), DSML_TOOL_SYNTAX).at_most_one_call();
            let (text, one, closed) = run_split(sp, &full, step);
            assert_eq!(one, calls[..1], "step {step}");
            assert_eq!(serde_json::from_str::<Value>(&one[0].arguments).unwrap(), json!({"city": "Paris"}));
            assert!(closed && !text.contains("Lyon"), "step {step}: {text:?}");
        }
    }

    #[test]
    fn text_that_only_resembles_a_marker_is_not_lost() {
        let mut sp = ToolSplitter::new(schemas());
        let (t, c) = sp.push("a <tool b <tool_c");
        let (t2, c2) = sp.finish();
        assert_eq!(format!("{t}{t2}"), "a <tool b <tool_c");
        assert!(c.is_empty() && c2.is_empty());
    }

    #[test]
    fn an_unterminated_or_nameless_call_stays_visible() {
        let mut sp = ToolSplitter::new(schemas());
        let (t, c) = sp.push("hi <tool_call>\n<function=get_weather>\n<parameter=city>\nPar");
        assert_eq!((t.as_str(), c.len()), ("hi", 0));
        let (t, c) = sp.finish();
        assert!(t.starts_with("<tool_call>") && t.contains("Par") && c.is_empty());
        let mut sp = ToolSplitter::new(schemas());
        let (t, c) = sp.push("<tool_call>\nnot a function\n</tool_call>");
        assert!(t.contains("not a function") && c.is_empty());
    }

    #[test]
    fn schemas_need_tools_and_respect_tool_choice_none() {
        assert!(ToolSchemas::from_request(&json!({})).is_none());
        assert!(ToolSchemas::from_request(&json!({"tools": []})).is_none());
        let t = json!([{"type": "function", "function": {"name": "f", "parameters": {"properties": {}}}}]);
        assert!(ToolSchemas::from_request(&json!({"tools": t, "tool_choice": "none"})).is_none());
        assert!(ToolSchemas::from_request(&json!({"tools": t, "tool_choice": "auto"})).is_some());
    }

    #[test]
    fn history_arguments_become_objects_for_the_template() {
        let mut m = json!([{"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]}]);
        normalize_messages(&mut m).unwrap();
        assert_eq!(m[1]["tool_calls"][0]["function"]["arguments"], json!({"a": 1}));
        assert_eq!(m[1]["content"], json!(""));
        let mut bad = json!([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "not json"}}]}]);
        assert!(normalize_messages(&mut bad).unwrap_err().contains("messages[0].tool_calls[0]"));
    }

    #[test]
    fn minicpm5_prose_with_function_and_apostrophe_does_not_hold_back_stream() {
        for prose in [
            "Note: <function don't forget the closing tag> and keep streaming.",
            "Try <function 'x'> then more prose without stalling.",
            &format!("Spaces: <function{}still prose.", " ".repeat(MAX_MINICPM5_OPEN_HOLDBACK + 8)),
        ] {
            for step in [1usize, 3, 11, prose.len()] {
                let mut sp = ToolSplitter::with_syntax(schemas(), MINICPM5_TOOL_SYNTAX);
                let mut emitted = String::new();
                let mut calls = Vec::new();
                for piece in prose.as_bytes().chunks(step) {
                    let (t, c) = sp.push(std::str::from_utf8(piece).unwrap());
                    emitted.push_str(&t);
                    calls.extend(c);
                }
                // All prose must already have streamed out before finish() is called.
                assert_eq!(emitted, prose, "step {step}: held back stream for {prose:?}");
                assert!(calls.is_empty(), "step {step}");
                let (tail, more) = sp.finish();
                assert!(tail.is_empty() && more.is_empty(), "step {step}: unexpected tail {tail:?}");
            }
        }
    }

    #[test]
    fn minicpm5_unclosed_cdata_holdback_is_bounded() {
        let default_sp = ToolSplitter::with_syntax(schemas(), MINICPM5_TOOL_SYNTAX);
        assert!(default_sp.cdata_holdback >= 16 * 1024 * 1024, "default CDATA holdback must allow multi-MiB values");
        const TEST_LIMIT: usize = 4096;
        let filler = "a".repeat(TEST_LIMIT + 32);

        // Case 1: unclosed CDATA inside a call that does have `</function>` followed by prose.
        let mut sp = ToolSplitter::with_syntax(schemas(), MINICPM5_TOOL_SYNTAX).with_cdata_holdback(TEST_LIMIT);
        let (t1, c1) = sp.push(r#"<function name="get_weather"><param name="city"><![CDATA[Paris</param></function>"#);
        assert!(t1.is_empty() && c1.is_empty(), "held while under CDATA holdback limit");
        let (t2, c2) = sp.push(&format!("{filler} tail prose."));
        assert_eq!(c2.len(), 1, "closing tag is recognized once unclosed CDATA exceeds bound");
        assert!(t2.ends_with(" tail prose."), "following prose streamed before finish(): {t2:?}");
        let (tail, more) = sp.finish();
        assert!(tail.is_empty() && more.is_empty(), "unexpected tail {tail:?}");

        // Case 2: unclosed CDATA with no `</function>` flushes once the bound is crossed, and a later valid call still parses.
        let mut sp = ToolSplitter::with_syntax(schemas(), MINICPM5_TOOL_SYNTAX).with_cdata_holdback(TEST_LIMIT);
        let (t1, c1) = sp.push(r#"<function name="get_weather"><param name="city"><![CDATA[unclosed "#);
        assert!(t1.is_empty() && c1.is_empty());
        let (t2, c2) = sp.push(&format!("{filler} after. "));
        assert!(t2.starts_with(r#"<function name="get_weather">"#), "malformed prefix flushed: {t2:?}");
        assert!(t2.ends_with(" after."), "stream resumed before finish(): {t2:?}");
        assert!(c2.is_empty());
        let (t3, c3) = sp.push(r#"<function name="get_weather"><param name="city">Lyon</param></function> done."#);
        assert_eq!(t3.trim(), "done.");
        assert_eq!(c3.len(), 1, "subsequent valid call still parsed after abandoning unclosed CDATA");
        assert_eq!(serde_json::from_str::<Value>(&c3[0].arguments).unwrap()["city"], json!("Lyon"));
        let (tail, more) = sp.finish();
        assert!(tail.is_empty() && more.is_empty(), "unexpected tail {tail:?}");
    }

    #[test]
    fn minicpm5_streams_200kib_cdata_call_in_small_chunks() {
        let write_schemas = ToolSchemas::from_request(&json!({
            "tools": [{"type": "function", "function": {"name": "write_file", "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}}
            }}}]
        }))
        .unwrap();

        // Build a ~200 KiB file body containing tags, brackets, and UTF-8 that must remain literal inside CDATA.
        let line = "fn sample() { let s = \"</param></function>] ]] café\"; }\n";
        let repeats = (200 * 1024) / line.len() + 1;
        let payload = line.repeat(repeats);
        assert!(payload.len() >= 200 * 1024, "payload should be at least 200 KiB: {}", payload.len());

        let full = format!(
            "Writing the file.\n\n<function name=\"write_file\"><param name=\"path\">src/big.rs</param><param name=\"content\"><![CDATA[{payload}]]></param></function>"
        );

        for chunk_chars in [64usize, 137, 256] {
            let mut sp = ToolSplitter::with_syntax(write_schemas.clone(), MINICPM5_TOOL_SYNTAX);
            let mut emitted = String::new();
            let mut calls = Vec::new();
            let mut max_cursor = 0usize;
            let chars: Vec<char> = full.chars().collect();
            for ch in chars.chunks(chunk_chars) {
                let piece: String = ch.iter().collect();
                let (t, c) = sp.push(&piece);
                emitted.push_str(&t);
                calls.extend(c);
                if sp.in_call {
                    // Cursor must stay within the max delimiter holdback of the buffer end so pushes do not rescan from 0.
                    assert!(
                        sp.buf.len().saturating_sub(sp.cdata_scan.cursor) <= MINICPM5_CLOSE.len(),
                        "chunk {chunk_chars}: cursor {} lagged behind buf len {}",
                        sp.cdata_scan.cursor,
                        sp.buf.len()
                    );
                    max_cursor = max_cursor.max(sp.cdata_scan.cursor);
                }
            }
            let (tail, more) = sp.finish();
            emitted.push_str(&tail);
            calls.extend(more);

            assert!(
                max_cursor >= payload.len().saturating_sub(chunk_chars * 4),
                "chunk {chunk_chars}: cursor never advanced through CDATA ({max_cursor})"
            );
            assert_eq!(emitted, "Writing the file.", "chunk {chunk_chars}");
            assert_eq!(calls.len(), 1, "chunk {chunk_chars}: expected exactly one tool call");
            assert_eq!(calls[0].name, "write_file", "chunk {chunk_chars}");
            let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
            assert_eq!(args["path"], json!("src/big.rs"), "chunk {chunk_chars}");
            assert_eq!(args["content"].as_str(), Some(payload.as_str()), "chunk {chunk_chars}: content mismatch");
        }
    }

    #[test]
    fn minicpm5_incremental_cdata_scanner_handles_split_delimiters() {
        let raw =
            r#"<function name="get_weather"><param name="city"><![CDATA[a]b]]c</function>]]]]><![CDATA[>d]]></param></function>"#;
        for step in [1usize, 2, 3, 4, 5, 7, 9, 11, raw.len()] {
            let (text, calls, _) = run_split(ToolSplitter::with_syntax(schemas(), MINICPM5_TOOL_SYNTAX), raw, step);
            assert!(text.is_empty(), "step {step}: unexpected text {text:?}");
            assert_eq!(calls.len(), 1, "step {step}");
            let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
            assert_eq!(args["city"], json!("a]b]]c</function>]]>d"), "step {step}");
        }
    }
}
