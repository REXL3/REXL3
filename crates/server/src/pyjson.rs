//! JSON text as Python's `json` module reads and writes it, for chat formats whose reference renders JSON into the prompt with
//! `json.loads` and `json.dumps(..., ensure_ascii=False)` (`formats::mistral`: tool definitions, tool-call arguments, the model
//! settings). The prompt's token ids depend on every byte of that text, so the writer follows Python where `serde_json` differs:
//!
//! * separators are `", "` and `": "`;
//! * a float is written as Python's `repr` does (`1e16` is `1e+16`, `1e3` is `1000.0`, `1e-5` is `1e-05`), and `NaN`, `Infinity`
//!   and `-Infinity` are read and written;
//! * an integer keeps every digit (Python's are unbounded), and `-0` is the integer `0`;
//! * a string is written with only `"`, `\` and the control characters below U+0020 escaped;
//! * a repeated key keeps its first position and its last value.
//!
//! [`loads`] reads a JSON text handed over as a string (a tool call's `arguments`). [`from_value`] takes what the request body's own
//! parser already read; two inputs it can no longer tell apart from Python's reading are named there.

use serde_json::Value;
use std::collections::hash_map::{Entry, HashMap};

/// A JSON value as Python holds it.
#[derive(Clone, Debug, PartialEq)]
pub enum PyJson {
    Null,
    Bool(bool),
    /// Decimal digits with an optional leading `-`, as Python's `int` prints them.
    Int(String),
    Float(f64),
    Str(String),
    List(Vec<PyJson>),
    /// Keys in first-insertion order.
    Dict(Vec<(String, PyJson)>),
}

/// Why a text was not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadError {
    /// Not JSON as Python reads it (`json.JSONDecodeError`), or an integer over Python's 4,300-digit limit (`ValueError`). The reference
    /// keeps such a text as a plain string.
    Invalid,
    /// Nested deeper than [`MAX_DEPTH`]. Python stops at its recursion limit, which is not a fixed depth, so a text this deep has no
    /// single reference rendering: the caller refuses it.
    TooDeep,
}

/// The deepest nesting [`loads`] reads. Python's own limit is higher and varies with the call stack; this bound is below it.
pub const MAX_DEPTH: usize = 200;

/// Python's limit on the digits of an integer literal (`sys.get_int_max_str_digits()`).
const INT_MAX_DIGITS: usize = 4300;

/// `json.loads(text)`.
pub fn loads(text: &str) -> Result<PyJson, LoadError> {
    let mut p = Parser { s: text.as_bytes(), i: 0 };
    p.space();
    let v = p.value(0)?;
    p.space();
    if p.i != p.s.len() {
        return Err(LoadError::Invalid);
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.s.get(self.i) {
            self.i += 1;
        }
    }

    fn lit(&mut self, word: &str) -> bool {
        if self.s[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            return true;
        }
        false
    }

    fn value(&mut self, depth: usize) -> Result<PyJson, LoadError> {
        match self.s.get(self.i) {
            Some(b'"') => {
                self.i += 1;
                Ok(PyJson::Str(self.string()?))
            }
            Some(b'{') => {
                if depth >= MAX_DEPTH {
                    return Err(LoadError::TooDeep);
                }
                self.i += 1;
                self.space();
                let mut items: Vec<(String, PyJson)> = Vec::new();
                // where each key stands in `items`: a repeated key is found without reading the items again (an object of many keys
                // would otherwise cost the square of their number)
                let mut place: HashMap<String, usize> = HashMap::new();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(PyJson::Dict(items));
                }
                loop {
                    if self.s.get(self.i) != Some(&b'"') {
                        return Err(LoadError::Invalid);
                    }
                    self.i += 1;
                    let key = self.string()?;
                    self.space();
                    if self.s.get(self.i) != Some(&b':') {
                        return Err(LoadError::Invalid);
                    }
                    self.i += 1;
                    self.space();
                    let v = self.value(depth + 1)?;
                    match place.entry(key) {
                        Entry::Occupied(at) => items[*at.get()].1 = v,
                        Entry::Vacant(free) => {
                            items.push((free.key().clone(), v));
                            free.insert(items.len() - 1);
                        }
                    }
                    self.space();
                    match self.s.get(self.i) {
                        Some(b',') => {
                            self.i += 1;
                            self.space();
                        }
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(PyJson::Dict(items));
                        }
                        _ => return Err(LoadError::Invalid),
                    }
                }
            }
            Some(b'[') => {
                if depth >= MAX_DEPTH {
                    return Err(LoadError::TooDeep);
                }
                self.i += 1;
                self.space();
                let mut items = Vec::new();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(PyJson::List(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    self.space();
                    match self.s.get(self.i) {
                        Some(b',') => {
                            self.i += 1;
                            self.space();
                        }
                        Some(b']') => {
                            self.i += 1;
                            return Ok(PyJson::List(items));
                        }
                        _ => return Err(LoadError::Invalid),
                    }
                }
            }
            Some(b'n') if self.lit("null") => Ok(PyJson::Null),
            Some(b't') if self.lit("true") => Ok(PyJson::Bool(true)),
            Some(b'f') if self.lit("false") => Ok(PyJson::Bool(false)),
            Some(b'N') if self.lit("NaN") => Ok(PyJson::Float(f64::NAN)),
            Some(b'I') if self.lit("Infinity") => Ok(PyJson::Float(f64::INFINITY)),
            Some(b'-') if self.s[self.i..].starts_with(b"-Infinity") => {
                self.i += 9;
                Ok(PyJson::Float(f64::NEG_INFINITY))
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(LoadError::Invalid),
        }
    }

    /// A number: `-?(0|[1-9][0-9]*)` and, for a float, a fraction and/or an exponent. What follows a complete number is left for the
    /// caller (`1.` is the integer 1 followed by text that is not JSON).
    fn number(&mut self) -> Result<PyJson, LoadError> {
        let start = self.i;
        if self.s.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        match self.s.get(self.i) {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                while let Some(b'0'..=b'9') = self.s.get(self.i) {
                    self.i += 1;
                }
            }
            _ => return Err(LoadError::Invalid),
        }
        let int_end = self.i;
        let mut float = false;
        if self.s.get(self.i) == Some(&b'.') && matches!(self.s.get(self.i + 1), Some(b'0'..=b'9')) {
            self.i += 2;
            while let Some(b'0'..=b'9') = self.s.get(self.i) {
                self.i += 1;
            }
            float = true;
        }
        if let Some(b'e' | b'E') = self.s.get(self.i) {
            let mut j = self.i + 1;
            if let Some(b'+' | b'-') = self.s.get(j) {
                j += 1;
            }
            if let Some(b'0'..=b'9') = self.s.get(j) {
                while let Some(b'0'..=b'9') = self.s.get(j) {
                    j += 1;
                }
                self.i = j;
                float = true;
            }
        }
        let text = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| LoadError::Invalid)?;
        if float {
            return text.parse::<f64>().map(PyJson::Float).map_err(|_| LoadError::Invalid);
        }
        let digits = &text[text.starts_with('-') as usize..int_end - start];
        if digits.len() > INT_MAX_DIGITS {
            return Err(LoadError::Invalid);
        }
        // `int("-0")` is 0
        Ok(PyJson::Int(if digits == "0" { "0".to_string() } else { text.to_string() }))
    }

    fn hex4(&mut self) -> Result<u32, LoadError> {
        let h = self.s.get(self.i..self.i + 4).ok_or(LoadError::Invalid)?;
        let mut v = 0u32;
        for &b in h {
            v = v * 16 + (b as char).to_digit(16).ok_or(LoadError::Invalid)?;
        }
        self.i += 4;
        Ok(v)
    }

    /// A string, after its opening quote. A control character below U+0020 is refused (Python's strict mode). An escaped surrogate
    /// pair is one character; a lone surrogate, which a Python string can hold and the tokenizer then encodes as U+FFFD, is read as
    /// U+FFFD here.
    fn string(&mut self) -> Result<String, LoadError> {
        let mut out = String::new();
        loop {
            let start = self.i;
            while let Some(&b) = self.s.get(self.i) {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.i += 1;
            }
            // the input is a `&str` and the run ends at an ASCII byte, so it is whole characters
            out.push_str(std::str::from_utf8(&self.s[start..self.i]).map_err(|_| LoadError::Invalid)?);
            match self.s.get(self.i) {
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    let c = *self.s.get(self.i).ok_or(LoadError::Invalid)?;
                    self.i += 1;
                    match c {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            if (0xD800..0xDC00).contains(&hi) && self.s[self.i..].starts_with(b"\\u") {
                                let save = self.i;
                                self.i += 2;
                                match self.hex4() {
                                    Ok(lo) if (0xDC00..0xE000).contains(&lo) => {
                                        let c = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                                        out.push(char::from_u32(c).ok_or(LoadError::Invalid)?);
                                        continue;
                                    }
                                    // not a low surrogate: the high one stands alone and the next escape is read on its own
                                    _ => self.i = save,
                                }
                            }
                            out.push(char::from_u32(hi).unwrap_or('\u{FFFD}'));
                        }
                        _ => return Err(LoadError::Invalid),
                    }
                }
                _ => return Err(LoadError::Invalid),
            }
        }
    }
}

/// What the request body's parser read, as Python would hold it.
///
/// Two inputs are not Python's reading, because `serde_json` has already turned them into a float: an integer literal outside 64 bits
/// (Python keeps every digit; here it is the nearest float) and the integer literal `-0` (Python: `0`; here `-0.0`). Neither occurs in
/// a JSON text handed over as a string, which [`loads`] reads itself.
pub fn from_value(v: &Value) -> PyJson {
    match v {
        Value::Null => PyJson::Null,
        Value::Bool(b) => PyJson::Bool(*b),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                PyJson::Int(u.to_string())
            } else if let Some(i) = n.as_i64() {
                PyJson::Int(i.to_string())
            } else {
                PyJson::Float(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        Value::String(s) => PyJson::Str(s.clone()),
        Value::Array(a) => PyJson::List(a.iter().map(from_value).collect()),
        Value::Object(o) => PyJson::Dict(o.iter().map(|(k, v)| (k.clone(), from_value(v))).collect()),
    }
}

/// `json.dumps(value, ensure_ascii=False)`.
pub fn dumps(v: &PyJson) -> String {
    let mut out = String::new();
    write(v, &mut out);
    out
}

/// `json.dumps(value, ensure_ascii=False)` of a value the request body's parser read ([`from_value`]).
pub fn dumps_value(v: &Value) -> String {
    dumps(&from_value(v))
}

pub fn write(v: &PyJson, out: &mut String) {
    match v {
        PyJson::Null => out.push_str("null"),
        PyJson::Bool(true) => out.push_str("true"),
        PyJson::Bool(false) => out.push_str("false"),
        PyJson::Int(digits) => out.push_str(digits),
        PyJson::Float(f) => out.push_str(&float_repr(*f)),
        PyJson::Str(s) => write_str(s, out),
        PyJson::List(items) => {
            out.push('[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write(x, out);
            }
            out.push(']');
        }
        PyJson::Dict(items) => {
            out.push('{');
            for (i, (k, x)) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_str(k, out);
                out.push_str(": ");
                write(x, out);
            }
            out.push('}');
        }
    }
}

/// A string literal with `ensure_ascii=False`: only `"`, `\` and the characters below U+0020 are escaped.
pub fn write_str(s: &str, out: &mut String) {
    out.reserve(s.len() + 2);
    out.push('"');
    let mut start = 0;
    let mut escape = |offset: usize, bytes: &[u8]| {
        for (i, &b) in bytes.iter().enumerate() {
            let prefix = match b {
                b'"' => "\\\"",
                b'\\' => "\\\\",
                b'\n' => "\\n",
                b'\r' => "\\r",
                b'\t' => "\\t",
                8 => "\\b",
                12 => "\\f",
                0..=0x1f => "\\u",
                _ => continue,
            };
            // A block can split a character, but an escape is always a single ASCII byte.
            let end = offset + i;
            if start < end {
                out.push_str(&s[start..end]);
            }
            start = end + 1;
            out.push_str(prefix);
            if prefix == "\\u" {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.push_str("00");
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 15) as usize] as char);
            }
        }
    };

    // A fixed-size, non-short-circuiting scan can vectorize. Leave plain runs spanning blocks intact until the next escape.
    const BLOCK: usize = 64;
    let (blocks, tail) = s.as_bytes().as_chunks::<BLOCK>();
    for (i, block) in blocks.iter().enumerate() {
        if block.iter().fold(false, |seen, &b| seen | (b < 0x20) | (b == b'"') | (b == b'\\')) {
            escape(i * BLOCK, block);
        }
    }
    escape(blocks.len() * BLOCK, tail);
    out.push_str(&s[start..]);
    out.push('"');
}

/// Python's `repr` of a float as `json.dumps` writes it: the shortest digits that read back to the same value, in positional
/// notation when the decimal point falls within 16 digits to the left of the last digit or 4 zeros to the right of the point, else
/// with an exponent of at least two digits.
pub fn float_repr(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    // Rust's `{:e}` is the shortest round-trip digits as `d[.ddd]e<exp>`
    let sci = format!("{:e}", f.abs());
    let (mantissa, exp) = sci.split_once('e').expect("an exponent");
    let exp: i32 = exp.parse().expect("an integer exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    // the value is 0.DIGITS x 10^point
    let point = exp + 1;
    let mut out = String::new();
    if f.is_sign_negative() {
        out.push('-');
    }
    if point > 16 || point < -3 {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", exp.abs()));
    } else if point <= 0 {
        out.push_str("0.");
        out.push_str(&"0".repeat((-point) as usize));
        out.push_str(&digits);
    } else if point as usize >= digits.len() {
        out.push_str(&digits);
        out.push_str(&"0".repeat(point as usize - digits.len()));
        out.push_str(".0");
    } else {
        out.push_str(&digits[..point as usize]);
        out.push('.');
        out.push_str(&digits[point as usize..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round(text: &str) -> String {
        dumps(&loads(text).unwrap())
    }

    #[test]
    fn floats_print_as_python_repr() {
        for (f, want) in [
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (9999999999999998.0, "9999999999999998.0"),
            (1.2345678901234568e17, "1.2345678901234568e+17"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (1e-7, "1e-07"),
            (-0.0, "-0.0"),
            (0.0, "0.0"),
            (1e5, "100000.0"),
            (1.0, "1.0"),
            (7.5, "7.5"),
            (0.1, "0.1"),
            (123.456, "123.456"),
            (1e20, "1e+20"),
            (1e100, "1e+100"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (2.5e-5, "2.5e-05"),
            (0.00012345, "0.00012345"),
        ] {
            assert_eq!(float_repr(f), want);
        }
        assert_eq!(float_repr(f64::NAN), "NaN");
        assert_eq!(float_repr(f64::NEG_INFINITY), "-Infinity");
    }

    #[test]
    fn a_text_is_written_back_with_python_separators_and_numbers() {
        assert_eq!(
            round(r#"{"a":1e16,"b":1e-7,"c":-0.0,"d":1E5,"e":0.1e1,"f":100000000000000000000.0}"#),
            r#"{"a": 1e+16, "b": 1e-07, "c": -0.0, "d": 100000.0, "e": 1.0, "f": 1e+20}"#
        );
        assert_eq!(round(r#"{"k":1,"a":0,"k":2}"#), r#"{"k": 2, "a": 0}"#);
        assert_eq!(round(r#"{"n":NaN,"i":Infinity,"j":-Infinity}"#), r#"{"n": NaN, "i": Infinity, "j": -Infinity}"#);
        assert_eq!(round("[1,2]"), "[1, 2]");
        assert_eq!(round("  {\"a\" :1}  "), r#"{"a": 1}"#);
        assert_eq!(round("3"), "3");
        assert_eq!(round("-0"), "0");
        assert_eq!(round("-0.0"), "-0.0");
        assert_eq!(round("123456789012345678901234567890"), "123456789012345678901234567890");
        assert_eq!(round("1e999"), "Infinity");
        assert_eq!(round("[]"), "[]");
        assert_eq!(round("{ }"), "{}");
        assert_eq!(round("[true,false,null]"), "[true, false, null]");
    }

    #[test]
    fn strings_keep_everything_but_quotes_backslashes_and_control_characters() {
        assert_eq!(round(r#"{"s":"\ud83d\ude00 \u0000 \u007f \/ \t"}"#), "{\"s\": \"😀 \\u0000 \u{7f} / \\t\"}");
        assert_eq!(round(r#""\u00e9\n\"q\" </s> \u2028 \b\f\r\u001f""#), "\"é\\n\\\"q\\\" </s> \u{2028} \\b\\f\\r\\u001f\"");
        // a lone surrogate is U+FFFD (the tokenizer's reading of it)
        assert_eq!(round(r#""\ud83d x \ude00 \ud83d\u0041""#), "\"\u{FFFD} x \u{FFFD} \u{FFFD}A\"");
    }

    #[test]
    fn writing_across_byte_boundaries_keeps_utf8_and_appends_exact_escapes() {
        let controls: String = ('\0'..='\u{1f}').collect();
        let escaped = concat!(
            r"\u0000\u0001\u0002\u0003\u0004\u0005\u0006\u0007\b\t\n\u000b\f\r\u000e\u000f",
            r"\u0010\u0011\u0012\u0013\u0014\u0015\u0016\u0017\u0018\u0019\u001a\u001b\u001c\u001d\u001e\u001f"
        );
        for n in 0..=128 {
            let plain = "a".repeat(n);
            let mut out = String::from("prefix:");
            write_str("", &mut out);
            write_str(&format!("{plain}é日𝄞\"\\{controls}/\u{7f}\u{2028}{plain}"), &mut out);
            assert_eq!(out, format!("prefix:\"\"\"{plain}é日𝄞\\\"\\\\{escaped}/\u{7f}\u{2028}{plain}\""));
        }
    }

    #[test]
    fn an_isolated_escape_in_a_long_string_is_not_skipped() {
        let plain = "漢字".repeat(50);
        for c in '\0'..='\u{7f}' {
            let s = format!("{plain}{c}{plain}");
            let expected = serde_json::to_string(&s).unwrap();
            assert_eq!(dumps(&PyJson::Str(s)), expected);
        }
    }

    #[test]
    fn what_python_refuses_is_refused() {
        for bad in [
            "",
            " ",
            "{\"a\":1} trailing",
            "not json",
            "01",
            "1.",
            "1e",
            "-",
            "+1",
            ".5",
            "{'a':1}",
            "{\"a\":1,}",
            "[1,]",
            "\"a\nb\"",
            "\"\\x\"",
            "\"\\u12\"",
            "nul",
            "\u{feff}1",
            "{\"a\"}",
            "\"open",
            "infinity",
            "１",
        ] {
            assert_eq!(loads(bad), Err(LoadError::Invalid), "{bad:?}");
        }
        assert_eq!(loads(&("9".repeat(4300))).map(|_| ()), Ok(()));
        assert_eq!(loads(&("9".repeat(4301))), Err(LoadError::Invalid));
        assert_eq!(loads(&("[".repeat(MAX_DEPTH) + &"]".repeat(MAX_DEPTH))).map(|_| ()), Ok(()));
        assert_eq!(loads(&("[".repeat(MAX_DEPTH + 1) + &"]".repeat(MAX_DEPTH + 1))), Err(LoadError::TooDeep));
    }

    /// A repeated key keeps its first place and takes its last value, as Python's `dict` does, and an object of many keys is read in
    /// time linear in their number (400,000 keys each looked up among the ones before it would be 8e10 comparisons).
    #[test]
    fn many_keys_are_read_in_linear_time_and_a_repeated_key_keeps_its_place() {
        assert_eq!(dumps(&loads(r#"{"a":1,"b":2,"a":3,"c":4,"b":[5]}"#).unwrap()), r#"{"a": 3, "b": [5], "c": 4}"#);
        const N: usize = 400_000;
        let mut text = String::from("{");
        for round in 0..2 {
            for k in 0..N / 2 {
                text.push_str(&format!("\"k{k}\":{},", round * 10 + k % 7));
            }
        }
        text.push_str("\"last\":null}");
        let start = std::time::Instant::now();
        let PyJson::Dict(items) = loads(&text).unwrap() else { panic!("an object") };
        let took = start.elapsed();
        assert_eq!(items.len(), N / 2 + 1);
        assert!(items
            .iter()
            .take(N / 2)
            .enumerate()
            .all(|(k, (key, v))| *key == format!("k{k}") && *v == PyJson::Int((10 + k % 7).to_string())));
        assert_eq!(items[N / 2].0, "last");
        // generous: this takes well under a second; the scan it replaced took minutes
        assert!(took < std::time::Duration::from_secs(30), "{took:?}");
    }

    #[test]
    fn a_request_value_is_written_the_same_way() {
        let v: Value =
            serde_json::from_str(r#"{"b":{"type":"integer","maximum":1e3,"x":[1,2.5,"é\n"]},"a":null,"n":-7}"#).unwrap();
        assert_eq!(
            dumps_value(&v),
            "{\"b\": {\"type\": \"integer\", \"maximum\": 1000.0, \"x\": [1, 2.5, \"é\\n\"]}, \"a\": null, \"n\": -7}"
        );
    }
}
