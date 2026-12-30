//! Reads one value written the way Python prints it: `['a', "b's"]`, `{'k': True, 'n': None}`. A model trained on Python traces may write a
//! tool argument so (MiniCPM5 does for every list), and JSON does not read single quotes, `True`, `False` or `None`.
//!
//! A literal is read whole or not at all: an unclosed bracket or an expression is no value, never half of one.

use serde_json::{Map, Value};

/// Lists and objects may nest this deep, as in `serde_json`: text from a model does not decide how much stack is used.
const MAX_DEPTH: usize = 128;

/// The value `text` spells as a Python literal of strings, numbers, `True`, `False`, `None`, lists and dictionaries with string keys.
/// `None` for anything else.
pub fn parse(text: &str) -> Option<Value> {
    let (value, after) = begin(text)?;
    after.trim_start().is_empty().then_some(value)
}

/// The literal `text` begins with, after any white space, and what follows it.
pub fn begin(text: &str) -> Option<(Value, &str)> {
    let mut p = Reader { rest: text };
    let value = p.value(MAX_DEPTH)?;
    Some((value, p.rest))
}

struct Reader<'a> {
    rest: &'a str,
}

impl Reader<'_> {
    /// The next character that is not white space, left where it is.
    fn peek(&mut self) -> Option<char> {
        self.rest = self.rest.trim_start();
        self.rest.chars().next()
    }

    fn eat(&mut self, c: char) -> bool {
        let found = self.peek() == Some(c);
        if found {
            self.rest = &self.rest[c.len_utf8()..];
        }
        found
    }

    fn value(&mut self, depth: usize) -> Option<Value> {
        let deeper = depth.checked_sub(1)?;
        match self.peek()? {
            '\'' | '"' => self.string().map(Value::String),
            '[' => {
                self.eat('[');
                let mut items = Vec::new();
                while !self.eat(']') {
                    items.push(self.value(deeper)?);
                    if !self.eat(',') && self.peek()? != ']' {
                        return None;
                    }
                }
                Some(Value::Array(items))
            }
            '{' => {
                self.eat('{');
                let mut fields = Map::new();
                while !self.eat('}') {
                    if !matches!(self.peek()?, '\'' | '"') {
                        return None;
                    }
                    let key = self.string()?;
                    if !self.eat(':') {
                        return None;
                    }
                    fields.insert(key, self.value(deeper)?);
                    if !self.eat(',') && self.peek()? != '}' {
                        return None;
                    }
                }
                Some(Value::Object(fields))
            }
            _ => {
                let end = self.rest.find(|c: char| c.is_whitespace() || ",:[]{}'\"".contains(c)).unwrap_or(self.rest.len());
                let (word, rest) = self.rest.split_at(end);
                self.rest = rest;
                match word {
                    "True" | "true" => Some(Value::Bool(true)),
                    "False" | "false" => Some(Value::Bool(false)),
                    "None" | "null" => Some(Value::Null),
                    _ => serde_json::from_str(word).ok().filter(Value::is_number),
                }
            }
        }
    }

    /// A string in either quote, with Python's escapes. One it cannot be sure of (`\N{...}`, an octal code, a broken `\x`) refuses the value.
    fn string(&mut self) -> Option<String> {
        let quote = self.peek()?;
        let mut chars = self.rest[quote.len_utf8()..].chars();
        let mut out = String::new();
        loop {
            match chars.next()? {
                c if c == quote => break,
                '\\' => match chars.next()? {
                    c @ ('\\' | '\'' | '"') => out.push(c),
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    'b' => out.push('\u{8}'),
                    'f' => out.push('\u{c}'),
                    c @ ('x' | 'u' | 'U') => {
                        let digits = match c {
                            'x' => 2,
                            'u' => 4,
                            _ => 8,
                        };
                        let code = (0..digits).try_fold(0u32, |n, _| Some(n << 4 | chars.next()?.to_digit(16)?))?;
                        out.push(char::from_u32(code)?);
                    }
                    '\n' | 'a' | 'v' | 'N' | '0'..='7' => return None,
                    c => out.extend(['\\', c]), // Python keeps an unknown escape as it is written
                },
                c => out.push(c),
            }
        }
        self.rest = chars.as_str();
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_what_python_prints() {
        for (text, want) in [
            ("['driver', 'passenger', 'rear_left', 'rear_right']", json!(["driver", "passenger", "rear_left", "rear_right"])),
            (r#"["it's", 'say "hi"', 'it\'s']"#, json!(["it's", "say \"hi\"", "it's"])),
            (
                "{'a': 1, 'b': [True, False, None, -2.5, 1e3], 'c': {'d': 'e'}}",
                json!({"a": 1, "b": [true, false, null, -2.5, 1000.0], "c": {"d": "e"}}),
            ),
            ("  [ 'a' , 'b' , ]\n", json!(["a", "b"])),
            ("[]", json!([])),
            ("{}", json!({})),
            ("None", json!(null)),
            ("True", json!(true)),
            ("'x'", json!("x")),
            (r"['a\nb\t\\', '\x41\u00e9\U0001f600', 'C:\dir']", json!(["a\nb\t\\", "Aé😀", "C:\\dir"])),
            ("[\"a\", 'b', true, null]", json!(["a", "b", true, null])),
            ("['é', '日本']", json!(["é", "日本"])),
        ] {
            assert_eq!(parse(text), Some(want), "{text}");
        }
    }

    #[test]
    fn json_reads_the_same_here() {
        for v in [json!([1, 2.5, "x", null, true]), json!({"k": ["v", {"n": -3}], "e": ""}), json!([[[]], {}])] {
            assert_eq!(parse(&v.to_string()), Some(v.clone()), "{v}");
            assert_eq!(parse(&format!("{v:#}")), Some(v));
        }
    }

    #[test]
    fn half_a_literal_is_no_value() {
        for text in [
            "",
            " ",
            "[",
            "['a'",
            "['a',",
            "['a' 'b']",
            "['a']]",
            "['a'] x",
            "['it's']",
            "[,]",
            "['a',,]",
            "{'a'}",
            "{'a': }",
            "{1: 2}",
            "{'a' 1}",
            "'a",
            "word",
            "driver, passenger",
            "[driver]",
            "1 2",
            "+1",
            "0x10",
            "1_000",
            "nan",
            "f('a')",
            "('a', 'b')",
            r"'\x4'",
            r"'\ud800'",
            r"'\N{DASH}'",
            r"'\101'",
            "'a\\",
        ] {
            assert_eq!(parse(text), None, "{text:?}");
        }
    }

    #[test]
    fn what_follows_a_literal_is_handed_back() {
        assert_eq!(begin(" {'a': [1]}\n</x>"), Some((json!({"a": [1]}), "\n</x>")));
        assert_eq!(begin("['a'] 'b'"), Some((json!(["a"]), " 'b'")));
        assert_eq!(begin("{'a': [1}"), None);
    }

    #[test]
    fn depth_is_bounded() {
        let nested = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        assert!(parse(&nested(MAX_DEPTH)).is_some());
        assert_eq!(parse(&nested(MAX_DEPTH + 1)), None);
        assert_eq!(parse(&"[".repeat(1_000_000)), None);
        assert_eq!(parse(&"{'a':".repeat(1_000_000)), None);
    }
}
