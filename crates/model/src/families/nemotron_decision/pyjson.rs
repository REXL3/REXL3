//! `json.dumps(value, ensure_ascii=False)` as CPython writes it.
//!
//! The checkpoint's reference preparation serialises the request with Python's default separators (`", "` between items
//! and `": "` after a key), so the trained prompt holds those spaces. `serde_json::to_string` is the compact form and
//! would give the model a prompt it was not trained on; this module writes Python's bytes instead:
//!
//! - objects keep their key order (`serde_json` is built with `preserve_order` in this crate, as Python dicts keep
//!   insertion order);
//! - strings escape `"`, `\` and the C0 controls exactly as `json.encoder.py_encode_basestring` does (`\n`, `\r`, `\t`,
//!   `\b`, `\f`, `\u00XX` in lowercase hex) and leave every other character, non-ASCII included, as it is;
//! - integers are decimal; a float is `float.__repr__`: the shortest digits that round-trip, fixed notation while the
//!   decimal point sits in `-4 < point <= 16` and `d.ddde+XX` (a sign and at least two exponent digits) outside it.
//!
//! One documented difference: an integer literal beyond 64 bits is an exact `int` in Python and an `f64` in
//! `serde_json`, so it prints as a float here. NaN and infinities cannot occur: JSON has no spelling for them and the
//! reference refuses them (`allow_nan=False`).

use serde_json::Value;

/// Python's `json.dumps(value, ensure_ascii=False)`.
pub fn dumps(value: &Value) -> String {
    let mut out = String::new();
    write_value(value, &mut out);
    out
}

fn write_value(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else {
                out.push_str(&float_repr(n.as_f64().unwrap_or(0.0)));
            }
        }
        Value::String(s) => write_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_value(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_string(key, out);
                out.push_str(": ");
                write_value(item, out);
            }
            out.push('}');
        }
    }
}

/// A JSON string literal as `py_encode_basestring` writes it.
pub fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `float.__repr__` of a finite double.
pub fn float_repr(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // Rust's `{:e}` prints the shortest digits that round-trip, the digits `repr` prints: `d[.ddd]e<exp>`.
    let sci = format!("{:e}", x.abs());
    let (mantissa, exponent) = sci.split_once('e').expect("`{:e}` always writes an exponent");
    let exponent: i32 = exponent.parse().expect("`{:e}` writes a decimal exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let n = digits.len() as i32;
    // the decimal point sits after `point` digits: the value is 0.d1d2... x 10^point
    let point = exponent + 1;
    let mut out = String::new();
    if x < 0.0 {
        out.push('-');
    }
    if point <= -4 || point > 16 {
        out.push_str(&digits[..1]);
        if n > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let e = point - 1;
        out.push('e');
        out.push(if e < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", e.abs()));
    } else if point <= 0 {
        out.push_str("0.");
        out.push_str(&"0".repeat((-point) as usize));
        out.push_str(&digits);
    } else if point >= n {
        out.push_str(&digits);
        out.push_str(&"0".repeat((point - n) as usize));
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
    use serde_json::json;

    #[test]
    fn separators_and_key_order_are_pythons_defaults() {
        // json.dumps({"state": {"ticket": "down", "n": 3}, "ok": True, "x": None, "l": [1, "a", []], "e": {}})
        let v: Value =
            serde_json::from_str(r#"{"state":{"ticket":"down","n":3},"ok":true,"x":null,"l":[1,"a",[]],"e":{}}"#).unwrap();
        assert_eq!(dumps(&v), r#"{"state": {"ticket": "down", "n": 3}, "ok": true, "x": null, "l": [1, "a", []], "e": {}}"#);
        // insertion order, not sorted
        let v: Value = serde_json::from_str(r#"{"zeta":1,"alpha":2}"#).unwrap();
        assert_eq!(dumps(&v), r#"{"zeta": 1, "alpha": 2}"#);
    }

    #[test]
    fn strings_escape_as_ensure_ascii_false_does() {
        // json.dumps('a"b\\c\n\r\t\x08\x0c\x01\x1f\x7f é 日本 😀 </s>', ensure_ascii=False)
        let v = json!("a\"b\\c\n\r\t\u{08}\u{0c}\u{01}\u{1f}\u{7f} é 日本 😀 </s>");
        assert_eq!(dumps(&v), "\"a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001\\u001f\u{7f} é 日本 😀 </s>\"");
    }

    #[test]
    fn floats_print_as_float_repr() {
        // every pair is (value, repr(value)) from CPython
        let cases: &[(f64, &str)] = &[
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (-2.5, "-2.5"),
            (0.1, "0.1"),
            (100.0, "100.0"),
            (123.456, "123.456"),
            (1e15, "1000000000000000.0"),
            (9999999999999998.0, "9999999999999998.0"),
            (1e16, "1e+16"),
            (1.2345678901234568e17, "1.2345678901234568e+17"),
            (1e22, "1e+22"),
            (0.001, "0.001"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (0.30000000000000004, "0.30000000000000004"),
            (900.0, "900.0"),
        ];
        for &(x, want) in cases {
            assert_eq!(float_repr(x), want, "{x:e}");
        }
    }

    #[test]
    fn numbers_keep_their_json_kind() {
        // json.dumps(json.loads('[1, -7, 1.0, 1E2, 18446744073709551615, 0.5]'))
        let v: Value = serde_json::from_str("[1, -7, 1.0, 1E2, 18446744073709551615, 0.5]").unwrap();
        assert_eq!(dumps(&v), "[1, -7, 1.0, 100.0, 18446744073709551615, 0.5]");
    }
}
