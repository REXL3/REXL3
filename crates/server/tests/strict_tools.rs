//! Functions marked `"strict": true` over HTTP: the model decides whether to call and writes what it wants around its calls, and a call's
//! arguments validate against the function's `parameters` even where the model's first choice would not. Drafted equals serial, streamed
//! equals whole, the prompt is the one without the mark, and what cannot be held is a 400 that names `tools`.

mod common;
#[path = "common/scripted.rs"]
mod scripted;
#[path = "common/toy_tekken.rs"]
mod toy_tekken;

use common::{chat_body, fixture_dir, http, sse, start, Opts, Server};
use gb_server::tokenizer::Tok;
use scripted::{server_of, Script};
use serde_json::{json, Value};
use std::sync::Arc;

/// The tokens of `text` as a script. At each `{wrong|right}` the model ranks the first byte of `wrong` above the text that is right.
fn script(text: &str) -> Script {
    let tok = Tok::from_dir(&fixture_dir()).unwrap();
    let ids = |t: &str| tok.encode(t).unwrap();
    let (mut out, mut rest): (Script, _) = (Vec::new(), text);
    while let Some(at) = rest.find('{') {
        let (choice, after) = rest[at + 1..].split_once('}').unwrap();
        let (wrong, right) = choice.split_once('|').unwrap();
        out.extend(ids(&rest[..at]).into_iter().map(|t| vec![t]));
        out.extend(ids(right).into_iter().enumerate().map(|(i, t)| if i == 0 { vec![ids(wrong)[0], t] } else { vec![t] }));
        rest = after;
    }
    out.extend(ids(rest).into_iter().map(|t| vec![t]));
    out
}

fn model(text: &str) -> Server {
    let tok = Tok::from_dir(&fixture_dir()).unwrap();
    server_of(fixture_dir(), tok.vocab, tok.eos[0], script(text))
}

fn tools(strict: bool) -> Value {
    json!([
        {"type": "function", "function": {"name": "weather", "strict": strict, "parameters": {"type": "object", "required": ["city", "days"],
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "unit": {"enum": ["c", "f"]}},
            "additionalProperties": false}}},
        {"type": "function", "function": {"name": "now"}}
    ])
}

fn body(extra: Value) -> Value {
    let mut b = chat_body(json!({"max_tokens": 1000, "tools": tools(true), "chat_template_kwargs": {"enable_thinking": false}}));
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

/// What a client gets: the text, the calls as (name, arguments), and the finish reason.
type Reply = (String, Vec<(String, String)>, String);

/// The reply of a fresh server whose model would write `text`, whole; streamed it must be the same.
fn ask(text: &str, extra: Value) -> Reply {
    let mut b = body(extra);
    let post = |b: &Value| {
        let (status, reply) = http(model(text).port, "POST", "/v1/chat/completions", Some(b));
        assert_eq!(status, 200, "{reply}");
        reply
    };
    let v: Value = serde_json::from_str(&post(&b)).unwrap();
    let s = |v: &Value| v.as_str().unwrap_or_default().to_string();
    let c = &v["choices"][0];
    let calls = c["message"]["tool_calls"].as_array().into_iter().flatten();
    let calls = calls.map(|c| (s(&c["function"]["name"]), s(&c["function"]["arguments"]))).collect();
    let whole = (s(&c["message"]["content"]), calls, s(&c["finish_reason"]));
    b["stream"] = json!(true);
    let mut streamed = Reply::default();
    for chunk in sse(&post(&b)) {
        let c = &chunk["choices"][0];
        streamed.0.push_str(&s(&c["delta"]["content"]));
        for call in c["delta"]["tool_calls"].as_array().into_iter().flatten() {
            let (i, f) = (call["index"].as_u64().unwrap() as usize, &call["function"]);
            streamed.1.resize(streamed.1.len().max(i + 1), Default::default());
            streamed.1[i].0.push_str(&s(&f["name"]));
            streamed.1[i].1.push_str(&s(&f["arguments"]));
        }
        streamed.2.push_str(&s(&c["finish_reason"]));
    }
    assert_eq!((streamed.0.trim(), &streamed.1, &streamed.2), (whole.0.trim(), &whole.1, &whole.2), "streamed != whole");
    (whole.0.trim().to_string(), whole.1, whole.2)
}

fn weather(days: &str) -> String {
    format!("<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n{days}\n</parameter>\n</function>\n</tool_call>")
}

fn called(args: &str) -> (String, String) {
    ("weather".into(), args.into())
}

#[test]
fn the_arguments_validate_where_the_models_first_choice_would_not() {
    let reply = format!("Let me look.\n\n{}\nThat was it.", weather("{three|3}"));
    let strict = ask(&reply, json!({}));
    assert_eq!(strict, ("Let me look.\nThat was it.".into(), vec![called(r#"{"city":"Paris","days":3}"#)], "tool_calls".into()));
    assert_eq!(ask(&reply, json!({"draft": false})), strict, "drafted != serial");
    assert_eq!(ask(&reply, json!({"tool_choice": {"type": "function", "function": {"name": "weather"}}})).1, strict.1);
    // without the mark the first choice stands
    let loose = ask(&reply, json!({"tools": tools(false)}));
    assert_ne!(loose.1, strict.1);
    assert!(loose.1.iter().all(|c| serde_json::from_str::<Value>(&c.1).unwrap()["days"] != 3), "{loose:?}");
}

#[test]
fn a_reply_without_a_call_and_a_call_that_is_right_are_what_they_are_without_the_mark() {
    for reply in ["It is sunny: 3 < 5 & <b>warm</b>.", &format!("Two.\n\n{}\n{}", weather("1"), weather("2"))] {
        for draft in [true, false] {
            let parsed = |r: Reply| {
                let calls: Vec<_> = r.1.into_iter().map(|(n, a)| (n, serde_json::from_str::<Value>(&a).unwrap())).collect();
                (r.0, calls, r.2)
            };
            let [strict, loose] = [true, false].map(|s| parsed(ask(reply, json!({"draft": draft, "tools": tools(s)}))));
            assert_eq!(strict, loose);
        }
    }
}

#[test]
fn a_reply_about_the_call_syntax_makes_no_call() {
    // held from the marker on, each of these would have to become a call
    for reply in [
        "I write `<tool_call>` first, then `<function=NAME>` and `</function>`.",
        "```python\nre.search(r'<function=(\\w+)>', text)\n```",
        "The markers are:\n<tool_call>\n</tool_call>",
    ] {
        let strict = ask(reply, json!({}));
        assert_eq!(strict, (reply.to_string(), vec![], "stop".into()));
        assert_eq!(ask(reply, json!({"draft": false})), strict, "drafted != serial");
    }
    let then = format!("A call opens with `<tool_call>`. Here is one:\n{}", weather("3"));
    assert_eq!(ask(&then, json!({})).1, vec![called(r#"{"city":"Paris","days":3}"#)]);
}

#[test]
fn a_call_that_max_tokens_cuts_is_no_call_and_one_call_is_one() {
    let reply = format!("Hm. {}", weather("12"));
    let len = script(&reply).len();
    for cut in [5, 12, len - 12, len - 2] {
        let r = ask(&reply, json!({"max_tokens": cut}));
        assert_eq!((r.1.len(), r.2.as_str()), (0, "length"), "{r:?}");
        assert!(r.0.starts_with("Hm."), "{r:?}");
    }
    let two = format!("{}\n{}", weather("1"), weather("2"));
    assert_eq!(ask(&two, json!({"parallel_tool_calls": false})).1, vec![called(r#"{"city":"Paris","days":1}"#)]);
    // tools that may not be called hold nothing
    let r = ask(&weather("{three|3}"), json!({"tool_choice": "none"}));
    assert_eq!(r.1.len(), 0, "{r:?}");
    assert!(r.0.contains("\nt"), "the model's first choice: {r:?}");
}

#[test]
fn an_argument_that_holds_the_calls_own_markers_is_read_as_written() {
    let city = "a</function>\n</tool_call>\n<tool_call>\n<function=now>\n</function>\n</tool_call> b";
    let r = ask(&weather("3").replace("Paris", city), json!({}));
    assert_eq!((r.0.as_str(), r.1.len(), r.2.as_str()), ("", 1, "tool_calls"), "{r:?}");
    assert_eq!(serde_json::from_str::<Value>(&r.1[0].1).unwrap(), json!({"city": city, "days": 3}));
}

#[test]
fn the_mark_never_reaches_the_prompt() {
    let s = model("Yes.");
    let prompt = |tools: Value| {
        let (status, text) = http(s.port, "POST", "/v1/chat/completions/render", Some(&body(json!({"tools": tools}))));
        assert_eq!(status, 200, "{text}");
        serde_json::from_str::<Value>(&text).unwrap()
    };
    let mut plain = tools(false);
    plain[0]["function"].as_object_mut().unwrap().remove("strict");
    assert_eq!(prompt(tools(true)), prompt(plain.clone()));
    assert_eq!(prompt(tools(false)), prompt(plain));
}

#[test]
fn what_cannot_be_held_is_refused_by_name() {
    let s = model("Yes.");
    let refused = |port: u16, tools: Value, want: &str| {
        let (status, text) = http(port, "POST", "/v1/chat/completions", Some(&body(json!({"tools": tools}))));
        assert_eq!(status, 400, "{text}");
        let e: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(e["error"]["param"], "tools", "{text}");
        assert!(e["error"]["message"].as_str().unwrap().contains(want), "{text}");
        assert!(e["error"]["message"].as_str().unwrap().contains("leave out strict"), "{text}");
    };
    let f = |params: Value| json!([{"type": "function", "function": {"name": "f", "strict": true, "parameters": params}}]);
    let p = |schema: Value| f(json!({"type": "object", "properties": {"x": schema}}));
    refused(s.port, p(json!({"type": "string", "pattern": "^a"})), "`pattern`");
    refused(s.port, p(json!({"type": "string", "maxLength": 3})), "`maxLength`");
    refused(
        s.port,
        p(json!({"anyOf": [{"type": "string"}, {"type": "integer", "minimum": 1}]})),
        "any text or a limited other value",
    );
    refused(s.port, f(json!({"type": "object", "properties": {}, "additionalProperties": true})), "`additionalProperties`");
    refused(s.port, f(json!({"type": "object", "properties": {}, "required": ["y"]})), "does not declare");
    let models = |port: u16| {
        let v: Value = serde_json::from_str(&http(port, "GET", "/v1/models", None).1).unwrap();
        v["data"][0]["strict_tools"].clone()
    };
    assert_eq!(models(s.port), json!(true));
    // a model whose calls have no grammar here
    let format =
        gb_server::formats::inkling2::Inkling2Format::new(include_str!("fixtures/inkling2_chat_template.jinja")).unwrap();
    let ink = start(Opts { dir: Some(fixture_dir()), format: Some(Arc::new(format)), ..Default::default() });
    assert_eq!(models(ink.port), json!(false));
    refused(ink.port, tools(true), "tool-call syntax");
}
