//! The host check in front of the router (`gb_server::access`), on the mock backend: which `Host` values reach a route, and that a refused
//! request is answered in the API's error shape without reaching the engine or the request budget.

mod common;

use common::{start, Opts, Reply, Server};
use gb_server::access::HostPolicy;
use serde_json::json;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

fn guarded(extra: &[&str]) -> Server {
    let extra: Vec<String> = extra.iter().map(|s| s.to_string()).collect();
    start(Opts { host_policy: Some(HostPolicy::new(Some("spark-test"), &extra).unwrap()), ..Default::default() })
}

/// One request with exactly these header lines after the request line (`Connection: close` is added).
fn send(port: u16, request_line: &str, headers: &[&str], body: &str) -> Reply {
    let mut text = format!("{request_line}\r\nConnection: close\r\n");
    for h in headers {
        text.push_str(h);
        text.push_str("\r\n");
    }
    if !body.is_empty() {
        text.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len()));
    }
    text.push_str("\r\n");
    text.push_str(body);
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    s.write_all(text.as_bytes()).unwrap();
    let mut raw = Vec::new();
    let _ = s.read_to_end(&mut raw);
    common::parse_reply(&raw)
}

fn chat() -> String {
    json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}).to_string()
}

#[test]
fn addresses_localhost_and_the_machines_names_reach_every_route() {
    let s = guarded(&["api.lab.example"]);
    let port = s.port;
    for host in [
        format!("127.0.0.1:{port}"),
        "127.0.0.1".to_string(),
        format!("localhost:{port}"),
        format!("[::1]:{port}"),
        "198.51.100.9:8889".to_string(),
        "spark-test".to_string(),
        format!("Spark-Test.local:{port}"),
        "api.lab.example".to_string(),
    ] {
        let r = send(port, "GET /health HTTP/1.1", &[&format!("Host: {host}")], "");
        assert_eq!(r.status, 200, "GET /health with Host: {host}: {}", r.body);
        let r = send(port, "POST /v1/chat/completions HTTP/1.1", &[&format!("Host: {host}")], &chat());
        assert_eq!(r.status, 200, "chat with Host: {host}: {}", r.body);
    }
    // a client that sends no Host at all (HTTP/1.0 probes) is served
    let r = send(port, "GET /health HTTP/1.0", &[], "");
    assert_eq!(r.status, 200, "{}", r.body);
}

#[test]
fn another_name_is_refused_on_every_route_before_anything_is_spent() {
    let s = guarded(&[]);
    let port = s.port;
    let before = s.metric(|m| &m.requests);
    for host in [
        "attacker.example",
        "attacker.example:8889",
        "127.0.0.1.attacker.example",
        "localhost.attacker.example",
        "api.lab.example",
    ] {
        for line in ["GET /health HTTP/1.1", "GET /metrics HTTP/1.1", "GET /v1/models HTTP/1.1", "GET /nothing-here HTTP/1.1"] {
            let r = send(port, line, &[&format!("Host: {host}")], "");
            assert_eq!(r.status, 403, "{line} with Host: {host}: {}", r.body);
            let e = &r.json()["error"];
            assert_eq!(e["type"], "invalid_request_error", "{}", r.body);
            let message = e["message"].as_str().unwrap();
            assert!(message.contains("--allowed-host") && message.contains(&format!("`{host}`")), "{}", r.body);
        }
        let r = send(port, "POST /v1/chat/completions HTTP/1.1", &[&format!("Host: {host}")], &chat());
        assert_eq!(r.status, 403, "chat with Host: {host}: {}", r.body);
    }
    // two Host headers, one of them good: refused; an absolute request target naming another host: refused
    let good = format!("Host: 127.0.0.1:{port}");
    // (the HTTP parser may refuse either form itself with a 400 before the check sees it)
    let two = send(port, "GET /health HTTP/1.1", &[&good, "Host: attacker.example"], "").status;
    assert!(matches!(two, 400 | 403), "two Host headers: {two}");
    let absolute = send(port, "GET http://attacker.example/health HTTP/1.1", &[&good], "").status;
    assert!(matches!(absolute, 400 | 403), "absolute target: {absolute}");
    assert_eq!(s.metric(|m| &m.requests), before, "no refused request reached the engine");
    assert_eq!(s.state.request_budget.used(), 0, "no refused request holds request bytes");
    // and the server still answers a good one
    assert_eq!(send(port, "POST /v1/chat/completions HTTP/1.1", &[&good], &chat()).status, 200);
}

#[test]
fn a_server_on_another_address_checks_hosts_only_when_a_name_was_given() {
    // bound off loopback with no --allowed-host: every name is served (the names such a server is reached by are not knowable here)
    let open = start(Opts { host_policy: Some(HostPolicy::for_this_machine("0.0.0.0", &[]).unwrap()), ..Default::default() });
    for host in ["gb10.tailnet-name.example", "upstream-pool:8889", "some-alias", "198.51.100.9:8889"] {
        assert_eq!(send(open.port, "GET /v1/models HTTP/1.1", &[&format!("Host: {host}")], "").status, 200, "{host}");
        assert_eq!(
            send(open.port, "POST /v1/chat/completions HTTP/1.1", &[&format!("Host: {host}")], &chat()).status,
            200,
            "{host}"
        );
    }
    // with one: the operator opted in, and the rule is the loopback one
    let named = ["gb10.tailnet-name.example".to_string()];
    let strict =
        start(Opts { host_policy: Some(HostPolicy::for_this_machine("0.0.0.0", &named).unwrap()), ..Default::default() });
    assert_eq!(send(strict.port, "GET /v1/models HTTP/1.1", &["Host: gb10.tailnet-name.example:8889"], "").status, 200);
    assert_eq!(send(strict.port, "GET /v1/models HTTP/1.1", &["Host: 198.51.100.9:8889"], "").status, 200);
    let r = send(strict.port, "GET /v1/models HTTP/1.1", &["Host: some-alias"], "");
    assert_eq!(r.status, 403, "{}", r.body);
    assert!(r.json()["error"]["message"].as_str().unwrap().contains("`some-alias`"), "{}", r.body);
    // a loopback bind is strict without any flag
    let lo = start(Opts { host_policy: Some(HostPolicy::for_this_machine("127.0.0.1", &[]).unwrap()), ..Default::default() });
    assert_eq!(send(lo.port, "GET /v1/models HTTP/1.1", &["Host: some-alias"], "").status, 403);
    assert_eq!(send(lo.port, "GET /v1/models HTTP/1.1", &["Host: localhost"], "").status, 200);
}

const KEY: &str = "test-key-0123456";

fn keyed() -> Server {
    // as a loopback server has it: the host check on, and the key
    start(Opts {
        host_policy: Some(HostPolicy::new(Some("spark-test"), &[]).unwrap()),
        api_key: Some(gb_server::access::ApiKey::new(KEY).unwrap()),
        ..Default::default()
    })
}

#[test]
fn with_a_key_every_route_but_the_health_routes_needs_it() {
    let s = keyed();
    let port = s.port;
    let host = format!("Host: 127.0.0.1:{port}");
    let bearer = format!("Authorization: Bearer {KEY}");
    // the health routes answer without the key (GET and HEAD), and with it
    for path in ["/health/live", "/health", "/health/ready", "/v1/health"] {
        assert_eq!(send(port, &format!("GET {path} HTTP/1.1"), &[&host], "").status, 200, "{path}");
        assert_eq!(send(port, &format!("HEAD {path} HTTP/1.1"), &[&host], "").status, 200, "HEAD {path}");
        assert_eq!(send(port, &format!("GET {path} HTTP/1.1"), &[&host, &bearer], "").status, 200, "{path} with the key");
    }
    // everything else is 401 without it, in OpenAI's error shape, and says nothing about the route
    let before = s.metric(|m| &m.requests);
    for line in [
        "GET /metrics HTTP/1.1",
        "GET /v1/models HTTP/1.1",
        "GET /no-such-route HTTP/1.1",
        "POST /health HTTP/1.1",
        "OPTIONS /v1/chat/completions HTTP/1.1",
    ] {
        let r = send(port, line, &[&host], "");
        assert_eq!(r.status, 401, "{line}: {}", r.body);
        assert_eq!(r.header("www-authenticate"), Some("Bearer"), "{line}");
        let e = &r.json()["error"];
        assert_eq!(
            (e["type"].as_str(), e["code"].as_str()),
            (Some("invalid_request_error"), Some("invalid_api_key")),
            "{}",
            r.body
        );
        assert!(!r.body.contains(KEY), "{}", r.body);
    }
    for path in ["/v1/chat/completions", "/v1/chat/completions/render", "/v1/completions", "/v1/decisions", "/tokenize"] {
        let r = send(port, &format!("POST {path} HTTP/1.1"), &[&host], &chat());
        assert_eq!(r.status, 401, "{path}: {}", r.body);
    }
    for wrong in [
        "Authorization: Bearer test-key-012345X".to_string(),
        format!("Authorization: Bearer {KEY}x"),
        format!("Authorization: Bearer {}", &KEY[..KEY.len() - 1]),
        format!("Authorization: Basic {KEY}"),
        format!("Authorization: {KEY}"),
        "Authorization: Bearer".to_string(),
        format!("X-Api-Key: {KEY}"),
    ] {
        let r = send(port, "POST /v1/chat/completions HTTP/1.1", &[&host, &wrong], &chat());
        assert_eq!(r.status, 401, "{wrong}: {}", r.body);
        assert!(!r.body.contains(KEY));
    }
    // two Authorization headers, one of them right: refused
    let wrong = "Authorization: Bearer test-key-fffffff";
    assert_eq!(send(port, "POST /v1/chat/completions HTTP/1.1", &[&host, wrong, &bearer], &chat()).status, 401);
    assert_eq!(s.metric(|m| &m.requests), before, "no refused request reached the engine");
    assert_eq!(s.state.request_budget.used(), 0, "no refused request holds request bytes");
    // with the key: served
    assert_eq!(send(port, "POST /v1/chat/completions HTTP/1.1", &[&host, &bearer], &chat()).status, 200);
    assert_eq!(
        send(port, "POST /v1/chat/completions HTTP/1.1", &[&host, &format!("authorization: bearer {KEY}")], &chat()).status,
        200
    );
    assert_eq!(send(port, "GET /v1/models HTTP/1.1", &[&host, &bearer], "").status, 200);
    let m = send(port, "GET /metrics HTTP/1.1", &[&host, &bearer], "");
    assert_eq!(m.status, 200);
    assert!(!m.body.contains(KEY), "the key is not in /metrics");
    // a wrong Host is refused before the key is looked at, key or no key
    assert_eq!(send(port, "GET /v1/models HTTP/1.1", &["Host: attacker.example", &bearer], "").status, 403);
}

#[test]
fn without_a_key_nothing_asks_for_one() {
    let s = guarded(&[]);
    let host = format!("Host: 127.0.0.1:{}", s.port);
    assert_eq!(send(s.port, "GET /v1/models HTTP/1.1", &[&host], "").status, 200);
    assert_eq!(send(s.port, "POST /v1/chat/completions HTTP/1.1", &[&host], &chat()).status, 200);
    // a key a client sends anyway is ignored
    assert_eq!(send(s.port, "GET /v1/models HTTP/1.1", &[&host, "Authorization: Bearer anything-at-all"], "").status, 200);
}
