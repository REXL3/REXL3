//! Cluster-file strings, checked through the public parser on a shipped example: a node name holds only letters, digits, `-`, `_`
//! and `.`, a group's `http_host` is an address or a host name, and no string of the file may hold a control character. A file
//! that breaks a rule is refused at parse time with the field named.

use gb_cluster::schema::Cluster;

const SMOKE: &str = include_str!("../../../docs/examples/cluster.smoke-2node.json");

/// The example with its first `from` replaced by `to`, parsed; the errors of a refusal.
fn errors(from: &str, to: &str) -> Vec<String> {
    assert!(SMOKE.contains(from), "the example no longer holds {from}");
    Cluster::parse(&SMOKE.replacen(from, to, 1)).expect_err("must be refused")
}

fn has(errs: &[String], needle: &str) -> bool {
    errs.iter().any(|e| e.contains(needle))
}

#[test]
fn the_example_itself_parses() {
    Cluster::parse(SMOKE).expect("docs/examples/cluster.smoke-2node.json is a valid cluster file");
}

#[test]
fn a_node_name_outside_the_allowed_characters_is_refused() {
    for bad in ["N 1", "N1;x", "N1/x", "$(x)", "N1'x"] {
        let e = errors(r#""name": "N1""#, &format!(r#""name": "{bad}""#));
        assert!(has(&e, "may hold only letters, digits"), "{bad:?}: {e:?}");
    }
}

#[test]
fn an_http_host_that_is_not_an_address_or_a_host_name_is_refused() {
    let from = r#""http_host": "0.0.0.0""#;
    for bad in ["a b", "a;b", "$(x)", "-oProxy"] {
        let e = errors(from, &format!(r#""http_host": "{bad}""#));
        assert!(has(&e, "is not an address or a host name"), "{bad:?}: {e:?}");
    }
    for good in ["127.0.0.1", "[::1]", "host-a.example"] {
        Cluster::parse(&SMOKE.replacen(from, &format!(r#""http_host": "{good}""#), 1))
            .unwrap_or_else(|e| panic!("{good}: {e:?}"));
    }
}

#[test]
fn a_control_character_in_a_value_or_a_key_is_refused() {
    let e = errors(r#""binary": "/srv/rexl3/bin/rexl3-serve""#, r#""binary": "/srv/rexl3/bin/rexl3-serve\nx""#);
    assert!(has(&e, "control characters"), "{e:?}");
    let e = errors(r#""user": "rexl3""#, r#""user": "rexl3\t""#);
    assert!(has(&e, "control characters"), "{e:?}");
    let e = errors(r#""_comment""#, r#""_comment\r""#);
    assert!(has(&e, "control characters"), "{e:?}");
}
