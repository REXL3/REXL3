//! Who may talk to the HTTP surface: checks that run before any route, on every route.
//!
//! **The `Host` check.** A browser sends the name the page asked for in `Host`. A page on another site cannot send JSON to this
//! server or read its answers (no CORS header is ever sent, and every POST needs `Content-Type: application/json`), unless that
//! site's own name is made to resolve to this machine: then the browser treats the server as the site's origin. Such a request
//! always carries the site's name in `Host`, so a server that answers only to names it knows is not reachable that way.
//!
//! **When the check is on.** On a server bound to loopback it is always on: that is where a browser on the same machine is the only
//! way in, and the names a legitimate client uses are few and known. On a server bound to any other address it is on only when the
//! operator gave at least one `--allowed-host`: such a server is reached by names this process cannot know (a DNS or hosts-file
//! alias, a name the router or a mesh VPN assigned, a reverse proxy's upstream name), every machine on its network can reach it
//! directly anyway, and what restricts its use is the API key. Without `--allowed-host` it accepts any `Host`.
//!
//! When the check is on, a request is let through when its host is
//!
//! - an IP address literal (a name is what the browser attack needs; an address is what LAN clients, the launcher and probes use),
//! - `localhost`,
//! - this machine's own host name, with or without `.local`,
//! - a name given with `--allowed-host`, or
//! - absent (HTTP/1.0 probes and hand-written clients; a browser always sends one).
//!
//! Anything else is answered 403 in the API's error shape, before the body is read; the message names the refused host and the
//! flag. The port is not compared.
//!
//! **The API key.** With `--api-key-file` every route except the health routes ([`OPEN_ROUTES`]) needs
//! `Authorization: Bearer <key>`. The key is read once, at startup, from a file only its owner can read; it is compared in constant
//! time and is never logged, echoed in an error or exposed in `/metrics`. A request without the key, with a wrong one, with another
//! scheme or with more than one `Authorization` header is answered 401 (`invalid_api_key`, `WWW-Authenticate: Bearer`) before the
//! body is read or any budget is charged. The health routes stay open so that a supervisor, a load balancer or the launcher can
//! probe readiness without holding the key: they say whether the engine is live and ready (and, on rank 0 of a group, the state of
//! the group) and nothing about the model, its users or its load. `/metrics` and `/v1/models` need the key. The key is sent in
//! clear text: it keeps other clients out, it does not protect the traffic.
use crate::api::ApiError;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use std::sync::Arc;

/// The routes that answer without the API key.
pub const OPEN_ROUTES: [&str; 4] = ["/health/live", "/health", "/health/ready", "/v1/health"];

/// The fewest and the most bytes a key may have.
pub const KEY_MIN_BYTES: usize = 16;
pub const KEY_MAX_BYTES: usize = 512;

/// The server's API key. `Debug` does not print it.
#[derive(Clone)]
pub struct ApiKey(Arc<[u8]>);

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey(..)")
    }
}

impl ApiKey {
    /// A key from its text: [`KEY_MIN_BYTES`] to [`KEY_MAX_BYTES`] visible ASCII characters (what an `Authorization` header can
    /// carry unchanged), after one trailing line end is dropped. The error never contains the text.
    pub fn new(text: &str) -> Result<Self, String> {
        let key = text.strip_suffix('\n').unwrap_or(text);
        let key = key.strip_suffix('\r').unwrap_or(key);
        if key.len() < KEY_MIN_BYTES || key.len() > KEY_MAX_BYTES {
            return Err(format!("the API key must be {KEY_MIN_BYTES} to {KEY_MAX_BYTES} characters, not {}", key.len()));
        }
        if !key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err("the API key must be visible ASCII characters with no spaces (one line)".into());
        }
        Ok(Self(key.as_bytes().into()))
    }

    /// The key of `--api-key-file PATH`: a regular file (not a link) that only its owner can read or write, holding one line.
    pub fn from_file(path: &std::path::Path) -> Result<Self, String> {
        use std::os::unix::fs::MetadataExt;
        let shown = path.display();
        let meta = std::fs::symlink_metadata(path).map_err(|e| format!("--api-key-file {shown}: {e}"))?;
        if !meta.file_type().is_file() {
            return Err(format!("--api-key-file {shown} must be a regular file, not a link or a directory"));
        }
        if meta.mode() & 0o077 != 0 {
            return Err(format!(
                "--api-key-file {shown} is readable or writable by other accounts (mode {:03o}): chmod 600 it",
                meta.mode() & 0o777
            ));
        }
        if meta.len() > (KEY_MAX_BYTES + 2) as u64 {
            return Err(format!("--api-key-file {shown} is too large to be a key ({} bytes)", meta.len()));
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("--api-key-file {shown}: {e}"))?;
        Self::new(&text).map_err(|e| format!("--api-key-file {shown}: {e}"))
    }

    /// Whether `presented` is the key, in time that does not depend on where the two differ.
    fn matches(&self, presented: &[u8]) -> bool {
        let key = &self.0;
        let mut diff = key.len() ^ presented.len();
        for i in 0..key.len().max(presented.len()) {
            diff |= usize::from(key.get(i).copied().unwrap_or(0) ^ presented.get(i).copied().unwrap_or(0));
        }
        diff == 0
    }

    /// Whether a request with these `Authorization` header values carries the key: exactly one header, `Bearer <key>`.
    pub fn admits<'a>(&self, mut authorization: impl Iterator<Item = &'a [u8]>) -> bool {
        let (Some(value), None) = (authorization.next(), authorization.next()) else { return false };
        let Some((scheme, token)) = value.iter().position(|b| *b == b' ').map(|i| (&value[..i], &value[i + 1..])) else {
            return false;
        };
        // the comparison always runs, whatever the scheme was
        let ok = self.matches(token);
        scheme.eq_ignore_ascii_case(b"bearer") && ok
    }
}

/// Who may talk to the server: the host names it answers to and, when set, the key every route but the health routes needs.
#[derive(Clone, Debug, Default)]
pub struct Access {
    pub hosts: HostPolicy,
    pub key: Option<ApiKey>,
}

impl From<HostPolicy> for Access {
    fn from(hosts: HostPolicy) -> Self {
        Self { hosts, key: None }
    }
}

/// The host names a request may be addressed to, besides address literals and `localhost`.
#[derive(Clone, Debug)]
pub struct HostPolicy {
    /// Whether requests are checked at all (see the module documentation).
    enforced: bool,
    /// Lowercase, without a trailing dot.
    names: Vec<String>,
}

/// The policy of a server that checks nothing: any `Host` passes.
impl Default for HostPolicy {
    fn default() -> Self {
        Self { enforced: false, names: Vec::new() }
    }
}

/// Whether `--host` names a loopback address: an address in `127.0.0.0/8`, `::1`, or the name `localhost`.
pub fn is_loopback_bind(host: &str) -> bool {
    let h = host.trim().trim_start_matches('[').trim_end_matches(']');
    h.eq_ignore_ascii_case("localhost") || h.parse::<std::net::IpAddr>().is_ok_and(|a| a.is_loopback())
}

impl HostPolicy {
    /// The policy of a server on this machine bound to `bind_host` (`--host`), with `extra` the `--allowed-host` values: the check
    /// is on for a loopback bind, and for any other bind only when `extra` is not empty. The machine's own host name is the one the
    /// kernel reports.
    pub fn for_this_machine(bind_host: &str, extra: &[String]) -> Result<Self, String> {
        let own = std::fs::read_to_string("/proc/sys/kernel/hostname").ok();
        let mut p = Self::new(own.as_deref(), extra)?;
        p.enforced = is_loopback_bind(bind_host) || !extra.is_empty();
        Ok(p)
    }

    /// Whether this policy checks requests.
    pub fn enforced(&self) -> bool {
        self.enforced
    }

    /// An enforced policy. `own` is the machine's host name, if known (it is accepted with and without `.local`); `extra` are
    /// operator-given names.
    pub fn new(own: Option<&str>, extra: &[String]) -> Result<Self, String> {
        let mut names = Vec::new();
        if let Some(h) = own.map(normal).filter(|h| valid_name(h)) {
            if !h.ends_with(".local") {
                names.push(format!("{h}.local"));
            }
            names.push(h);
        }
        for e in extra {
            let h = normal(e);
            if !valid_name(&h) {
                return Err(format!(
                    "--allowed-host {e:?} must be a host name (letters, digits, `-` and `.`), without a scheme or a port"
                ));
            }
            if names.contains(&h) || h == "localhost" {
                return Err(format!("--allowed-host {e:?} is already accepted: remove it"));
            }
            names.push(h);
        }
        Ok(Self { enforced: true, names })
    }

    /// Whether a request addressed to `authority` (a `Host` header value or a request-target authority) is let through.
    pub fn allows(&self, authority: &str) -> bool {
        if !self.enforced {
            return true;
        }
        let Some(host) = host_of(authority) else { return false };
        if host.starts_with('[') {
            return host.len() > 2 && host.ends_with(']') && host[1..host.len() - 1].parse::<std::net::Ipv6Addr>().is_ok();
        }
        let host = normal(host);
        host.parse::<std::net::Ipv4Addr>().is_ok() || host == "localhost" || self.names.iter().any(|n| *n == host)
    }
}

fn normal(h: &str) -> String {
    h.trim().trim_end_matches('.').to_ascii_lowercase()
}

fn valid_name(h: &str) -> bool {
    !h.is_empty()
        && h.len() <= 253
        && h.split('.').all(|l| {
            !l.is_empty()
                && l.len() <= 63
                && !l.starts_with('-')
                && !l.ends_with('-')
                && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        })
}

/// The host part of an authority: `name`, `name:port`, `[v6]` or `[v6]:port`. `None` for anything else (userinfo, a path, spaces).
fn host_of(authority: &str) -> Option<&str> {
    let a = authority.trim();
    if a.is_empty() || a.bytes().any(|b| b == b'@' || b == b'/' || b == b'\\' || b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return None;
    }
    if a.starts_with('[') {
        let end = a.find(']')?;
        let rest = &a[end + 1..];
        return (rest.is_empty() || port(rest.strip_prefix(':')?)).then_some(&a[..=end]);
    }
    match a.rsplit_once(':') {
        Some((h, p)) => (!h.is_empty() && !h.contains(':') && port(p)).then_some(h),
        None => Some(a),
    }
}

fn port(p: &str) -> bool {
    !p.is_empty() && p.len() <= 5 && p.bytes().all(|b| b.is_ascii_digit())
}

/// The 403 of a refused host. `shown` is what the client sent, cut to a length a message can carry and with anything but visible
/// ASCII replaced, so the client's own text cannot shape the reply beyond naming the host.
fn refuse(shown: &str) -> Response {
    let shown: String = shown.chars().take(255).map(|c| if c.is_ascii_graphic() { c } else { '?' }).collect();
    let e = ApiError::status(
        403,
        "invalid_request_error",
        format!(
            "this server does not answer to the host `{shown}`: use the server's address or `localhost`, or start the server with \
             --allowed-host NAME for the name you use"
        ),
    );
    (StatusCode::FORBIDDEN, Json(e.body())).into_response()
}

fn unauthorized() -> Response {
    let e = ApiError::status(
        401,
        "invalid_request_error",
        "this server requires an API key: send `Authorization: Bearer <key>` with the key the server was started with",
    )
    .with_code("invalid_api_key");
    let mut r = (StatusCode::UNAUTHORIZED, Json(e.body())).into_response();
    r.headers_mut().insert(axum::http::header::WWW_AUTHENTICATE, axum::http::HeaderValue::from_static("Bearer"));
    r
}

/// The middleware of [`guard`]: every `Host` header (and the authority of an absolute request target) must pass the policy, then
/// the key, if there is one, on every route that is not open.
async fn check(State(access): State<Arc<Access>>, req: Request, next: Next) -> Response {
    let hosts = &access.hosts;
    if let Some(bad) = req.headers().get_all(axum::http::header::HOST).iter().find(|v| !v.to_str().is_ok_and(|v| hosts.allows(v)))
    {
        return refuse(&String::from_utf8_lossy(bad.as_bytes()));
    }
    if let Some(bad) = req.uri().authority().filter(|a| !hosts.allows(a.as_str())) {
        return refuse(bad.as_str());
    }
    if let Some(key) = &access.key {
        let open = OPEN_ROUTES.contains(&req.uri().path())
            && matches!(*req.method(), axum::http::Method::GET | axum::http::Method::HEAD);
        if !open && !key.admits(req.headers().get_all(axum::http::header::AUTHORIZATION).iter().map(|v| v.as_bytes())) {
            return unauthorized();
        }
    }
    next.run(req).await
}

/// `app` behind the checks. Applied outermost, so a refused request reaches no route, extractor or budget.
pub fn guard(app: axum::Router, access: impl Into<Access>) -> axum::Router {
    app.layer(axum::middleware::from_fn_with_state(Arc::new(access.into()), check))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(own: Option<&str>, extra: &[&str]) -> HostPolicy {
        HostPolicy::new(own, &extra.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap()
    }

    #[test]
    fn addresses_localhost_and_known_names_pass() {
        let p = policy(Some("Spark-1\n"), &["api.lab.example"]);
        for ok in [
            "127.0.0.1",
            "127.0.0.1:8889",
            "192.0.2.20:8889",
            "[::1]",
            "[::1]:8889",
            "[fe80::1]:1",
            "localhost",
            "LOCALHOST:8889",
            "localhost.",
            "spark-1",
            "spark-1:8889",
            "Spark-1.local:8889",
            "api.lab.example",
            "API.lab.example.:443",
        ] {
            assert!(p.allows(ok), "{ok} should pass");
        }
    }

    #[test]
    fn other_names_and_malformed_authorities_are_refused() {
        let p = policy(Some("spark-1"), &["api.lab.example"]);
        for bad in [
            "",
            "evil.example",
            "evil.example:8889",
            "127.0.0.1.evil.example",
            "localhost.evil.example",
            "spark-1.evil.example",
            "lab.example",
            "x.api.lab.example",
            "2130706433",
            "0x7f.1",
            "127.1",
            "[::1",
            "[::1]x",
            "[]",
            "[evil.example]",
            "::1",
            "user@127.0.0.1",
            "127.0.0.1:",
            "127.0.0.1:8889:1",
            "127.0.0.1:port",
            "127.0.0.1/path",
            "127.0.0.1 evil.example",
        ] {
            assert!(!p.allows(bad), "{bad:?} should be refused");
        }
        // no own name known: only addresses, localhost and the given names
        assert!(!policy(None, &[]).allows("spark-1"));
    }

    #[test]
    fn the_check_is_on_for_a_loopback_bind_and_elsewhere_only_when_a_name_was_given() {
        for lo in ["127.0.0.1", "127.8.9.1", "::1", "[::1]", "localhost", "LOCALHOST"] {
            assert!(is_loopback_bind(lo), "{lo}");
        }
        for other in ["0.0.0.0", "::", "192.0.2.20", "100.101.102.103", "fe80::1", "gb10.lab.example", ""] {
            assert!(!is_loopback_bind(other), "{other}");
        }
        let given = ["api.lab.example".to_string()];
        let on = |bind: &str, extra: &[String]| HostPolicy::for_this_machine(bind, extra).unwrap();
        // loopback: enforced with or without names
        assert!(on("127.0.0.1", &[]).enforced() && !on("127.0.0.1", &[]).allows("attacker.example"));
        assert!(on("localhost", &given).enforced() && on("localhost", &given).allows("api.lab.example"));
        // any other bind without a name: any Host passes, a malformed one too
        for bind in ["0.0.0.0", "192.0.2.20", "::"] {
            let p = on(bind, &[]);
            assert!(!p.enforced());
            for host in ["gb10.tailnet-name.example", "upstream-pool", "attacker.example", "", "a b", "[::1"] {
                assert!(p.allows(host), "{bind}: {host:?}");
            }
        }
        // any other bind with a name: the operator opted in
        let p = on("0.0.0.0", &given);
        assert!(p.enforced() && p.allows("api.lab.example") && p.allows("192.0.2.20:8889") && !p.allows("attacker.example"));
        // a bad --allowed-host is a usage error whatever the bind
        assert!(HostPolicy::for_this_machine("0.0.0.0", &["http://x".to_string()]).is_err());
        assert!(!HostPolicy::default().enforced());
    }

    #[test]
    fn a_key_is_one_line_of_visible_ascii_and_is_never_printed() {
        let good = "test-key-0123456";
        for text in [good.to_string(), format!("{good}\n"), format!("{good}\r\n")] {
            let k = ApiKey::new(&text).unwrap();
            assert!(k.matches(good.as_bytes()));
            assert_eq!(format!("{k:?}"), "ApiKey(..)");
        }
        for bad in [
            "",
            "short",
            "0123456789abcde",
            "has a space 0123456789",
            "tab\t0123456789abcdef",
            "two\nlines-0123456789ab",
            "caf\u{e9}-0123456789abcdef",
        ] {
            let e = ApiKey::new(bad).unwrap_err();
            assert!(bad.len() < 6 || !e.contains(bad), "the error repeats the text: {e}");
        }
        assert!(ApiKey::new(&"k".repeat(KEY_MAX_BYTES)).is_ok());
        assert!(ApiKey::new(&"k".repeat(KEY_MAX_BYTES + 1)).is_err());
    }

    #[test]
    fn only_one_bearer_header_with_the_exact_key_is_admitted() {
        let k = ApiKey::new("test-key-0123456").unwrap();
        let admits = |values: &[&str]| k.admits(values.iter().map(|v| v.as_bytes()));
        assert!(admits(&["Bearer test-key-0123456"]));
        assert!(admits(&["bearer test-key-0123456"]), "the scheme is case-insensitive");
        for bad in [
            &[][..],
            &[""],
            &["test-key-0123456"],
            &["Bearer"],
            &["Bearer "],
            &["Bearer  test-key-0123456"],
            &["Bearer test-key-0123456 "],
            &["Bearer test-key-012345"],
            &["Bearer test-key-01234567"],
            &["Bearer TEST-KEY-0123456"],
            &["Basic test-key-0123456"],
            &["Bearer test-key-0123456", "Bearer test-key-0123456"],
            &["Bearer wrong-key-012345", "Bearer test-key-0123456"],
        ] {
            assert!(!admits(bad), "{bad:?}");
        }
    }

    #[test]
    fn a_key_file_must_be_a_private_regular_file() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("rexl3-api-key-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("key");
        std::fs::write(&file, "test-key-0123456\n").unwrap();
        let chmod = |m: u32| std::fs::set_permissions(&file, std::fs::Permissions::from_mode(m)).unwrap();
        chmod(0o600);
        assert!(ApiKey::from_file(&file).unwrap().matches(b"test-key-0123456"));
        chmod(0o400);
        assert!(ApiKey::from_file(&file).is_ok());
        for open in [0o640, 0o604, 0o660, 0o644, 0o620] {
            chmod(open);
            let e = ApiKey::from_file(&file).unwrap_err();
            assert!(e.contains("chmod 600") && !e.contains("test-key"), "{e}");
        }
        chmod(0o600);
        let link = dir.join("link");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        assert!(ApiKey::from_file(&link).is_err(), "a link to a key file");
        assert!(ApiKey::from_file(&dir).is_err(), "a directory");
        assert!(ApiKey::from_file(&dir.join("absent")).is_err());
        std::fs::write(&file, "short\n").unwrap();
        assert!(ApiKey::from_file(&file).is_err());
        std::fs::write(&file, "k".repeat(4096)).unwrap();
        assert!(ApiKey::from_file(&file).unwrap_err().contains("too large"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn allowed_host_values_are_validated_and_duplicates_refused() {
        let give = |own: Option<&str>, e: &str| HostPolicy::new(own, &[e.to_string()]);
        for bad in ["", "http://a", "a:8889", "a b", "-a", "a-", "a..b", "a/b", "[::1]"] {
            assert!(give(None, bad).is_err(), "{bad:?}");
        }
        assert!(give(None, "localhost").is_err());
        assert!(give(Some("spark-1"), "spark-1").is_err());
        assert!(give(Some("spark-1"), "SPARK-1.local").is_err());
        assert!(give(Some("spark-1"), "gateway").is_ok());
    }
}
