//! `rexl3-router --backend-api-key-file` end to end, through the built binary: the flag's file checks at start-up, the key
//! sent on the router's scrape of a keyed backend's `/metrics` (a fake `rexl3-serve --api-key-file`), and the same key asked
//! for on the router's own `/metrics`. The in-process cases (client requests, every refusal shape) are in
//! `src/fleet_tests.rs`; this file pins the command-line wiring they do not reach.
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const KEY: &str = "test-key-0123456789";

/// The `(path, authorization)` of every request a fake backend received.
type Seen = Arc<Mutex<Vec<(String, Option<String>)>>>;

/// A backend as `rexl3-serve --api-key-file` answers: `/health/ready` open, `/metrics` only with `Bearer <KEY>`.
fn spawn_keyed_backend() -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen: Seen = Arc::default();
    let log = seen.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            let log = log.clone();
            std::thread::spawn(move || answer(stream, &log));
        }
    });
    (url, seen)
}

fn answer(mut stream: TcpStream, log: &Seen) {
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        match stream.read(&mut byte) {
            Ok(1) => head.push(byte[0]),
            _ => return,
        }
    }
    let head = String::from_utf8_lossy(&head).into_owned();
    let path = head.split_whitespace().nth(1).unwrap_or("").to_string();
    let auth = head
        .lines()
        .find_map(|l| l.split_once(':').filter(|(k, _)| k.eq_ignore_ascii_case("authorization")))
        .map(|(_, v)| v.trim().to_string());
    let keyed = auth.as_deref() == Some(format!("Bearer {KEY}").as_str());
    log.lock().unwrap().push((path.clone(), auth));
    let (status, body) = match path.as_str() {
        "/health/ready" => ("200 OK", "{\"status\":\"ready\"}"),
        "/metrics" if keyed => ("200 OK", "rexl3_ready 1\n"),
        "/metrics" => ("401 Unauthorized", "{\"error\":{\"code\":\"invalid_api_key\"}}"),
        _ => ("404 Not Found", ""),
    };
    let _ = write!(stream, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
}

/// One HTTP/1.1 GET: (status, headers in lower case, body).
fn get(addr: &str, path: &str, auth: Option<&str>) -> Option<(u16, String, String)> {
    let mut s = TcpStream::connect(addr).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(10))).ok()?;
    let auth = auth.map(|a| format!("Authorization: {a}\r\n")).unwrap_or_default();
    write!(s, "GET {path} HTTP/1.1\r\nHost: {addr}\r\n{auth}Connection: close\r\n\r\n").ok()?;
    let mut out = String::new();
    s.read_to_string(&mut out).ok()?;
    let (head, body) = out.split_once("\r\n\r\n")?;
    let status = head.split_whitespace().nth(1)?.parse().ok()?;
    Some((status, head.to_ascii_lowercase(), body.to_string()))
}

/// The router process; killed when the test ends, pass or fail.
struct Router {
    child: Child,
    addr: String,
}

impl Drop for Router {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn router_cmd(backend: &str, key_file: Option<&Path>) -> (Command, String) {
    // a free loopback port: bound, read and released just before the router binds it
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let addr = format!("127.0.0.1:{port}");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rexl3-router"));
    cmd.args(["--endpoint", backend, "--bind", &addr, "--probe-interval-ms", "100", "--probe-timeout-ms", "2000"]);
    if let Some(f) = key_file {
        cmd.arg("--backend-api-key-file").arg(f);
    }
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    (cmd, addr)
}

fn start_router(backend: &str, key_file: Option<&Path>) -> Router {
    let (mut cmd, addr) = router_cmd(backend, key_file);
    cmd.stderr(Stdio::null()); // a running router logs every request: never let an unread pipe fill
    let mut router = Router { child: cmd.spawn().unwrap(), addr };
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some((200, _, _)) = get(&router.addr, "/health/live", None) {
            return router;
        }
        assert!(router.child.try_wait().unwrap().is_none(), "the router exited before it listened");
        assert!(Instant::now() < deadline, "the router did not answer /health/live within 30 s");
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn key_file(dir: &Path, mode: u32) -> PathBuf {
    let file = dir.join(format!("key-{mode:o}"));
    std::fs::write(&file, format!("{KEY}\n")).unwrap();
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(mode)).unwrap();
    file
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rexl3-router-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn metrics_auth_seen(seen: &Seen) -> Vec<Option<String>> {
    seen.lock().unwrap().iter().filter(|(p, _)| p == "/metrics").map(|(_, a)| a.clone()).collect()
}

#[test]
fn the_router_sends_the_key_file_on_a_backend_scrape_and_asks_for_it_on_its_own_metrics() {
    let (backend, seen) = spawn_keyed_backend();
    let dir = temp_dir("key");
    let router = start_router(&backend, Some(&key_file(&dir, 0o600)));

    for auth in [None, Some("Bearer test-key-012345678X"), Some("Basic eA==")] {
        let (status, head, body) = get(&router.addr, "/metrics", auth).unwrap();
        assert_eq!(status, 401, "{auth:?}: {body}");
        assert!(head.contains("www-authenticate: bearer"), "{head}");
        assert!(body.contains("invalid_api_key") && !body.contains(KEY), "{body}");
    }
    assert!(metrics_auth_seen(&seen).is_empty(), "a refused scrape must not reach the backends");

    let (status, _, body) = get(&router.addr, "/metrics", Some(&format!("Bearer {KEY}"))).unwrap();
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("rexl3_router_rexl3_ready{backend=\""), "the keyed backend's series, read with the key: {body}");
    assert!(!body.contains(KEY), "{body}");
    assert_eq!(metrics_auth_seen(&seen), vec![Some(format!("Bearer {KEY}"))], "one scrape, with the key from the file");
    // the health routes stay open
    assert_eq!(get(&router.addr, "/health/live", None).unwrap().0, 200);
    drop(router);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn without_the_flag_the_router_scrapes_without_a_key_and_its_metrics_stay_open() {
    let (backend, seen) = spawn_keyed_backend();
    let router = start_router(&backend, None);
    let (status, _, body) = get(&router.addr, "/metrics", None).unwrap();
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("rexl3_router_") && !body.contains("rexl3_router_rexl3_ready"), "{body}");
    assert_eq!(metrics_auth_seen(&seen), vec![None], "the router adds no key of its own");
}

#[test]
fn a_key_file_other_accounts_can_read_is_refused_at_start_without_printing_the_key() {
    let dir = temp_dir("open");
    // nothing listens on the endpoint: the router must stop on the flag before it gets that far
    let (mut cmd, _) = router_cmd("http://127.0.0.1:9", Some(&key_file(&dir, 0o644)));
    let mut child = cmd.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            panic!("the router kept running with a key file of mode 0644");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let mut err = String::new();
    child.stderr.take().unwrap().read_to_string(&mut err).unwrap();
    assert!(!status.success(), "{err}");
    assert!(err.contains("--backend-api-key-file") && err.contains("chmod 600"), "{err}");
    assert!(!err.contains(KEY), "the refusal must not print the key: {err}");
    let _ = std::fs::remove_dir_all(&dir);
}
