//! Authentication of the tensor-parallel rendezvous: what a connection to rank 0's `--tp-peer` address must do before any protocol
//! message ([`crate::lockstep::Msg`]) is sent to it.
//!
//! **Identify first.** The connecting rank speaks first, with a fixed-size prelude: a magic tag, whether it holds a group key, the
//! rank it claims and a fresh nonce. Rank 0 sends nothing to a connection that has not sent a well-formed prelude within
//! [`AUTH_WINDOW`] of being accepted, and drops it without a word (no Hello, no Abort, no refusal text), so a port scanner or a stray
//! client learns nothing and cannot end the group's boot. This holds with or without a key.
//!
//! **Prove the group key.** When the ranks hold a group key (32 random bytes, generated per launch by `rexl3-cluster up` and handed
//! to each rank on standard input; see [`group_key_from_stdin`]), both sides prove it over fresh nonces from both sides:
//!
//! ```text
//! rank r -> rank 0   "RXL3TPA1" | mode (1: key) | r (u32 le) | nonce_f (32)
//! rank 0 -> rank r   mode | nonce_l (32)
//! rank r -> rank 0   HMAC-SHA256(key, "rexl3 tp follower" | "RXL3TPA1" | r | nonce_f | nonce_l)
//! rank 0 -> rank r   HMAC-SHA256(key, "rexl3 tp leader"   | "RXL3TPA1" | r | nonce_f | nonce_l)
//! ```
//!
//! Rank 0 checks the follower's MAC (in constant time) before it sends anything that depends on the key, and drops the connection
//! when it is wrong; the follower checks rank 0's and refuses to go on when it is wrong. A recorded exchange is useless later: rank 0
//! draws a new nonce for every connection, so a replayed MAC never matches. A rank with a key never accepts a peer without one, and
//! the reverse: a mismatch is refused, never downgraded.
//!
//! What this does not do: it authenticates the two ends at the rendezvous and nothing after it. The frames that follow are neither
//! encrypted nor authenticated, so the fabric between the nodes must still be a network you trust against an attacker who can sit in
//! the path (`SECURITY.md`, threat model).
//!
//! The key never appears in an argument list, an environment variable or a log line: [`GroupKey`]'s `Debug` prints no bytes.

use crate::error::ModelError;
use crate::lockstep::{FamilyCall, Link};
use std::io::{self, Read, Write};
use std::time::{Duration, Instant};

/// The first bytes of every rendezvous connection (the prelude's version is in its last byte).
pub const MAGIC: &[u8; 8] = b"RXL3TPA1";
/// The first line of a group key file: this tag, a space and 64 lowercase hex digits.
pub const KEY_TAG: &str = "rexl3-tp-key-v1";
/// How long rank 0 waits, from accepting a connection, for it to identify itself (and, with a key, to prove it).
pub const AUTH_WINDOW: Duration = Duration::from_secs(10);
/// The most connections rank 0 holds that have not identified themselves yet; past it, the oldest one that has not sent its prelude
/// is dropped for the newcomer, or the newcomer when every one has.
pub const MAX_UNIDENTIFIED: usize = 16;

const PRELUDE_LEN: usize = 8 + 1 + 4 + 32;
const REPLY_LEN: usize = 1 + 32;
const MAC_LEN: usize = 32;
const MODE_NONE: u8 = 0;
const MODE_KEY: u8 = 1;
const LABEL_FOLLOWER: &[u8] = b"rexl3 tp follower";
const LABEL_LEADER: &[u8] = b"rexl3 tp leader";

/// The group's shared secret. Its `Debug` prints no bytes.
#[derive(Clone, PartialEq, Eq)]
pub struct GroupKey([u8; 32]);

impl std::fmt::Debug for GroupKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GroupKey(..)")
    }
}

impl GroupKey {
    pub fn from_bytes(b: [u8; 32]) -> GroupKey {
        GroupKey(b)
    }
}

static GROUP_KEY: std::sync::OnceLock<Option<GroupKey>> = std::sync::OnceLock::new();

/// Registers this process's group key (`None`: the group runs without one) before the rendezvous (first call wins).
pub fn set_group_key(k: Option<GroupKey>) {
    let _ = GROUP_KEY.set(k);
}

/// The registered group key (`None` when none was registered).
pub fn group_key() -> Option<&'static GroupKey> {
    GROUP_KEY.get().and_then(Option::as_ref)
}

/// The text of a group key file: `rexl3-tp-key-v1 <64 lowercase hex digits>` and an optional newline.
pub fn parse_group_key(text: &str) -> Result<GroupKey, String> {
    let body = text.strip_suffix('\n').unwrap_or(text);
    let hex = body
        .strip_prefix(KEY_TAG)
        .and_then(|r| r.strip_prefix(' '))
        .ok_or_else(|| format!("the group key does not start with `{KEY_TAG} `"))?;
    if hex.len() != 64 || !hex.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return Err("the group key is not 64 lowercase hex digits".into());
    }
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).map_err(|_| "the group key is not hex".to_string())?;
    }
    Ok(GroupKey(k))
}

/// The group key a launcher handed this rank on standard input: `Ok(None)` when standard input is not a regular file, or is one that
/// does not start with [`KEY_TAG`] (the rank was started by hand, or by a launcher that hands out no key); an error when it is a
/// group key file that other accounts could read or that is malformed. The launcher (`rexl3-cluster up`) opens the key file it wrote
/// in the rank's private state directory as the server's standard input and unlinks it, so the key is in no file name, argument or
/// environment variable of the running server.
pub fn group_key_from_stdin() -> Result<Option<GroupKey>, String> {
    group_key_from(std::path::Path::new("/proc/self/fd/0"), "standard input")
}

/// [`group_key_from_stdin`] for the file at `path` (`/proc/self/fd/0` opens standard input again, also after its name was unlinked).
pub fn group_key_from(path: &std::path::Path, shown: &str) -> Result<Option<GroupKey>, String> {
    use std::os::unix::fs::MetadataExt;
    let Ok(meta) = std::fs::metadata(path) else { return Ok(None) };
    if !meta.file_type().is_file() || meta.len() > 256 {
        return Ok(None);
    }
    let mut buf = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(256).read_to_end(&mut buf))
        .map_err(|e| format!("reading the group key on {shown}: {e}"))?;
    if !buf.starts_with(KEY_TAG.as_bytes()) {
        return Ok(None);
    }
    // SAFETY: geteuid has no preconditions and cannot fail.
    let me = unsafe { libc::geteuid() };
    if meta.uid() != me || meta.mode() & 0o077 != 0 {
        return Err(format!(
            "the group key on {shown} belongs to uid {} with mode {:03o}: it must belong to this account and be readable by it alone \
             (0600)",
            meta.uid(),
            meta.mode() & 0o777
        ));
    }
    let text = std::str::from_utf8(&buf).map_err(|_| format!("the group key on {shown} is not text"))?;
    parse_group_key(text).map(Some).map_err(|e| format!("{e} ({shown})"))
}

/// HMAC-SHA256 (RFC 2104) of the concatenation of `parts`.
pub fn hmac_sha256(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut inner = Sha256::new();
    inner.update(k.map(|b| b ^ 0x36));
    for p in parts {
        inner.update(p);
    }
    let mut outer = Sha256::new();
    outer.update(k.map(|b| b ^ 0x5c));
    outer.update(inner.finalize());
    outer.finalize().into()
}

/// Equality of two byte strings in time that depends on their lengths only.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut d = 0u8;
    for (x, y) in a.iter().zip(b) {
        d |= x ^ y;
    }
    std::hint::black_box(d) == 0
}

/// 32 bytes from the kernel's random source (`getrandom(2)`).
#[cfg(not(target_os = "macos"))]
pub fn fresh_nonce() -> Result<[u8; 32], String> {
    let mut n = [0u8; 32];
    let mut got = 0;
    while got < n.len() {
        // SAFETY: the pointer and length name the unfilled tail of `n`, which lives across the call.
        let r = unsafe { libc::getrandom(n[got..].as_mut_ptr().cast(), n.len() - got, 0) };
        if r < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("getrandom: {e}"));
        }
        got += r as usize;
    }
    Ok(n)
}

/// 32 bytes from the kernel's random source (`getentropy(2)`: macOS has no `getrandom`, and one call fills all of a buffer of at
/// most 256 bytes or fails).
#[cfg(target_os = "macos")]
pub fn fresh_nonce() -> Result<[u8; 32], String> {
    let mut n = [0u8; 32];
    // SAFETY: the pointer and length name all of `n`, which lives across the call.
    if unsafe { libc::getentropy(n.as_mut_ptr().cast(), n.len()) } != 0 {
        return Err(format!("getentropy: {}", io::Error::last_os_error()));
    }
    Ok(n)
}

fn mac(key: &GroupKey, label: &[u8], rank: u32, nonce_f: &[u8], nonce_l: &[u8]) -> [u8; 32] {
    hmac_sha256(&key.0, &[label, MAGIC, &rank.to_le_bytes(), nonce_f, nonce_l])
}

fn mode_of(key: Option<&GroupKey>) -> u8 {
    if key.is_some() {
        MODE_KEY
    } else {
        MODE_NONE
    }
}

fn mode_name(m: u8) -> &'static str {
    if m == MODE_KEY {
        "with a group key"
    } else {
        "without a group key"
    }
}

fn io_err(e: io::Error) -> ModelError {
    ModelError::Config(format!("tensor-parallel authentication: {e}"))
}

/// Reads exactly `buf.len()` bytes before `deadline`, calling `poll` about once a second (the boot's cancellation point).
fn read_full<C: FamilyCall>(
    link: &mut Link<C>,
    buf: &mut [u8],
    deadline: Instant,
    mut poll: impl FnMut(),
) -> Result<(), io::Error> {
    let mut got = 0;
    let r = loop {
        if got == buf.len() {
            break Ok(());
        }
        poll();
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break Err(io::Error::new(io::ErrorKind::TimedOut, "no answer before the deadline"));
        }
        (link.set_rx_timeout)(Some(left.min(Duration::from_secs(1))));
        match link.rx.read(&mut buf[got..]) {
            Ok(0) => break Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the connection was closed")),
            Ok(n) => got += n,
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted) => {}
            Err(e) => break Err(e),
        }
    };
    (link.set_rx_timeout)(None);
    r
}

/// A follower's rendezvous after its prelude went out: what it needs to finish ([`follower_finish`]) once it has something to say to
/// rank 0. The prelude is sent at connect ([`follower_start`]) and the rest waits until the follower's first boot message, so the
/// follower plans while rank 0 plans, as it did before the rendezvous was authenticated.
pub struct FollowerAuth {
    key: Option<GroupKey>,
    rank: u32,
    nonce_f: [u8; 32],
    /// The earliest the finish may give up waiting for rank 0 (the connect deadline).
    deadline: Instant,
}

/// A follower's first step, right after it connected to rank 0: sends its prelude (identifying itself as `rank`) and returns what
/// [`follower_finish`] needs. Sends nothing that depends on `key`.
pub fn follower_start<C: FamilyCall>(
    link: &mut Link<C>,
    key: Option<&GroupKey>,
    rank: u32,
    timeout: Duration,
) -> Result<FollowerAuth, ModelError> {
    let nonce_f = fresh_nonce().map_err(ModelError::Config)?;
    let mut prelude = Vec::with_capacity(PRELUDE_LEN);
    prelude.extend_from_slice(MAGIC);
    prelude.push(mode_of(key));
    prelude.extend_from_slice(&rank.to_le_bytes());
    prelude.extend_from_slice(&nonce_f);
    link.tx.write_all(&prelude).and_then(|_| link.tx.flush()).map_err(io_err)?;
    Ok(FollowerAuth { key: key.cloned(), rank, nonce_f, deadline: Instant::now() + timeout })
}

/// A follower's second step, before its first boot message: reads rank 0's answer to the prelude (waiting until the connect deadline,
/// and at least [`AUTH_WINDOW`] from now), and with a key sends this rank's proof and checks rank 0's.
pub fn follower_finish<C: FamilyCall>(link: &mut Link<C>, a: FollowerAuth) -> Result<(), ModelError> {
    let deadline = a.deadline.max(Instant::now() + AUTH_WINDOW);
    let key = a.key.as_ref();
    let peer = link.peer.clone();
    let closed = |what: &str| {
        ModelError::Config(format!(
            "tensor-parallel authentication: rank 0 at {peer} closed the connection {what}: start every rank with the same launcher \
             (`rexl3-cluster up` hands each rank the same per-launch group key; ranks started by hand run without one), and check \
             that --tp-peer names rank 0"
        ))
    };
    let mut reply = [0u8; REPLY_LEN];
    match read_full(link, &mut reply, deadline, gb_engine::boot::checkpoint) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Err(closed("before answering this rank's prelude")),
        Err(e) if e.kind() == io::ErrorKind::TimedOut => {
            return Err(ModelError::Config(format!("tensor-parallel authentication: no answer from rank 0 at {peer}")))
        }
        Err(e) => return Err(io_err(e)),
    }
    let theirs = reply[0];
    if theirs != mode_of(key) {
        return Err(ModelError::Config(format!(
            "tensor-parallel authentication: rank 0 runs {} and this rank {}: start every rank with the same launcher",
            mode_name(theirs),
            mode_name(mode_of(key))
        )));
    }
    let Some(key) = key else { return Ok(()) };
    let nonce_l = &reply[1..];
    link.tx.write_all(&mac(key, LABEL_FOLLOWER, a.rank, &a.nonce_f, nonce_l)).and_then(|_| link.tx.flush()).map_err(io_err)?;
    let mut proof = [0u8; MAC_LEN];
    match read_full(link, &mut proof, deadline, gb_engine::boot::checkpoint) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
            return Err(closed("after this rank's proof: the two ranks do not hold the same group key"))
        }
        Err(e) => return Err(io_err(e)),
    }
    if !ct_eq(&proof, &mac(key, LABEL_LEADER, a.rank, &a.nonce_f, nonce_l)) {
        return Err(ModelError::Config(format!(
            "tensor-parallel authentication: the process at {peer} did not prove the group key: it is not this group's rank 0"
        )));
    }
    Ok(())
}

/// Both of a follower's steps at once ([`follower_start`], then [`follower_finish`]).
pub fn follower_prelude<C: FamilyCall>(
    link: &mut Link<C>,
    key: Option<&GroupKey>,
    rank: u32,
    timeout: Duration,
) -> Result<(), ModelError> {
    let a = follower_start(link, key, rank, timeout)?;
    follower_finish(link, a)
}

/// Where rank 0 is with one connection that has not identified itself yet.
pub struct Admission {
    /// When the connection was accepted; it is dropped [`AUTH_WINDOW`] later if it has not identified itself.
    pub since: Instant,
    buf: Vec<u8>,
    nonce_f: [u8; 32],
    nonce_l: [u8; 32],
    rank: u32,
    proving: bool,
    /// When the prelude was answered: the proof must follow within the caller's proof window of it.
    answered: Instant,
}

/// What one [`Admission::step`] came to.
#[derive(Debug, PartialEq, Eq)]
pub enum Step {
    /// Not all of the next message has arrived yet.
    Waiting,
    /// The connection identified itself (and, with a key, proved it) as rank `0`'s follower `rank`.
    Identified(u32),
    /// The connection is to be dropped without a word; the reason is for rank 0's log only.
    Drop(&'static str),
}

impl Default for Admission {
    fn default() -> Self {
        Admission::new()
    }
}

impl Admission {
    pub fn new() -> Admission {
        Admission {
            since: Instant::now(),
            buf: Vec::with_capacity(PRELUDE_LEN),
            nonce_f: [0; 32],
            nonce_l: [0; 32],
            rank: 0,
            proving: false,
            answered: Instant::now(),
        }
    }

    /// Whether the connection has sent a well-formed prelude (and, with a key, is still to prove it).
    pub fn has_prelude(&self) -> bool {
        self.proving
    }

    /// Reads what has arrived of the connection's next message (waiting at most `slice`) and, once it is complete, answers it.
    /// Sends nothing before a well-formed prelude, and nothing that depends on `key` before the peer proved it. The prelude must
    /// arrive within [`AUTH_WINDOW`] of the accept; the proof within `proof_window` of rank 0's answer (a follower sends it with its
    /// first boot message, after it has planned, as it sends its Hello).
    pub fn step<C: FamilyCall>(
        &mut self,
        link: &mut Link<C>,
        key: Option<&GroupKey>,
        slice: Duration,
        proof_window: Duration,
    ) -> Step {
        if !self.proving && self.since.elapsed() >= AUTH_WINDOW {
            return Step::Drop("no prelude in time");
        }
        if self.proving && self.answered.elapsed() >= proof_window {
            return Step::Drop("no proof of the group key in time");
        }
        let want = if self.proving { MAC_LEN } else { PRELUDE_LEN };
        let mut chunk = [0u8; PRELUDE_LEN];
        (link.set_rx_timeout)(Some(slice.max(Duration::from_millis(1))));
        let r = link.rx.read(&mut chunk[..want - self.buf.len()]);
        (link.set_rx_timeout)(None);
        match r {
            Ok(0) => return Step::Drop("closed before identifying itself"),
            Ok(n) => self.buf.extend_from_slice(&chunk[..n]),
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted) => {}
            Err(_) => return Step::Drop("read error before identifying itself"),
        }
        if self.buf.len() < want {
            // a prelude must start with the magic: a peer speaking anything else is dropped as soon as it differs
            let seen = self.buf.len().min(MAGIC.len());
            if !self.proving && self.buf[..seen] != MAGIC[..seen] {
                return Step::Drop("not a rexl3 rendezvous prelude");
            }
            return Step::Waiting;
        }
        if !self.proving {
            let b = std::mem::take(&mut self.buf);
            if &b[..8] != MAGIC {
                return Step::Drop("not a rexl3 rendezvous prelude");
            }
            let mode = b[8];
            if mode != MODE_NONE && mode != MODE_KEY {
                return Step::Drop("an unknown prelude mode");
            }
            if mode != mode_of(key) {
                return Step::Drop(if key.is_some() { "no group key" } else { "a group key this rank does not hold" });
            }
            self.rank = u32::from_le_bytes([b[9], b[10], b[11], b[12]]);
            self.nonce_f.copy_from_slice(&b[13..45]);
            self.nonce_l = match fresh_nonce() {
                Ok(n) => n,
                Err(_) => return Step::Drop("no random nonce available"),
            };
            let mut reply = Vec::with_capacity(REPLY_LEN);
            reply.push(mode);
            reply.extend_from_slice(&self.nonce_l);
            if link.tx.write_all(&reply).and_then(|_| link.tx.flush()).is_err() {
                return Step::Drop("write error");
            }
            if key.is_none() {
                return Step::Identified(self.rank);
            }
            self.proving = true;
            self.answered = Instant::now();
            return Step::Waiting;
        }
        let Some(key) = key else { return Step::Drop("no group key") };
        let b = std::mem::take(&mut self.buf);
        if !ct_eq(&b, &mac(key, LABEL_FOLLOWER, self.rank, &self.nonce_f, &self.nonce_l)) {
            return Step::Drop("a wrong proof of the group key");
        }
        let proof = mac(key, LABEL_LEADER, self.rank, &self.nonce_f, &self.nonce_l);
        if link.tx.write_all(&proof).and_then(|_| link.tx.flush()).is_err() {
            return Step::Drop("write error");
        }
        Step::Identified(self.rank)
    }
}

/// Rank 0's side for one connection, blocking until it has identified itself, or failed to within [`AUTH_WINDOW`] (the prelude) and
/// `proof_window` (the proof).
pub fn leader_prelude<C: FamilyCall>(link: &mut Link<C>, key: Option<&GroupKey>, proof_window: Duration) -> Step {
    let mut a = Admission::new();
    loop {
        gb_engine::boot::checkpoint();
        match a.step(link, key, Duration::from_millis(200), proof_window) {
            Step::Waiting => {}
            done => return done,
        }
    }
}

/// Logs a connection rank 0 dropped before it identified itself (the peer's address and the reason; never key material).
pub fn log_dropped(peer: &str, why: &str) {
    eprintln!("rexl3 event=tp_connection_dropped from={peer} reason=\"{why}\"");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lockstep::NoCall;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    #[test]
    fn hmac_sha256_matches_rfc_4231() {
        // test case 1
        assert_eq!(
            hex(&hmac_sha256(&[0x0b; 20], &[b"Hi There"])),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        // test case 2, the message split in two parts
        assert_eq!(
            hex(&hmac_sha256(b"Jefe", &[b"what do ya want ", b"for nothing?"])),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        // test case 6: a key longer than the block is hashed first
        assert_eq!(
            hex(&hmac_sha256(&[0xaa; 131], &[b"Test Using Larger Than Block-Size Key - Hash Key First"])),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn constant_time_equality_and_fresh_nonces() {
        assert!(ct_eq(b"abc", b"abc"));
        assert!(!ct_eq(b"abc", b"abd"));
        assert!(!ct_eq(b"abc", b"ab"));
        let (a, b) = (fresh_nonce().unwrap(), fresh_nonce().unwrap());
        assert_ne!(a, b);
    }

    #[test]
    fn a_group_key_parses_and_never_prints() {
        let k = parse_group_key(&format!("{KEY_TAG} {}\n", "0f".repeat(32))).unwrap();
        assert_eq!(k, GroupKey([0x0f; 32]));
        assert_eq!(format!("{k:?}"), "GroupKey(..)");
        assert!(parse_group_key(&format!("{KEY_TAG} {}", "0F".repeat(32))).is_err());
        assert!(parse_group_key(&format!("{KEY_TAG} {}", "0f".repeat(31))).is_err());
        assert!(parse_group_key(&"0f".repeat(32)).is_err());
    }

    #[test]
    fn a_key_file_is_read_only_when_it_is_private_and_tagged() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("rexl3-tp-key-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("tp.key");
        let write = |text: &str, mode: u32| {
            let _ = std::fs::remove_file(&f);
            std::fs::write(&f, text).unwrap();
            std::fs::set_permissions(&f, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        let good = format!("{KEY_TAG} {}\n", "ab".repeat(32));
        write(&good, 0o600);
        assert_eq!(group_key_from(&f, "f").unwrap(), Some(GroupKey([0xab; 32])));
        // readable by others: refused by name, never used
        write(&good, 0o644);
        let e = group_key_from(&f, "f").unwrap_err();
        assert!(e.contains("mode 644") && !e.contains(&"ab".repeat(32)), "{e}");
        // a regular file that is not a group key (a rank started with `< somefile`), a directory, nothing: no key
        write("hello\n", 0o600);
        assert_eq!(group_key_from(&f, "f").unwrap(), None);
        assert_eq!(group_key_from(&dir, "d").unwrap(), None);
        assert_eq!(group_key_from(&dir.join("absent"), "a").unwrap(), None);
        // what the server actually gets: the file opened as a descriptor and unlinked, read again through the descriptor's
        // path: /proc/self/fd/N on Linux; macOS has no /proc, and /dev/fd/N names the same descriptor there
        write(&good, 0o600);
        let held = std::fs::File::open(&f).unwrap();
        std::fs::remove_file(&f).unwrap();
        use std::os::fd::AsRawFd;
        #[cfg(target_os = "macos")]
        let via = std::path::PathBuf::from(format!("/dev/fd/{}", held.as_raw_fd()));
        #[cfg(not(target_os = "macos"))]
        let via = std::path::PathBuf::from(format!("/proc/self/fd/{}", held.as_raw_fd()));
        assert_eq!(group_key_from(&via, "fd").unwrap(), Some(GroupKey([0xab; 32])));
        drop(held);
        // a tagged file with a malformed key is an error that does not echo it
        write(&format!("{KEY_TAG} zz\n"), 0o600);
        assert!(group_key_from(&f, "f").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn key(b: u8) -> GroupKey {
        GroupKey([b; 32])
    }

    /// Runs the leader's admission of one connection against `follower` (which gets the other end), returning both outcomes.
    fn run(
        leader_key: Option<GroupKey>,
        follower: impl FnOnce(Link<NoCall>) -> Result<(), String> + Send + 'static,
    ) -> (Step, Result<(), String>) {
        let (mut a, b) = Link::<NoCall>::pair(Duration::from_secs(2)).unwrap();
        let f = std::thread::spawn(move || follower(b));
        let step = leader_prelude(&mut a, leader_key.as_ref(), AUTH_WINDOW);
        drop(a);
        (step, f.join().unwrap())
    }

    #[test]
    fn the_same_key_on_both_sides_is_accepted_and_names_the_rank() {
        let (s, f) = run(Some(key(7)), |mut b| {
            follower_prelude(&mut b, Some(&key(7)), 3, Duration::from_secs(5)).map_err(|e| e.to_string())
        });
        assert_eq!(s, Step::Identified(3));
        f.unwrap();
        // and without a key on either side: identified by the prelude alone
        let (s, f) = run(None, |mut b| follower_prelude(&mut b, None, 1, Duration::from_secs(5)).map_err(|e| e.to_string()));
        assert_eq!(s, Step::Identified(1));
        f.unwrap();
    }

    #[test]
    fn a_wrong_key_is_refused_on_both_sides() {
        let (s, f) = run(Some(key(7)), |mut b| {
            follower_prelude(&mut b, Some(&key(8)), 1, Duration::from_secs(5)).map_err(|e| e.to_string())
        });
        assert_eq!(s, Step::Drop("a wrong proof of the group key"));
        let e = f.unwrap_err();
        assert!(e.contains("do not hold the same group key"), "{e}");
    }

    #[test]
    fn a_key_on_one_side_only_is_refused_never_downgraded() {
        let (s, f) =
            run(Some(key(7)), |mut b| follower_prelude(&mut b, None, 1, Duration::from_secs(5)).map_err(|e| e.to_string()));
        assert_eq!(s, Step::Drop("no group key"));
        assert!(f.unwrap_err().contains("closed the connection"));
        let (s, f) =
            run(None, |mut b| follower_prelude(&mut b, Some(&key(7)), 1, Duration::from_secs(5)).map_err(|e| e.to_string()));
        assert_eq!(s, Step::Drop("a group key this rank does not hold"));
        assert!(f.unwrap_err().contains("closed the connection"));
    }

    #[test]
    fn a_follower_refuses_a_leader_that_cannot_prove_the_key() {
        let (mut a, mut b) = Link::<NoCall>::pair(Duration::from_secs(2)).unwrap();
        let f = std::thread::spawn(move || follower_prelude(&mut b, Some(&key(7)), 1, Duration::from_secs(5)));
        // a fake rank 0: answers the prelude with a nonce, reads the follower's proof, answers with garbage
        let mut p = [0u8; PRELUDE_LEN];
        a.rx.read_exact(&mut p).unwrap();
        a.tx.write_all(&[MODE_KEY]).unwrap();
        a.tx.write_all(&[9u8; 32]).unwrap();
        let mut m = [0u8; MAC_LEN];
        a.rx.read_exact(&mut m).unwrap();
        a.tx.write_all(&[0u8; MAC_LEN]).unwrap();
        let e = f.join().unwrap().unwrap_err().to_string();
        assert!(e.contains("did not prove the group key"), "{e}");
    }

    #[test]
    fn a_replayed_follower_transcript_is_refused() {
        // record what a genuine follower sends to one rank 0 ...
        let (mut a, mut b) = Link::<NoCall>::pair(Duration::from_secs(2)).unwrap();
        let (mut tap_a, tap_b) = Link::<NoCall>::pair(Duration::from_secs(2)).unwrap();
        // the follower talks to `b`; a relay thread copies b's peer end (a) to the leader end and records it
        let f = std::thread::spawn(move || follower_prelude(&mut b, Some(&key(7)), 1, Duration::from_secs(5)));
        let leader = std::thread::spawn(move || {
            let mut l = tap_b;
            leader_prelude(&mut l, Some(&key(7)), AUTH_WINDOW)
        });
        let mut recorded = Vec::new();
        let mut p = [0u8; PRELUDE_LEN];
        a.rx.read_exact(&mut p).unwrap();
        recorded.extend_from_slice(&p);
        tap_a.tx.write_all(&p).unwrap();
        let mut reply = [0u8; REPLY_LEN];
        tap_a.rx.read_exact(&mut reply).unwrap();
        a.tx.write_all(&reply).unwrap();
        let mut m = [0u8; MAC_LEN];
        a.rx.read_exact(&mut m).unwrap();
        recorded.extend_from_slice(&m);
        tap_a.tx.write_all(&m).unwrap();
        let mut proof = [0u8; MAC_LEN];
        tap_a.rx.read_exact(&mut proof).unwrap();
        a.tx.write_all(&proof).unwrap();
        assert_eq!(leader.join().unwrap(), Step::Identified(1));
        f.join().unwrap().unwrap();
        // ... and replay it, byte for byte, to a fresh rank 0 with the same key: its nonce is new, so the proof does not match
        let (mut x, mut y) = Link::<NoCall>::pair(Duration::from_secs(2)).unwrap();
        let replay = std::thread::spawn(move || {
            y.tx.write_all(&recorded).unwrap();
            let mut sink = Vec::new();
            let _ = y.rx.read_to_end(&mut sink);
            sink
        });
        assert_eq!(leader_prelude(&mut x, Some(&key(7)), AUTH_WINDOW), Step::Drop("a wrong proof of the group key"));
        drop(x);
        // what the replayer got back: the fresh nonce and nothing that depends on the key
        assert_eq!(replay.join().unwrap().len(), REPLY_LEN);
    }

    #[test]
    fn a_stray_connection_gets_nothing_and_is_dropped() {
        for k in [None, Some(key(7))] {
            // an HTTP client, a port scanner's probe, an old build's Hello frame: nothing comes back
            for junk in [&b"GET / HTTP/1.1\r\n\r\n"[..], &b"\x10\0\0\0\x05\x01"[..], &b"RXL3TPA0"[..]] {
                let junk = junk.to_vec();
                let (s, f) = run(k.clone(), move |mut b| {
                    b.tx.write_all(&junk).unwrap();
                    let mut got = Vec::new();
                    b.rx.read_to_end(&mut got).map_err(|e| e.to_string())?;
                    if got.is_empty() {
                        Ok(())
                    } else {
                        Err(format!("the stray was sent {} bytes", got.len()))
                    }
                });
                assert_eq!(s, Step::Drop("not a rexl3 rendezvous prelude"));
                f.unwrap();
            }
        }
    }
}
