# Security policy

## Reporting a vulnerability

Report a vulnerability **privately**, through GitHub's private vulnerability reporting: open this repository's **Security** tab
and choose **Report a vulnerability**. This is the only channel. Do not open a public issue, pull request or discussion for it,
and do not post a proof of concept in public.

Say which release and runtime you used (the release tag `v<X.Y.Z>`, the `runtime_id` and its version `v<N>`; `rexl3-serve
--version` prints the engine version and commit), the profile, what you did and what happened.

In scope:

- a request that crashes or wedges the server, reads memory or files it should not, reaches another client's data, gets past the
  API key, or bypasses a documented limit;
- a pack, tokenizer, chat template, image or cluster file that does more than fail cleanly;
- a launcher or script in a released bundle that reads or writes outside its documented state directory, runs privileged code it
  should not, or leaks prompts, responses, environment values, keys or credentials into `diagnostics` or the logs;
- a way to get a runtime tree, a release asset or an approval accepted by `verify` or by `tools/promote_runtime.py` without a
  matching maintainer-reviewed approval (a bypass of the registry, the template allow-list, the hash pins, the receipt checks or
  the tar and path checks);
- a weakness in `.github/workflows/` that lets pull-request content run with more than read access, execute code from the pull
  request, or merge itself.

## What to expect

- An acknowledgement within **5 working days** and an assessment within **10 working days**, in the private report.
- A fix is made in the development repository first and ships in the next release; a critical fix may ship sooner as a patch
  release. A released version is never edited in place. The release notes and `CHANGELOG.md` name the fix and credit you unless
  you ask otherwise.
- Please allow **90 days**, or until a fix is released if that is sooner, before you disclose in
  public.

## Supported versions

| Version | Supported |
| --- | --- |
| `main` | yes: fixes land here first |
| The latest release (`v<X.Y.Z>`) | yes, until the next release |
| Older releases | no: upgrade to the latest release |
| A deprecated profile (`CONTRIBUTING.md`, section 11.7) | yes, until it leaves |
| A retired profile | no: move to the replacement its notice names |

A fix ships as a new release that carries a new version of each affected runtime; the old version is withdrawn as described in
`docs/PROMOTION.md`.

## What the server does and does not protect

- **Access.** The server has no TLS. Releases from v0.1.4 on can require an API key: the launcher's site option
  `api_key_file` (or `--api-key-file` for `rexl3-serve`) makes every route except the health routes require
  `Authorization: Bearer <key>`, and the server refuses to listen on an address other than loopback without a key unless it is
  started with `--allow-keyless-network-bind`. The two-node profiles listen on the leader's network address and therefore need
  the key; a single-node profile listens on `127.0.0.1` and the launcher will not change that. The key keeps other clients out;
  it travels in clear text, so across a network you do not control use an SSH tunnel or a reverse proxy that terminates TLS.
  Releases before v0.1.4 have no API key: anyone who can reach their port can use the server.
- **Browsers.** The server sends no CORS headers and refuses cross-origin preflight requests. From v0.1.4 a server bound to
  loopback also answers only requests addressed to an IP address, `localhost`, the machine's own host name or a name given with
  `--allowed-host`, so that a web page whose host name was pointed at your machine cannot use it.
- **One trust domain.** Everyone who can use a server shares its prefix cache and its capacity. A client can learn that a prompt
  prefix was served before (`cached_tokens`, or the timing) and can occupy every slot. Do not share one server between people who
  must not learn that about each other.
- **Two-node groups.** The link between the two nodes carries every prompt as token ids, unencrypted. From v0.1.4 the leader
  sends nothing to a connection on the group port until it has identified itself as a rank, and a group started by the launcher
  also proves a per-launch group key at that rendezvous (HMAC-SHA256 over fresh nonces from both sides), so a process without
  the key cannot join. Ranks started by hand run without a key, and the frames after the rendezvous are neither encrypted nor
  authenticated. Releases before v0.1.4 do not authenticate the peer. Keep the link on a dedicated or firewalled network
  ([operator security notes](docs/SECURITY_NOTES.md)).
- **Request handling.** The request parser, tokenizer, chat-template renderer, image decoders and scheduler handle input from any
  client that reaches the port. Most of that code is safe Rust under `#![forbid(unsafe_code)]`. Three parts are not: the
  tokenizer's fast path, a vendored C and assembly library (`crates/server/csrc/toks`, called from
  `crates/server/src/tokenizer.rs`) that reads the text of every request, and the CUDA and model crates (device memory and the
  driver interface). `REXL3_DISABLE_TOKS=1` makes `rexl3-serve` use the Rust tokenizer instead.
- **Model files.** A pack is read by trusted code and is not hardened against a hostile author. The engine's fingerprint check
  tells you that a pack's configuration and tensor layout are ones this engine was validated with; it does not prove who made the
  files, and it does not cover the tokenizer, the chat template or the weight values. The launcher does check every file of a
  release's pack against the SHA-256 values pinned in `model.lock.json`. Do not change the lock, or point a site file at a model
  folder, to load files from a source you do not trust.
- **Release assets.** A release's bundles, engine binaries and approvals are tied together by hashes, and the approval's own hash
  is recorded in this repository's git tree at the release tag. Once releases carry them, each asset also has a signed
  attestation that ties it to the reviewed release commit (not to how it was built). How to check all of this is in the
  [operator security notes](docs/SECURITY_NOTES.md), section "Verify what you download".

## What this repository's pipeline protects

A runtime tree in git, and the release that carries the same bytes, must match a maintainer-reviewed approval. Hashes prove the
bytes did not change; they do not prove that a benchmark ran. The qualification evidence is produced and reviewed in the
development repository (`docs/PROMOTION.md`). The pipeline uses one secret, `DEV_ASSETS_TOKEN`, a fine-grained token that can
only read the contents of the private development repository; only the base-branch download step receives it, and `verify`
otherwise has read-only access.

Operator guidance (binding addresses, the API key, firewalling a two-node link, where data rests, verifying downloads) is in
[docs/SECURITY_NOTES.md](docs/SECURITY_NOTES.md).
