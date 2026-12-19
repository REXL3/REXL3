# Security notes for operators

How to run a released REXL3 recipe without exposing more than you mean to. The policy, the reporting channel and what the server
does and does not protect are in [SECURITY.md](../SECURITY.md). Where the bundle's own `docs/SETUP.md` gives a command or an
error name, it wins for that release.

Sections 1 to 3 describe releases from v0.1.4 on. Releases before v0.1.4 have no API key: run them only on loopback or on a
network where everyone who can reach the port may use the server.

## 1. Keep the API on loopback unless you need it elsewhere

A single-node profile listens on `127.0.0.1`, and the launcher refuses any other address for it. To use it from another machine,
tunnel over SSH instead of changing the address:

```bash
ssh -L 8889:127.0.0.1:8889 <user>@<your-gb10-host>     # then point the client at http://127.0.0.1:8889
```

Use the profile's own port (`./launch.sh print-command` shows it). Never forward the port from your router to the internet.

## 2. Use the API key whenever the port is reachable by others

The two-node profiles listen on the leader's network address and do not start without a key. A single-node profile accepts one
too; use it on a machine that other people log in to, because any local account can reach a loopback port.

- Make the key file readable by you only, and name it in the site file as `api_key_file` (two nodes: also
  `nodes.leader.api_key_file`). The bundle's `docs/SETUP.md` has the exact steps and error names.
- Clients send `Authorization: Bearer <key>`; OpenAI-compatible clients do this when given the key as their API key. The health
  routes (`/health`, `/health/live`, `/health/ready`, `/v1/health`) answer without it; everything else, `/metrics` included,
  needs it.
- The key is sent in clear text. On a network you do not control, put a reverse proxy in front that terminates TLS (and, if you
  want, adds its own limits), or use an SSH tunnel.
- `status`, `diagnostics` and `print-command` show only whether a key is configured, never the key. Do not paste the key file
  into a report.

## 3. Never expose these

- The group port of a two-node profile (`tp_port` in the site file) and the NCCL ports on the fabric interface.
- The admin port of `rexl3-router`, if you run the router.
- `/metrics` to people who should not see how the server is used.

## 4. Firewall the two-node link

The two nodes exchange every prompt, as token ids, over the fabric addresses in your site file. That traffic is not encrypted.

From v0.1.4, `./launch.sh start` draws a new group key for every start and hands it to each rank without putting it in a
command line, environment variable or log. The leader drops a connection to `tp_port` that does not identify itself as a rank
or does not prove that key, without ending the group's boot (`event=tp_connection_dropped` in the leader's log); the boot log of
each rank shows `event=tp_auth mode=hmac`. This keeps other processes out of the group. It does not protect the frames after the
rendezvous: a machine that can sit in the path on the fabric network can still read or change them. Ranks started by hand run
without a key (`mode=none`). Releases before v0.1.4 check only that both nodes run the same build and pack.

- Use a dedicated cable or a VLAN for the fabric addresses. Do not bridge or route that network to your LAN.
- On the leader, accept connections to `tp_port` only from the follower's fabric address, and NCCL's TCP ports only between the
  two fabric addresses. With nftables, for example (leader side, replace the placeholders):

  ```bash
  nft add rule inet filter input iifname "<fabric-interface>" ip saddr != <follower-fabric-address> drop
  ```

- A host firewall sees the TCP traffic (the group port and NCCL's bootstrap) but not the RDMA traffic, which the network card
  handles directly. Keeping RDMA away from other machines takes the physical or VLAN separation above.

## 5. One server, one group of people who trust each other

The prefix cache is shared by every client of a server: a client can tell from `cached_tokens` or the timing that a prompt prefix
was served before. Send `"prefix_cache": false` on a request that must neither use nor leave a cache entry. Serve people who must
not learn that about each other from separate servers.

## 6. Where data rests

- The server does not log prompts or replies.
- Ling-3.1 keeps prefix snapshots on disk under `$XDG_CACHE_HOME/rexl3/prefix/` (else `~/.cache/rexl3/prefix/`). From v0.1.4
  they are private to your account and are removed at a clean stop and at the next start; a process that is killed leaves them
  until that next start.
- Debug variables such as `REXL3_DEBUG_TOKENS` and the `REXL3_*_DUMP_*` and `REXL3_TP_TRACE` families write request content to
  logs or files. No released profile sets them. Never set them on a server other people use.

## 7. Run it as an ordinary user

`./launch.sh start` refuses to run as root; only `install-deps` uses `sudo`, for `apt-get`. Extract the bundle into a directory
that only you can write: anyone who can change the bundle can change what runs.

## 8. Limits that protect the machine

The defaults bound request size, parsing, tokenizing, image decoding and how long a request body may stall. Do not raise
`--max-body-mib`, `--max-total-request-mib` or the image limits on a machine that also holds a large model: a GB10 that runs out
of memory can hang until it is power-cycled. Raise the open-file limit of the server's account if many clients connect at once.

## 9. Packs, templates and cluster files

Load packs through the launcher, which checks every file against the hashes in the release's `model.lock.json`. The engine's own
check of a pack is a compatibility check, not proof of who made the files (SECURITY.md, "Model files"). Treat a pack, tokenizer,
chat template, site file or cluster file from anywhere else as you would a program from the same source: a cluster file names the
binary and the shell environment it runs.

## 10. Verify what you download

Do all three before you extract or run anything. Stop at the first mismatch: do not extract or run the files, download them
again, and if they still differ, report it as described in SECURITY.md.

**The install script.** From v0.1.4 a release also carries `rexl3-install.sh`, which runs steps 1 and 2 itself before it
installs anything. The README's install command checks the script's SHA-256 before running it. To check the script against the
same git-tree anchor as step 1 instead, compare it with the value the release manifest records for it:

```bash
curl -fsSL "https://raw.githubusercontent.com/REXL3/REXL3/$TAG/releases/$TAG/manifest.json" -o manifest.json
want=$(python3 -c 'import json,sys
print(json.load(open(sys.argv[1]))["engine"]["artifacts"].get("rexl3-install.sh",""))' manifest.json)
have=$(sha256sum rexl3-install.sh | cut -d' ' -f1)
[ -n "$want" ] && [ "$want" = "$have" ] && echo INSTALLER_OK || { echo "INSTALLER MISMATCH: stop"; exit 1; }
```

Read the script before you run it if you like; it does not use `sudo` and refuses to run as root. Releases before v0.1.4 have no install script: use the
three steps below.

**0. Unified runtime archive (when `runtime_assets` is in the manifest).** Releases whose manifest
carries `runtime_assets` ship every model's approval, bundle and wrapper source inside one
`rexl3-runtimes-$TAG.tar.gz` asset instead of per-model release files. Check the outer archive's
SHA-256 and byte length against `manifest.json` at the tag before extracting only your model's
`<runtime-id>-v<N>-approval.json` and `<runtime-id>-v<N>-bundle.tar.gz` members (as in section 4.4
of the user guide), then run steps 1–3 below:

```bash
curl -fsSL "https://raw.githubusercontent.com/REXL3/REXL3/$TAG/releases/$TAG/manifest.json" -o manifest.json
read -r RA_ARCHIVE RA_SHA RA_BYTES < <(python3 -I -c 'import json,sys
ra=json.load(open(sys.argv[1]))["runtime_assets"]; print(ra["archive"], ra["sha256"], ra["bytes"])' manifest.json)
echo "$RA_SHA  $RA_ARCHIVE" | sha256sum -c - && test "$(stat -c %s "$RA_ARCHIVE")" = "$RA_BYTES" && echo ARCHIVE_OK
```

**1. Check the approval against this repository's git tree.** Each release's manifest, committed at the release tag, records the
SHA-256 of every approval it ships. Tags in this repository cannot be moved or deleted, so this anchor does not travel with the
release assets. With `$TAG`, `$RUNTIME_ID` and the downloaded approval `$APPROVAL` as in the user guide (section 4.2):

```bash
curl -fsSL "https://raw.githubusercontent.com/REXL3/REXL3/$TAG/releases/$TAG/manifest.json" -o manifest.json
want=$(python3 -c 'import json,sys
m=[x for x in json.load(open(sys.argv[1]))["models"] if x["runtime_id"]==sys.argv[2]]
print(m[0]["approval_sha256"] if len(m)==1 else "")' manifest.json "$RUNTIME_ID")
have=$(sha256sum "$APPROVAL" | cut -d' ' -f1)
[ -n "$want" ] && [ "$want" = "$have" ] && echo APPROVAL_OK || { echo "APPROVAL MISMATCH: stop"; exit 1; }
```

**2. Check the bundle and the engine binaries against the approval.** The approval records the SHA-256 and size of the bundle and
of each engine binary. The user guide (section 4.3) and the README's install steps compare them; run those checks after step 1,
so that the hashes you compare against are the ones the repository recorded.

**3. Check the release attestation.**

> **Only for attested releases.** A maintainer-run workflow on `main`, `attest-release.yml`, signs an attestation for every
> asset of a published release. This step applies only to releases whose notes say their assets are attested; for any other
> release, steps 1 and 2 are the check.

With the GitHub CLI 2.51.0 or later (Ubuntu 24.04's own `gh` 2.45 has no `attestation` command; install a current release from
cli.github.com), for each downloaded asset:

```bash
gh attestation verify "$BUNDLE" -R REXL3/REXL3 \
  --signer-workflow REXL3/REXL3/.github/workflows/attest-release.yml \
  --source-ref refs/heads/main --deny-self-hosted-runners
```

Repeat it for the approval and each engine binary (or, for a release carrying `runtime_assets`,
verify the attestation on `rexl3-runtimes-$TAG.tar.gz` and each engine binary). Keep `--signer-workflow` and `--source-ref`: without them an attestation made
by any other workflow or branch of this repository would also pass.

What a passing check proves: that workflow, run from `main` on a GitHub-hosted runner, found these exact bytes on the published,
immutable release and matched each one to the SHA-256 that the reviewed release commit names for it. What it does not prove: how
the bytes were built. The engine binaries and archives are built and sealed on maintainer-operated GB10 machines, not on a
GitHub runner, so the attestation ties a file to the reviewed release, not to a build. A failure means the file is not the one
that release names: stop.

A complement that also works for releases from before attestations (GitHub CLI 2.75.0 or later) is GitHub's own immutable-release
attestation: `gh release verify-asset "$TAG" "$BUNDLE" -R REXL3/REXL3`. It proves the file is an asset of that release, not which
commit named it.
