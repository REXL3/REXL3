# REXL3 user guide

This guide takes you from an empty directory to a running, OpenAI-compatible model server on your own
NVIDIA GB10 (DGX Spark class) host, shows how to use it, and tells you what to do when something goes
wrong. It is written for testers and operators who did not build REXL3.

It is recipe-neutral. Everything that depends on the recipe you chose (its context window, port, model
size, which request switches it honours, its measured behaviour) is in that recipe's sealed tree: its
`profile.json`, `KNOWN_ISSUES.md` and `docs/` (inside the bundle you extract). Read this guide once,
then keep the recipe's `KNOWN_ISSUES.md` beside you.

> **Status: v0.1.6 is the latest release; v0.1.0 to v0.1.5 remain available.** The GitHub
> releases page names the exact tags; use the tag of the release that holds your model. Where this guide
> says "from v0.1.3" or "from v0.1.4", a recipe from an earlier release behaves as that release's notes
> describe.

## 1. How the documentation fits together

| Document | What it is for | Authority |
| --- | --- | --- |
| [README](../README.md) | Front page: what REXL3 is, the released models, the shortest path | What the project is |
| This guide | The whole journey: install, API cookbook, operations, troubleshooting | How to run any recipe |
| [docs/SERVER.md](SERVER.md) | The server's own options and routes | Starting `rexl3-serve` yourself |
| [docs/PROMOTION.md](PROMOTION.md) | How a recipe is sealed and promoted into this repository | Maintainers |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Rules for changing this repository | Contributors |
| The bundle's own `README.md`, `docs/SETUP.md`, `docs/TROUBLESHOOTING.md` | The exact command reference inside each release archive | **Wins over this guide** for that release |
| `KNOWN_ISSUES.md` in the bundle | What was and was not qualified, behaviour to expect | That recipe |
| `<runtime-id>-v<N>-approval.json` (a release asset) | Who approved which bytes, and the archive hashes | Identity of the release |
| [SECURITY](../SECURITY.md) | Reporting a vulnerability, the threat model | Security |

If this guide and the bundle disagree, follow the bundle and tell the maintainers (section 11).
The examples in this guide download with `curl` over HTTPS from the public release; they need no
GitHub account, login or GitHub CLI.

Conventions: commands are for Bash on the GB10 host unless said otherwise. `$TAG` is a release tag
such as `v0.1.3`. A line starting with `#` inside a code block is a comment.

## 2. Before you start

### 2.1 What you need

| Need | Detail |
| --- | --- |
| Host | An NVIDIA GB10 machine (DGX Spark class), **Ubuntu 24.04 on ARM64**. Another GPU, OS or architecture is not supported and `doctor` will say so. |
| GPU | Idle. One server per machine; the launcher refuses to start on a busy GPU (exit code 22). Close other GPU workloads first. |
| Memory and disk | See the recipe's sheet and `KNOWN_ISSUES.md`: model size, and the free space the download needs. A recipe can need most of the machine's memory, so do not run other large workloads beside it. |
| Driver and packages | From v0.1.3: an NVIDIA 580-branch driver, build 580.142 or later, and for a two-node recipe `libnccl2` 2.30.7 or later, the same version on both nodes. `install-deps` installs what is missing; section 4.5 says how versions are judged. |
| Privileges | A normal user with `sudo` available **for system packages only**. Never run `./launch.sh start` or the whole launcher as root; it refuses. |
| System services | systemd 255 or newer with cgroup v2 and a working login user manager (the installer checks). |
| Network | Outbound HTTPS to GitHub (the release) and Hugging Face (the model), and to the Ubuntu and NVIDIA package repositories. |
| GitHub access | None to install: the repository and its releases are public, and the examples here download with `curl`, `python3` and coreutils, which Ubuntu 24.04 has. Anyone can open an issue or a discussion (section 11). |
| Time | Plan for the model download (size is in the recipe docs) and a first start that verifies every model file. The launcher gives no fixed start-up time because it depends on disk and network. |

### 2.2 What the launcher will and will not do

- It installs only the pinned system packages and a private Python environment, after you pass `--yes`.
  `--yes` is **not** consent to download a model.
- It downloads the model only when you pass `--accept-model-download`, shows how much it will fetch and
  where it goes, and verifies every file against the release's lock before use.
- It never reboots the machine and never changes the GPU driver unless you pass the separate
  `--allow-driver-change` flag after agreeing it with your administrator.
- It starts the server as your user. A single-node profile binds `127.0.0.1` only, and the launcher
  refuses any other address for it. A two-node profile binds the HTTP API to the leader's `address`
  from your site file. From v0.1.4 it needs an API key (`api_key_file`) and does not start on a network
  address without one; there is no TLS, so keep both nodes on a private network or firewall the port
  (section 9).
- It stops only the process it started. It never uses a broad kill.
- It stays attached to your terminal while serving (`start` is a foreground command).

## 3. Quick start

For a single-node recipe, run this. It downloads the release's install script, checks its SHA-256
against the value the v0.1.6 release notes list for `rexl3-install.sh` under "Assets and checksums"
(for a later release, put in the value its notes list), and only then runs it. If `sha256sum` prints
`FAILED`, the script does not run. Releases before v0.1.4 do not carry the script; use section 4.4.
Section 4.2 says what the script checks; to read it first, run the `curl` line alone, open the file,
then run the rest.

```bash
TAG=v0.1.6
RUNTIME_ID=<runtime-id>                  # from the model table, e.g. qwen38-27b-dflash2-exl3-4.00
curl -fsSLO --proto '=https' "https://github.com/REXL3/REXL3/releases/download/$TAG/rexl3-install.sh" &&
  echo "5191e99989ca71892bb40fc88250dedb0c0280af679986acce8f9c37d3be0386  rexl3-install.sh" | sha256sum -c - &&
  bash rexl3-install.sh --tag "$TAG" --runtime-id "$RUNTIME_ID"
```

Then, if it printed `INSTALLED`:

```bash
cd "$HOME/rexl3/$TAG/$RUNTIME_ID"
./launch.sh --yes install-deps          # system packages and a private Python environment
./launch.sh doctor                      # read-only checks; must exit 0
./launch.sh print-command               # what will run, including the profile's --port
./launch.sh --yes setup --accept-model-download   # downloads and verifies the model
./launch.sh --yes start                 # foreground; leave this terminal open
```

In a second terminal:

```bash
PORT=<port>                                          # the --port that print-command showed
curl -s http://127.0.0.1:$PORT/v1/models
```

The rest of this guide explains each step, what success looks like, and what to do when it does not.
If a recipe has more than one profile, add `--profile <name>` to `setup`, `start`, `status`, `logs`,
`stop` and `verify`, and read section 4.6.

## 4. Step by step

### 4.1 Choose a release tag

The [README](../README.md) lists the released models and their status. The GitHub releases page
has the exact tags; the first was `v0.1.0`. Releases are immutable: a fix is a new version, never
an edit. Pick the version a maintainer told you to test.

### 4.2 Download the release

The install script (section 3) does sections 4.2 to 4.4 for you, in this order, and stops at the
first failed check: it refuses to run as root, and refuses a destination (or its `.release` folder)
that already exists; reads `v<N>` and the approval's SHA-256 from the release manifest at the tag;
checks the approval against that SHA-256, then its runtime id, version and bundle member list; checks
the bundle and each engine binary (size and SHA-256); extracts only plain files that the approval
lists, each with its SHA-256, size and mode; places each binary with mode 0755; and only then moves
the tree to `~/rexl3/<tag>/<runtime-id>` (or `--dest DIR`), keeping the approval, manifest and bundle
archive in `<runtime-id>.release/` beside it. It exits 2 on a usage error, 3 when it runs as root, a
tool is missing (`curl`, or Python 3.11 or later) or the destination exists, 4 when a download fails
and 5 when a check fails, and on any failure it removes what it downloaded. It never uses `sudo` and
does not check the host's operating system, machine type or GPU (the launcher's `install-deps` and
`doctor` do). The rest of this section, and sections 4.3 and 4.4, describe the same steps by hand, for
a host where you cannot run the script.

A release holds the assets of **every** model in it. For each model there is an approval record,
`<runtime-id>-v<N>-approval.json`, and a runnable bundle, `<runtime-id>-v<N>-bundle.tar.gz`. The
bundle ships without its engine binaries (`bin/rexl3-serve`, and `bin/rexl3-cluster` for a two-node
recipe): they are assets of the same release, named in the approval's `engine_binaries`. The
`-source.tar.gz`, `-engine-source.tar.gz` and `-evidence.tar.gz` archives with the same prefix are not
needed to run a model. A release may publish the engine source once for all its models, as
`rexl3-engine-source-<X.Y.Z>-<8hex>.tar.gz`, in place of one `-engine-source.tar.gz` per model; the
release notes list it under "Assets and checksums". A release may also keep its `-evidence.tar.gz`
archives off the release page; its notes then say so and give each archive's sha256. A release whose
manifest carries `runtime_assets` packs every model's approval, bundle and wrapper source into one
`rexl3-runtimes-<tag>.tar.gz` asset instead of publishing three files per model; `rexl3-install.sh`
and the manual route below handle both layouts automatically.

`<runtime-id>` is the prefix of your model's asset names on the release page (the
[README](../README.md) lists the runtime ids). `v<N>` is that model's version in the release. The
release manifest in this repository at the tag, `releases/<tag>/manifest.json`, gives both, with the
SHA-256 of each model's approval (`approval_sha256`). The manual route (section 4.4) reads `v<N>` and
that SHA-256 from the manifest at
`https://raw.githubusercontent.com/REXL3/REXL3/$TAG/releases/$TAG/manifest.json`, then downloads each
asset from `https://github.com/REXL3/REXL3/releases/download/$TAG/<asset name>` with plain `curl`, into
a fresh directory each time. Never use a latest-release redirect. The `bundle.archive` field inside the
approval is the archive's name when the bundle was built, not the asset's name on this release, so
never use it to find a file.

### 4.3 Verify before you extract

Each file is checked against a SHA-256 before it is used, in this order:

1. when the manifest carries `runtime_assets`, the unified `rexl3-runtimes-<tag>.tar.gz` archive against `runtime_assets.sha256` and `runtime_assets.bytes` in the manifest at the tag, before extracting only your model's `<runtime-id>-v<N>-approval.json` and `<runtime-id>-v<N>-bundle.tar.gz` members;
2. the approval against `approval_sha256` in the manifest at the tag;
3. the bundle against `bundle.sha256` in the approval (its size is `bundle.bytes`);
4. each engine binary against its `sha256` in the approval's `engine_binaries` (and `bytes`).

The manual route (section 4.4) runs `sha256sum -c` for each, inside a `set -euo pipefail` subshell,
so a mismatch stops it before anything is extracted or made executable. To look at the values yourself
in the download directory:

```bash
python3 -c 'import json,sys;b=json.load(open(sys.argv[1]))["bundle"];print(b["sha256"], b["bytes"])' approval.json
sha256sum approval.json bundle.tar.gz; stat -c %s bundle.tar.gz
```

If a hash or a size differs, **stop**: do not extract or run anything, download again into a new
directory, and if it still differs report it (section 11). The bundle's `README.md`, section "Download
and verify before extracting", shows a stricter verify-and-extract program (it also rejects links,
path traversal and duplicates before writing anything). As sealed in v0.1.0 to v0.1.3 it cannot be
used with them, even after renaming the downloaded files: it expects assets named `approval.json` and
the approval's `bundle.archive`, and it checks for approval schema version 1, while released approvals
are version 2. Use the install script (section 3) or the manual route (section 4.4) instead.

### 4.4 Extract

The install script, or the manual route below, extracts the verified bundle into a new directory,
installs each verified engine binary at the path the approval gives it (`bin/...`) with mode 0755, and
only then moves the tree to `$HOME/rexl3/$TAG/$RUNTIME_ID`. It refuses a destination that already exists. `install-deps` refuses a
bundle whose engine binary is missing, so do not skip that step.

Use a new directory for every version. Never extract over a bundle that is running. Keep the download
directory (the bundle and its approval file): you need them for updates, rollback and bug reports.

**Manual route.** Without the install script, paste this block whole. It runs in a subshell, so the
first failed check (`sha256sum` prints `FAILED`) stops it without closing your terminal, and nothing is
placed in the install directory until every check has passed:

```bash
TAG=v0.1.6
RUNTIME_ID=<runtime-id>                  # from the model table, e.g. qwen38-27b-dflash2-exl3-4.00
( set -euo pipefail                      # a subshell: a failed check stops it here, not your shell
BASE="https://github.com/REXL3/REXL3/releases/download/$TAG"
DEST="$HOME/rexl3/$TAG/$RUNTIME_ID"; test ! -e "$DEST"   # install each version into a new directory
get() { curl -fsSL --proto '=https' --proto-redir '=https' -o "$2" "$1"; }
DL=$(mktemp -d "$HOME/rexl3-dl.XXXXXX"); cd "$DL"; echo "downloads kept in $DL"
# 1. The release manifest at the tag names your model's version and its approval's SHA-256
get "https://raw.githubusercontent.com/REXL3/REXL3/$TAG/releases/$TAG/manifest.json" manifest.json
PICK=$(python3 -I -c 'import json,sys
doc = json.load(open(sys.argv[1]))
[m] = [m for m in doc["models"] if m["runtime_id"] == sys.argv[2]]
ra = doc.get("runtime_assets") or {}
print(m["version"], m["approval_sha256"], ra.get("archive", "-"), ra.get("sha256", "-"), ra.get("bytes", 0))' manifest.json "$RUNTIME_ID")
read -r N SHA RA_ARCHIVE RA_SHA RA_BYTES <<<"$PICK"
if [ "$RA_ARCHIVE" != "-" ]; then
  # Unified layout: verify the outer archive against manifest.runtime_assets, then extract only the two named members
  get "$BASE/$RA_ARCHIVE" "$RA_ARCHIVE"
  echo "$RA_SHA  $RA_ARCHIVE" | sha256sum -c -
  test "$(stat -c %s "$RA_ARCHIVE")" = "$RA_BYTES"
  python3 -I -c 'import pathlib,sys,tarfile
arch, ap, bun = sys.argv[1], sys.argv[2], sys.argv[3]
want = {ap: "approval.json", bun: "bundle.tar.gz"}
got = set()
with tarfile.open(arch, "r:gz") as tar:
    for m in tar:
        if m.name in want:
            assert m.type == tarfile.REGTYPE and m.mode == 0o644 and not m.pax_headers and m.name not in got
            pathlib.Path(want[m.name]).write_bytes(tar.extractfile(m).read())
            got.add(m.name)
assert got == set(want)' "$RA_ARCHIVE" "$RUNTIME_ID-$N-approval.json" "$RUNTIME_ID-$N-bundle.tar.gz"
else
  get "$BASE/$RUNTIME_ID-$N-approval.json" approval.json
  get "$BASE/$RUNTIME_ID-$N-bundle.tar.gz" bundle.tar.gz
fi
echo "$SHA  approval.json" | sha256sum -c -
# 2. The bundle's SHA-256 must equal bundle.sha256 in the approval, before anything is extracted
python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["bundle"]["sha256"]+"  bundle.tar.gz")' approval.json | sha256sum -c -
# 3. Each engine binary the approval names (the bundle ships without bin/), checked the same way
python3 -I -c 'import json,sys
for p, i in json.load(open(sys.argv[1]))["engine_binaries"].items(): print(i["asset"], i["sha256"], p)' approval.json > binaries.txt
while read -r asset sha path; do get "$BASE/$asset" "$asset"; echo "$sha  $asset" | sha256sum -c -; done < binaries.txt
# 4. Extract, place each binary at its path with mode 0755, then move the tree into place
mkdir tree; tar -xzf bundle.tar.gz -C tree
while read -r asset sha path; do install -D -m 0755 "$asset" "tree/$path"; done < binaries.txt
mkdir -p "$(dirname "$DEST")"; mv -T tree "$DEST"; echo "INSTALLED in $DEST" )
```

### 4.5 Install the dependencies, then run `doctor`

```bash
./launch.sh --yes install-deps
./launch.sh doctor
```

`install-deps` installs the pinned system packages (this is where `sudo` is used) and builds a private,
hash-pinned Python environment. It does not download a model and does not start anything.

`doctor` is read-only. Exit 0 means the platform, packages and bundle integrity checks passed (including
the native engine binary, whether it ships in the bundle or is placed from a release asset named by
`approval.json`). It does **not** prove there is enough disk space, that the GPU is idle, that the port
is free, or that inference works; those are checked later with their own error tokens (section 8).

**How host versions are judged (from v0.1.3).** Each recipe's `dependencies.lock.json` states a tested
floor and the versions the release was qualified on, and the launcher accepts a later version of the
same line with a warning. A routine `apt upgrade` does not stop it.

- **NVIDIA driver:** any 580-branch build from 580.142 is accepted. A build after 580.178.04, the highest
  that v0.1.3 was qualified on, prints `DRIVER_NOT_YET_QUALIFIED`. `libnvidia-compute-580` and
  `nvidia-utils-580` must be the same build. Another branch (570 or 590) or a build below 580.142 is
  refused.
- **CUDA runtime, cuBLAS and NCCL packages:** a later version of the same major version prints
  `DEPENDENCY_NOT_YET_QUALIFIED`. A two-node recipe needs `libnccl2` 2.30.7 or later on major version 2,
  the same version on both nodes: upgrade both together, or hold the package on both. A package on
  `apt-mark hold` counts as installed.
- **The libraries the engine binary loaded:** a newer CUDA runtime, driver CUDA version or cuBLAS of
  the same major version prints `NATIVE_NOT_YET_QUALIFIED`.
- **A pending restart** prints `REBOOT_PENDING`.

These four are warnings: the command continues and can still exit 0. Results on a version newer than
the qualified ones are not covered by the release's qualification evidence, so name your versions when
you report a problem. `doctor` prints `host_policy`, `dependency_qualification` and `host_versions`.
Section 8 lists what is still refused. A recipe from v0.1.1 or v0.1.2 pins one exact driver build
instead; section 8 has its row too.

### 4.6 Profiles and print-command

A recipe can offer several profiles (for example different context windows or topologies). The
bundle's `README.md` lists them. To see exactly what a profile will run, without starting anything or
downloading:

```bash
./launch.sh print-command --profile <profile-name>
```

Omit `--profile` to use the recipe's default profile. A **two-node** profile needs a site file that
names both machines and cannot be started by a single-node command; the bundle's `docs/SETUP.md` has
the site format. Do not edit a sealed profile to change its flags.

### 4.7 Download and verify the model

```bash
./launch.sh --yes setup --accept-model-download    # add --profile <name> if the recipe has several
./launch.sh verify                                 # re-check without downloading
```

`--yes` (before the command) approves routine package checks only; it is never consent to download a
model, which is why `--accept-model-download` is separate. `setup` shows the remaining bytes and the
destination, fetches only the locked repository revision and files, and verifies every file's size and
hash. An interrupted download resumes at the same pin. Models live under
`${XDG_DATA_HOME:-$HOME/.local/share}/rexl3/<runtime-id>/models/<role>/<revision>/` (`<role>` is `target`
or `draft`); nothing is stored in the bundle. If you already
have the model files, a single-node profile may allow an existing directory through a site file (see
the bundle's `docs/SETUP.md`); the launcher then verifies it read-only and never repairs or downloads
into it.

If a download needs credentials, set `HF_TOKEN` in your environment. Never put a token in a command
line, a URL or a site file, and never paste one into a bug report.

### 4.8 Start

```bash
./launch.sh --yes start                            # --profile <name> if needed
```

`start` stays in the foreground. It verifies the files, launches the server, and reports `READY` only
after the server answers its health check, lists the expected model, and completes a real chat request
(and a streaming one when the profile enables it). An unrelated server that happens to be healthy
cannot satisfy this check. Ctrl-C, a terminal hang-up or `SIGTERM` stops the server it started.

To wait for readiness from a script, poll `./launch.sh status`: exit 0 means verified ready, exit 24
means not ready (stopped, preparing, starting or failed). Do not treat a timeout as success.

### 4.9 Check that it works

From a second terminal on the same host (a single-node server listens on `127.0.0.1` only):

```bash
PORT=<port>                                        # the profile's --port (print-command shows it)
BASE=http://127.0.0.1:$PORT/v1
curl -s $BASE/models | python3 -m json.tool
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:$PORT/health/ready   # 200 ready, 503 loading or draining
```

Each profile pins its own port, and two recipes can pin the same port, so take it from `print-command`
and never assume one; `start` refuses a port another process holds (`PORT_OCCUPIED_OR_UNAVAILABLE`).
For a two-node profile, use the leader's address in place of `127.0.0.1` (and read section 9 first).

`/v1/models` shows the model **id to use in requests**, `max_model_len` (the effective limit you must
stay within) and `configured_max_model_len` (the ceiling the profile asked for). Use the id it prints;
do not use the Hugging Face repository name.

## 5. Using the server

The server speaks the OpenAI chat-completions protocol. Point any OpenAI-compatible client at
`http://127.0.0.1:<port>/v1` with an API key: the key from your `api_key_file` if you configured one (from v0.1.4),
otherwise any non-empty value (a server without a key does not check it).

### 5.1 A first request

```bash
curl -s $BASE/chat/completions -H 'content-type: application/json' -d '{
  "model": "<id from /v1/models>",
  "messages": [{"role": "user", "content": "In two sentences, what is a hash table?"}],
  "max_tokens": 512
}' | python3 -m json.tool
```

Read `choices[0].finish_reason`: `stop` means the model finished; `length` means it was cut off by
`max_tokens` or by the context window, so the answer is incomplete. Reasoning models can spend their
whole budget thinking: if `content` is empty and `finish_reason` is `length`, raise `max_tokens` or
lower the reasoning effort (section 5.3). Always set `max_tokens` yourself.

### 5.2 Streaming

Add `"stream": true` for server-sent events: each `data:` line holds a JSON chunk and the stream ends
with `data: [DONE]`. Add `"stream_options": {"include_usage": true}` to receive a final chunk with
token counts. Treat a stream that ends without `[DONE]` as incomplete.

### 5.3 Thinking (reasoning)

Recipes that reason return their thinking separately: `message.reasoning_content` (streaming:
`delta.reasoning_content`) holds the thinking and `message.content` holds the answer. Two
`chat_template_kwargs` fields control it:

```json
{"chat_template_kwargs": {"enable_thinking": false}}
{"chat_template_kwargs": {"reasoning_effort": "low"}}
```

Set the effort **by name inside `chat_template_kwargs`**: every recipe that offers an effort accepts
it there. Some recipes also accept a top-level `"reasoning_effort"` field, but template-driven families
(GLM, for example) refuse it with HTTP 400, so do not rely on it. Level names differ per recipe, and
numbers are refused. A recipe can also ignore `enable_thinking` (a model that always thinks).

Whether a request thinks when it names neither depends on the recipe and server build; `GET /v1/models`
reports the reasoning controls and level names the recipe exposes, and the recipe's `KNOWN_ISSUES.md`
states the default. On Qwen3.8-Flash-Next, Nemotron-3.5-Super-VL and MiniCPM-V-4.7 a request that names
neither does **not** think, although their chat templates would; to turn thinking on, send it in
`chat_template_kwargs`. For Qwen3.8-Flash-Next and Nemotron-3.5-Super-VL (their qualification runs sent
both fields):

```json
{"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "xhigh"}}
```

For MiniCPM-V-4.7, whose template has no effort level:

```json
{"chat_template_kwargs": {"enable_thinking": true}}
```

Ling-3.1-Flash-1019 thinks by default from v0.1.3: a request that names neither field is served as if
it sent `enable_thinking: true`, the reasoning comes back in `reasoning_content`, and its tokens count
against `max_tokens`. With thinking turned off, this model still writes reasoning text and a stray
`</think>` into the answer (a known issue of the recipe), so leave it on. In v0.1.1 and v0.1.2 the same
recipe does not think unless asked. GLM-5.3-Flash always thinks: `enable_thinking: false` has no effect,
and the response says so in the `X-Rexl3-Note` header. To lower its thinking, send
`chat_template_kwargs: {"reasoning_effort": "low"}`.

Thinking uses context and time: a long thought plus a long answer must fit `max_model_len`.

### 5.4 Sampling, seeds and repeatable output

`temperature`, `top_p`, `top_k` and `min_p` are honoured. If you send none, the server uses the values
in the recipe's `generation_config.json` when it has one, otherwise temperature 1.0, top_p 0.95 and
top_k 20. `top_k` of 0 or -1 means "no cutoff" but the engine considers at most 56 candidates, so any
larger value is capped at 56. `stop` sequences are honoured. `max_tokens` and `max_completion_tokens`
both set the output limit.

**Identical requests give identical replies unless you send a `seed`.** With no `seed` the server
derives its random numbers from the conversation, so the same prompt at a non-zero temperature returns
the same text every time. To get varied replies, send a different integer `seed` per request; to
reproduce one, resend its seed. For strictly repeatable output set `temperature` to 0.

### 5.5 Long prompts, context and the prefix cache

The prompt, the thinking and the answer together must fit `max_model_len`. A request that cannot fit is
refused with HTTP 400 and error code `context_length_exceeded`; it is not truncated. A very long prompt
is processed in one go before the first token appears, so expect a long wait before the first token on
a large input (the recipe's `KNOWN_ISSUES.md` gives the measured prompt speed).

The server keeps the state of earlier prompts and reuses a shared beginning, so a follow-up turn that
repeats earlier messages is much cheaper than the first. The response's
`usage.prompt_tokens_details.cached_tokens` shows how many prompt tokens were reused. Keep the start of
your conversation byte-identical between turns to benefit. Send `"prefix_cache": false` on a request to
bypass the cache (for example to compare). Speculative decoding is automatic; when it ran, `usage.spec`
reports drafted and accepted token counts.

### 5.6 Tools (function calling)

Send OpenAI-style `tools`, with `tool_choice` either `"auto"` (default) or `"none"`. The model returns
`tool_calls`; run them yourself and send the results back as `tool` messages. Limits: at most 64 tools
per request (more returns HTTP 413), and `tool_choice` of `"required"` or a named function is refused
with HTTP 400. Some client libraries add `parallel_tool_calls` automatically. From v0.1.3 the server
accepts it: `true`, null or absent returns every call the reply makes, and `false` ends the reply at
its first complete tool call. Earlier releases refuse the field with HTTP 400, so turn it off in the
client there. A tool turn that returns no calls is a normal answer, not an error; do not
synthesise a call.

### 5.7 Images

Recipes that accept images take them inline, as base64 in a data URI, in a message content part:

```json
{"role": "user", "content": [
  {"type": "text", "text": "What colour is the large shape?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,<...>"}}]}
```

Remote image URLs are not fetched by default. The bundle's own examples use a 256 by 256 pixel image;
much smaller test images have been misread, so do not judge image support from a tiny picture. The
recipe's `KNOWN_ISSUES.md` says whether images are supported. A recipe started without vision refuses
image parts. Video is not a capability of any released profile (`capabilities.video` is `false`
in every `profile.json`), so treat it as unsupported; audio is refused by every recipe today.

### 5.8 Concurrency

A recipe runs a fixed number of **slots** (the profile lists them). Requests beyond the slots wait in a
queue and complete in turn; a full queue is answered with HTTP 429, and a request that waits too long
with HTTP 503 `server_overloaded` and a `Retry-After` header. More slots does not mean more speed: the
GPU is shared, so aggregate throughput rises slowly while each stream slows down. For the fastest single
answer use one request at a time.

### 5.9 Health, metrics and errors

| Endpoint | Meaning |
| --- | --- |
| `GET /health/ready` | 200 only while the engine is up and healthy; 503 while loading, draining or failed |
| `GET /health/live` | 200 while the process is up |
| `GET /v1/models` | Model id, effective and configured window, reasoning controls |
| `GET /metrics` | Prometheus text: request counts, queue, prefix-cache and speculation counters |

| HTTP | Typical cause | What to do |
| --- | --- | --- |
| 400 | An unsupported field, or `context_length_exceeded` | Read the JSON `error.message`; remove the field or shorten the request |
| 404 | Unknown model id or route | Use the id from `/v1/models` and a path under `/v1` |
| 413 | More than 64 tools | Send fewer tools |
| 429 | The queue is full | Back off and retry |
| 503 | Not ready, shutting down, or `server_overloaded` | Wait for `/health/ready`; retry after the `Retry-After` delay |

### 5.10 Not supported

Refused by name with a 400, so you can find them quickly: `n` other than 1, `tool_choice` `required`
or a named function, `parallel_tool_calls` before v0.1.3 (section 5.6), per-token output `logprobs`
(and, from v0.1.4, `logprobs` or `top_logprobs` on `/v1/completions` without an explicit
`prompt_logprobs`), video and audio input, remote image URLs, and fine-tuned or alternative model ids.
Before v0.1.4 also `response_format` of `json_object` or `json_schema`, `logit_bias` and non-zero
`presence_penalty`, `frequency_penalty` or `repetition_penalty`. From v0.1.4 chat completions serve
both JSON formats, and the penalties and `logit_bias` are applied exactly where `GET /v1/models` lists
them under `sampling`; a runtime that cannot apply one still refuses it by name. There is no TLS and no multi-model routing,
and before v0.1.4 there is no authentication (from v0.1.4 see `api_key_file`, section 9).

## 6. Day-to-day operation

```bash
./launch.sh status                         # JSON; exit 0 = ready, 24 = not ready
./launch.sh logs --lines 80 --no-follow    # a bounded tail (1 to 1000 lines)
./launch.sh stop                           # stops only the server this bundle started; exit 0 or 24
./launch.sh diagnostics                    # a sanitized report you can share (review it first)
```

Use the **same bundle, profile and site** for `status`, `logs` and `stop` as for `start`. `start`
must stay running: close the terminal and the server stops (a normal drain), so use `tmux`, `screen`
or your own service manager if you need it to survive a logout. The launcher does not install a service
of its own.

**Exit codes of `stop` (from v0.1.3).** `stop` waits for the server's graceful stop. Exit 0 with
`STOPPED` is a clean stop. If the server does not finish in time, the launcher kills it, prints
`STOPPED_FORCED` and exits 24, and `diagnostics` records `forced_stop: true`. The server has stopped
in both cases, so a script should not treat exit 24 with `STOPPED_FORCED` as a failure to stop.

**Where files are.** The bundle is the directory you extracted. Models and runtime state are under
`${XDG_DATA_HOME:-$HOME/.local/share}/rexl3/`. Do not delete the state tree or the model cache as a
shortcut. If a launcher was killed and `start` refuses with an ownership error, run `stop` with the
original bundle and profile first, and `reset-state` only after you have proved no server process
remains.

**Updating and rolling back.** From v0.1.6 on, `rexl3-update.sh` installs a release or the latest `main`, switches
between installed versions and goes back; "Stay up to date" in the [README](../README.md) shows the commands. A
profile that is going to leave stays in releases for at least one release and 30 days after its notice. Meanwhile the
updater names it, its date and what to use instead, and it asks before a switch would lose one that ran on your
machine. The last release that holds it stays installable. By hand,
treat a new version as a new installation: stop the old bundle, extract
the new archive into a **new** directory after verifying it (section 4.3), repeat 4.5 to 4.9, and keep
the old bundle and its approval file so you can roll back by launching the old exact artifact the same
way. Never extract over a running bundle and never copy verification records between versions.

## 7. Performance expectations

The recipe's `KNOWN_ISSUES.md` gives measured speed for that recipe on a GB10: prompt speed (tokens per
second while reading your prompt) and generation speed. Remember what moves them:

- The first token of a long prompt waits for the whole prompt; a cached beginning skips that work.
- Generation speed is for one stream; concurrent streams share it (section 5.8).
- Thinking models spend generation time before they answer.
- Another process on the GPU or a low-memory host slows everything and can make the launcher refuse.
- Measured numbers describe the release's own test machine and conditions; yours can differ.

## 8. Troubleshooting

Start with `./launch.sh doctor`, then `./launch.sh status` and `./launch.sh logs --no-follow`. The
launcher prints an error **token** in capitals; the table lists the common ones and the bundle's
`docs/TROUBLESHOOTING.md` has the full list.

| Exit code | Meaning |
| --- | --- |
| 0 | Succeeded (`status`: verified ready) |
| 2 | Bad usage, an unsupported option, profile or site, or an incomplete profile |
| 20 | A dependency or privilege is missing or at a refused version, a restart is required (`REBOOT_REQUIRED` after a run that changed the driver packages, or `DRIVER_MODULE_MISMATCH`), or model-download consent is missing. From v0.1.3 a restart that is only pending is the warning `REBOOT_PENDING`, not this exit |
| 21 | Unsupported platform or GPU, or an unapproved environment override |
| 22 | A conflict: busy GPU or port, too little model disk, an unsafe path, or a stale process identity |
| 23 | Integrity failure: the bundle, native files or model do not match their locks |
| 24 | Readiness or runtime failure, `status` reporting not ready, or (from v0.1.3) `stop` that had to kill the server (`STOPPED_FORCED`) |
| 130 | Interrupted |

| What you see | Likely cause | What to do |
| --- | --- | --- |
| `UNSUPPORTED_OS`, `UNSUPPORTED_ARCH`, `UNSUPPORTED_GPU` | Not Ubuntu 24.04 ARM64 on a GB10 | Use a supported host |
| `RUN_AS_NORMAL_USER` | You ran `start` as root or with `sudo` | Run as your normal user; only the installer uses `sudo` |
| `DRIVER_NOT_YET_QUALIFIED`, `DEPENDENCY_NOT_YET_QUALIFIED`, `NATIVE_NOT_YET_QUALIFIED`, `REBOOT_PENDING` (from v0.1.3) | Warnings, not failures: the host has a driver build, package or CUDA library newer than the versions the release was qualified on, or a restart is pending | Nothing is required; the command continues. Results on such a version are not covered by the release's qualification evidence. Restart when convenient after `REBOOT_PENDING` |
| `SYSTEM_DEPENDENCY_VERSION_MISMATCH` (exit 20) | In a v0.1.3 recipe: a package is below its tested floor, on another major version, or an NCCL build for another CUDA major version; or the driver is not a 580-branch build at or above 580.142; or the two driver packages are different builds | Run `./launch.sh install-deps`, or install an accepted version with the host package manager; the message names what is accepted |
| `DRIVER_PACKAGE_UNAVAILABLE` (exit 20, from v0.1.3) | The driver package `install-deps` would install is no longer offered by your package repositories | Install any 580-branch build at or above 580.142 with the host package manager, reboot, and rerun `./launch.sh doctor` |
| `DRIVER_MODULE_MISMATCH` (exit 20, from v0.1.3) | The NVIDIA driver was upgraded without a restart, so the loaded kernel module is not the installed build | Restart the host; the launcher never reboots |
| `DRIVER_VERSION_MISMATCH_ACROSS_RANKS`, `DEPENDENCY_VERSION_MISMATCH_ACROSS_RANKS`, `NATIVE_VERSION_MISMATCH_ACROSS_RANKS` (from v0.1.3) | The two nodes of a two-node profile have different driver, package or CUDA library versions. Each node alone may be accepted; the pair is not | Install the same version on both nodes |
| A v0.1.1 or v0.1.2 recipe: `install-deps` or `doctor` exits 20 on `libnvidia-compute-580` or `nvidia-utils-580` | Those recipes pin the NVIDIA driver packages at exactly `580.173.02-0ubuntu0.24.04.1`; a host whose packages have moved past that build is refused, and `setup` and `start` refuse with it | Use the v0.1.3 version of the recipe. Otherwise see "Known issues" in the [v0.1.1 release notes](../releases/v0.1.1/NOTES.md): they give a single-node workaround (it skips the launcher's checks and is outside the release's qualification evidence); two-node profiles have none in those releases |
| `STOPPED_FORCED` from `stop` (exit 24, from v0.1.3) | The server did not finish its graceful stop in time and the launcher killed it | The server has stopped. `diagnostics` records `forced_stop: true` and the server's exit code (section 6) |
| `MODEL_DOWNLOAD_APPROVAL_REQUIRED` | The model is missing and you did not consent | Review the size, then add `--accept-model-download` |
| `INSUFFICIENT_MODEL_DISK` | Not enough free disk for the remaining download | Free space, then rerun `setup`; partial files already count |
| `MODEL_DOWNLOAD_FAILED` | Network or access problem | Restore access, rerun `setup`: it resumes at the same pin |
| `MODEL_REVISION_NOT_FOUND` (v0.1.4 bundles), or `MODEL_DOWNLOAD_FAILED` at the same file on every retry | The pack's Hugging Face repository no longer has the revision the lock pins | Do not edit the lock. Follow 8.1 |
| `MODEL_INTEGRITY`, hash or fingerprint mismatch | Corrupt or changed model files | Stop. Do not edit hashes. Keep the evidence and report it |
| `PORT_OCCUPIED_OR_UNAVAILABLE`, `GPU_LOCK_BUSY`, `GPU_BUSY_OR_IDLE_PROBE_FAILED` | Another process owns the port or GPU | Stop that workload yourself; the launcher never kills others |
| `READINESS_TIMEOUT` or a smoke failure | The server did not become healthy in time | Run `logs --no-follow` and `diagnostics`; let cleanup finish; report |
| `RUNTIME_BUSY`, `STALE_OR_REUSED_PID_REFUSED` | A previous launch was killed without cleanup | `stop` with the original bundle and profile; `reset-state` only after nothing remains |
| `finish_reason: length` or empty `content` | Output budget used up, often by thinking | Raise `max_tokens` or lower reasoning effort (5.3) |
| HTTP 400 on an unfamiliar field | An unsupported request field (5.10) | Read `error.message` and remove the field |
| The client cannot connect | Wrong host or port, or the server is not ready | Check `status`, `/health/ready`, and the profile's port; a single-node server is loopback-only, a two-node server listens on the leader's address |


### 8.1 The locked model revision is gone

A recipe downloads each pack at the exact commit its `model.lock.json` pins. If the pack's repository on
Hugging Face is rewritten later, that commit disappears and every fresh `setup` fails: bundles from
v0.1.4 stop with `MODEL_REVISION_NOT_FOUND`, which names the repository and revision; earlier bundles
stop with `MODEL_DOWNLOAD_FAILED` at the same file on every retry. To tell the two apart on an earlier
bundle, ask the Hub for the locked revision (anonymous; `404` means the revision is gone):

```bash
python3 -c 'import json;[print(p["repo"], p["revision"]) for p in json.load(open("model.lock.json"))["packs"].values()]' |
  while read -r repo rev; do
    echo "$repo $rev $(curl -s -o /dev/null -w '%{http_code}' "https://huggingface.co/api/models/$repo/revision/$rev")"
  done
```

The lock is still right and must not be edited: the launcher checks every file's size and SHA-256
against it, whichever revision the files came from. The manual route:

1. **Find the revision to use.** The maintainers name a revision that holds the same files in the
   model's pack sheet under [docs/packs/](packs/README.md), the runtime's `KNOWN_ISSUES.md` or the
   release notes. If none is named, report the runtime id, repository and revision (section 11). Any
   other revision works only if every locked file in it is byte-identical; `setup` refuses anything
   else.
2. **Download only the locked files** of that pack's role (`target`, or `draft` for a draft pack) with
   the runtime's own Hugging Face client (`./launch.sh --yes install-deps` installs it), from the
   extracted bundle directory:

   ```bash
   umask 022                          # setup refuses directories that others can write
   ROLE=target                        # the role whose revision is gone
   REV=REPLACE_WITH_THE_NAMED_REVISION
   MODEL_DIR=REPLACE_WITH_AN_ABSOLUTE_DIRECTORY  # see step 3 for where
   export RUNTIME_ID=$(python3 -c 'import json;print(json.load(open("profile.json"))["runtime_id"])')
   REPO=$(python3 -c 'import json,sys;print(json.load(open("model.lock.json"))["packs"][sys.argv[1]]["repo"])' "$ROLE")
   HF=$(python3 -c 'import json,os;d=os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share");print(json.load(open(os.path.join(d,"rexl3",os.environ["RUNTIME_ID"],"python-environment.json")))["hf"])')
   python3 -c 'import json,sys;print("\n".join(json.load(open("model.lock.json"))["packs"][sys.argv[1]]["files"]))' "$ROLE" |
     xargs -d '\n' "$HF" download "$REPO" --revision "$REV" --local-dir "$MODEL_DIR"
   ```

   Downloads without a token are rate-limited; the client reads `HF_TOKEN` from the environment. Never
   put a token on a command line or in a site file.
3. **Point the runtime at the files**, depending on the profile:
   - *A single-node profile whose `site_fields` include `model_dir`:* any directory you own. Write a
     site file `{"model_dir": "<MODEL_DIR>"}` (the bundle's `docs/SETUP.md` shows how), then
     `./launch.sh --yes setup --site <site>` verifies the copy read-only and downloads nothing. Use the
     same `--site` for `verify`, `start`, `status`, `logs` and `stop`.
   - *A two-node profile:* its site names a `model_dir` for each rank. Put the same files in each
     rank's `model_dir`.
   - *A profile without `model_dir` (one with a draft pack):* set `MODEL_DIR` in step 2 to the
     directory the launcher reads for the **locked** revision,
     `${XDG_DATA_HOME:-$HOME/.local/share}/rexl3/<runtime-id>/models/<role>/<locked revision>`, then run
     `./launch.sh --yes setup --accept-model-download`. It hashes the files already there and
     downloads only what is still missing.

A later version of the recipe normally pins the new revision directly. The DeepSeek-V4.1 pack sheets
show this route for their version 1 trees.

## 9. Security and privacy

- The server has **no TLS**. Releases before v0.1.4 have **no authentication**; from v0.1.4 the site
  option `api_key_file` makes every route except the health routes require `Authorization: Bearer <key>`.
  A single-node profile listens on `127.0.0.1` and the launcher refuses a non-loopback address for it.
  Keep it that way. To reach it from another machine use an SSH tunnel or put your own reverse proxy in
  front of it that terminates TLS, authenticates clients and limits request size and time. The
  [operator security notes](SECURITY_NOTES.md) cover keys, ports, firewalls and release verification.
- A two-node profile is the exception: its HTTP API binds the leader's `address` from your site file,
  the leader also listens on the site's `tp_port` for the follower, and the follower serves no HTTP.
  Any client that can reach the leader's port can use the server, so keep both nodes on a private
  network or firewall the ports.
- The two-node profiles (`glm53-flash-tp2-1m`, `redsnow-tp2-512k` and `dsv41-tp2-1m`) listen on the
  leader node's network address, not on localhost, and the server keeps no request log. From v0.1.4
  they do not start without an API key (`api_key_file` and `nodes.leader.api_key_file` in the site
  file), and the two ranks prove a per-start group key to each other on `tp_port`. Releases before
  v0.1.4 have neither: run them only on a private, trusted network, or behind a firewall or an SSH
  tunnel. The link between the nodes is unencrypted in every release.
- Prompts and answers are held in memory and written to the server log only as the log shows; do not
  paste raw logs, prompts, environment dumps or credentials into a report. `diagnostics` is an
  allow-list for this reason, but read it before you share it.
- Model files are fetched only from the repository and revision pinned in the release lock and are
  checked against recorded hashes. Do not change a lock to load a model you do not trust.
- Report a vulnerability privately as described in [SECURITY](../SECURITY.md). Do not open a public
  issue.

## 10. Licences and source

The repository and the launcher are AGPL-3.0-only. Model weights keep their own licence, named in each
recipe's `model.lock.json`; weights are never stored in this repository. If you receive a release
archive, its binaries are built from the `source_commit` in its approval file; the Corresponding Source
is attached to the release as a source archive, and you can ask the maintainers for it for any release.

## 11. Reporting a problem or feedback

Before opening a new issue, search existing open and closed issues (`gh issue list -R REXL3/REXL3 --state all`)
and check the recipe's `KNOWN_ISSUES.md`; if an open issue already tracks the same problem or bottleneck,
add your reproduction, diagnostics, or proposed fix as a comment on that issue rather than opening a duplicate.
Open **one issue per problem** in this repository: Issues, New issue, **Bug report** (open to everyone;
testers who traced a problem can use **Tester report**, which asks for more). The forms ask for the
facts below. Issues are public: anyone can read them, so write nothing in one that you want kept
private. For a question, help with a setup, or an idea without a tested patch, use
[Discussions](https://github.com/REXL3/REXL3/discussions); anything you want looked at and tracked
belongs in an issue. A report needs:

1. The release tag, the bundle asset name (`<runtime-id>-v<N>-bundle.tar.gz`) and its SHA-256
   (`bundle.sha256` in the approval file), and the profile you ran.
2. The server's start line, which names the exact build and settings:
   `./launch.sh logs --profile <name> --lines 1000 --no-follow | grep 'rexl3 event=start'`.
3. The exact command and its exit code and error token.
4. The output of `./launch.sh diagnostics`, after you have read it.
5. What you expected and what happened, and the steps to repeat it. For a bad answer, the request you
   sent and the response you got (remove anything private), the `seed` if you set one, and the
   `finish_reason`.
6. What you checked and what you could not check on your machine.

If you are proposing a fix, new feature, drafter binding, kernel speedup, or runtime improvement rather than reporting a failure, use the **Tester finding, fix, or feature proof** template (`.github/ISSUE_TEMPLATE/tester-fix-or-improvement.yml`, title prefix `[finding] `). **Do not open bare feature requests:** build your change against this repository's engine source tree (`crates/`, `Cargo.toml`, `SOURCE_BUILD.md`), validate it on your own setup at the profile's full context window (`--max-model-len` in its sealed `profile.json`: 262,144, 524,288 or 1,048,576 depending on the profile), and include the complete `git diff` plus measured before/after validation evidence so the maintainers can test it and promote it into a release.

Do not include raw logs, prompts or responses you do not want shared, credentials, or SSH keys. For a
security problem follow [SECURITY](../SECURITY.md) instead: never an issue and never a chat channel.

## 12. Glossary

| Term | Meaning |
| --- | --- |
| Recipe | A sealed, hash-pinned runtime for one model under `runtimes/<family>/<model>/`: profile, launcher, locks, approval |
| Bundle | The runnable archive of a recipe (a release asset). It ships without the engine binaries, which are separate assets of the same release named in the approval's `engine_binaries` (section 4.2) |
| Model folder | The `runtimes/<family>/<model>/` tree; `<model>` never carries a quantization format or bit width |
| Profile | One approved way to run the recipe: window, slots, topology, flags |
| Slot | One request being processed at the same time |
| Context window | The most tokens (prompt plus thinking plus answer) a request may use: `max_model_len` |
| Prefix cache | Saved state of earlier prompts reused for a shared beginning |
| Speculative decoding | The engine proposes several tokens and checks them at once; output is identical to normal decoding |
| Site file | A JSON file naming your machines and paths, needed for a two-node profile |
| Approval | `<runtime-id>-v<N>-approval.json` on the release (`approval.json` in the sealed tree): the record binding an archive to its source commit and hashes |

## 13. Quick reference

```text
./launch.sh --yes install-deps                       install system packages and a private Python environment
./launch.sh doctor                                   read-only host and bundle checks
./launch.sh print-command [--profile P]              show what would run, change nothing
./launch.sh --yes setup [--profile P] --accept-model-download   download and verify the model
./launch.sh verify [--profile P]                     re-verify the model without downloading
./launch.sh --yes start [--profile P]                run in the foreground until READY, then serve
./launch.sh status [--profile P]                     0 = ready, 24 = not ready
./launch.sh logs [--profile P] --lines N --no-follow bounded log tail
./launch.sh stop [--profile P]                       stop the server this bundle started; 0 = clean, 24 = forced (STOPPED_FORCED)
./launch.sh diagnostics [--profile P]                sanitized report to share
./launch.sh reset-state [--profile P]                only after proving nothing is running
```

`--yes` and `--allow-driver-change` go **before** the command. Options such as `--profile` go after it.
