# For agents

This page is for an AI agent that installs, runs or calls REXL3 for a person. It lists exact commands, the output that
means success, and how to read a refusal. Every page of this site has a plain Markdown twin at its address without the
trailing slash, plus `.md`; `llms.txt` at the site root indexes them.

## Rules

1. Ask the person before you install packages (`--yes`), download a model (`--accept-model-download`), or change the
   GPU driver (`--allow-driver-change`). These are three separate consents.
2. Never run the launcher as root. It refuses `start` as root with `RUN_AS_NORMAL_USER`.
3. Never edit a bundle file, a lock or a hash to get past a refusal. A refusal is the answer; follow its next step.
4. Only `./launch.sh status` exit 0 means ready. An HTTP 200 from some server on the port is not proof.
5. Never kill a process the launcher did not start. Use `./launch.sh stop`.
6. Keep logs, prompts and credentials private. Share `./launch.sh diagnostics`, after reading it.

## Install

Follow the quick start page step by step. Check each expected output before the next step:

| Step | Command | Success |
| --- | --- | --- |
| Install a version | `bash rexl3-update.sh install latest` | `rexl3-update: now on <version>`, exit 0 |
| Dependencies | `./launch.sh --yes install-deps` | `DEPENDENCIES_INSTALLED_AND_VERIFIED`, exit 0 |
| Host check | `./launch.sh doctor --json` | JSON with `"status": "DOCTOR_PASS"` on standard output, exit 0 |
| Model | `./launch.sh --yes setup --accept-model-download` | `SETUP_VERIFIED`, exit 0 |

`doctor --json` writes warnings and failures to standard error, one per line, each starting with its name. Warnings
(`DRIVER_NOT_YET_QUALIFIED`, `DEPENDENCY_NOT_YET_QUALIFIED`, `NATIVE_NOT_YET_QUALIFIED`, `REBOOT_PENDING`) do not
fail the command. Report them to the person.

## Serve

`start` runs in the foreground until stopped, so run it where it can keep running (a `tmux` session, or your own
process manager):

```bash
tmux new-session -d -s rexl3 './launch.sh --yes start'
```

Then wait for readiness with a deadline:

```bash
deadline=$((SECONDS + 1800))                 # your budget in seconds
until ./launch.sh status >/dev/null 2>&1; do
  [ $? -ne 24 ] && { ./launch.sh status; break; }      # not "not ready": stop and read the error
  [ $SECONDS -ge $deadline ] && { echo "not ready in time"; break; }
  sleep 5
done
./launch.sh status
```

`status` prints one JSON line. Ready looks like this (other identity fields follow):

```json
{"phase": "ready", "api_key": "none", ...}
```

`phase` is one of the eight values of `PHASES` in `runtimes/template-v1/scripts/runtime.py` (a bundle's scripts/runtime.py): `preparing`, `starting`, `ready`, `stopping`,
`stopped`, `failed`, `degraded` or `unverified`; exit 0 only for `ready`. `api_key` is
`configured` or `none`, never the key.

The address and port come from `./launch.sh print-command`: its JSON has `http_host` and `http_port`.

## Call the API

The API is OpenAI-compatible under `/v1`. Discover the model id first; do not use the Hugging Face repository name.

```bash
BASE=http://127.0.0.1:<port>/v1
curl -s $BASE/models
curl -s $BASE/chat/completions -H 'content-type: application/json' -d '{
  "model": "<id>", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 256}'
```

Read `choices[0].finish_reason`: `stop` is complete, `length` is cut off by `max_tokens` or the window. A model that
thinks returns its thinking in `message.reasoning_content` and the answer in `message.content`; thinking counts
against `max_tokens`. If the server has an API key, send `Authorization: Bearer <key>`; without it every route but
the health routes answers 401 with `"code": "invalid_api_key"`.

`presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` are applied exactly, as in vLLM (see
[Sampling penalties](api/chat-completions.md#sampling-penalties)). Before sending one, check that the field is listed
in `sampling` of `GET /v1/models`; a runtime that cannot apply it refuses it with `400`, naming the field. A request that
leaves the sampling fields out gets the profile's model-card defaults for the reply's mode (thinking on or off) where the
profile has them; `sampling_defaults` in `GET /v1/models` shows what applies. A value you send always wins.

The API reference pages list every field, what is refused and why.

## Read a refusal

The launcher prints one line that starts with a name in capitals, a colon, what it found and what to do. The exit
code gives the class:

| Exit | Class |
| --- | --- |
| 0 | Success (`status`: ready) |
| 2 | Usage: a bad option, profile or site file |
| 20 | A dependency, privilege or consent is missing, or a restart is required |
| 21 | Unsupported platform or GPU, or an unsafe inherited environment |
| 22 | A conflict: busy GPU or port, too little disk, unsafe path, stale process record |
| 23 | Integrity: bundle, binary or model does not match its lock |
| 24 | Runtime: not ready, failed boot, readiness timeout, or a forced stop |
| 130 | Interrupted |

Find the name on the troubleshooting page (the JSON twin of the error reference lists every name with its cause and
fix), do the fix it gives, and run the same command again. If the name is not listed, stop and report it.

For a server that stopped during boot, the line is `CHILD_EXITED_BEFORE_READY` followed by the server's exit code or
signal and its last `error:` lines. For the full log:

```bash
./launch.sh logs --lines 200 --no-follow
```

## Report a problem

Collect, and show the person before anything is posted:

1. The release tag, the bundle asset name and its SHA-256 (`bundle.sha256` in the approval), and the profile.
2. The server's start line: `./launch.sh logs --lines 1000 --no-follow | grep 'rexl3 event=start'`.
3. The command, its exit code and the refusal line.
4. `./launch.sh diagnostics` (JSON: runtime, profile, phase, bundle identity, model revision, `forced_stop`,
   `server_exit_code`; no logs, prompts or credentials).
5. What was expected and what happened, and the steps to repeat it. For a wrong answer: the request, the response,
   the `seed` if one was set, and `finish_reason`.
6. The host versions from `./launch.sh doctor --json` (`host_versions`).

Search the existing issues of [REXL3/REXL3](https://github.com/REXL3/REXL3/issues) first. Report a security problem
privately as the repository's security policy says, never in an issue.

Anyone may open an issue. Choose the form that fits:

| Form | For |
| --- | --- |
| Bug report | A released model does not install, download, start or answer correctly |
| Tester bug or issue report | A failure or regression found while testing a model family or the engine |
| Tester finding, fix, or feature proof | A root cause, or the measurements behind a fix or an improvement. The code itself goes in a pull request |

A blank issue is not offered. An issue that waits 21 days for an answer from its author is closed, and can be reopened
at any time.
