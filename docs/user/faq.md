# FAQ

Short answers to questions a first-time user asks. Each answer names the page with the details.

## Setup

### What hardware do I need?

One NVIDIA GB10 (DGX Spark class) running Ubuntu 24.04 on ARM64 for a single-node model, and two of them for a two-node
model. `doctor` refuses another GPU, OS or architecture. See the install and doctor page.

Releases are built for the GB10 only. The engine's source also compiles for other NVIDIA cards from Ampere on, but no
release is tested on them. AMD GPUs cannot run it: the kernels are CUDA. See "Other GPUs" on the install page.

### Do I need a GitHub account?

No. The repository and its releases are public, and the release assets download with `curl`. See the quick start.

### Why does the launcher ask for `sudo`?

Only to install the system packages its lock names. Everything else, including the server, runs as your user, and
`./launch.sh start` refuses to run as root (`RUN_AS_NORMAL_USER`).

### `install-deps` says `DEPENDENCY_SUPERVISION_UNAVAILABLE`. What is wrong?

The launcher runs each package step as a systemd unit of your login, so it needs systemd 255 or newer, cgroup v2 and a
systemd user session. A shell opened with `su`, `sudo -u`, cron or a remote-execution tool has no user session. Log in
directly (SSH or console) as the user who runs the launcher.

### My driver is newer than the one the release was tested on. Do I have to downgrade?

No. A newer build of the same driver branch is accepted with the warning `DRIVER_NOT_YET_QUALIFIED`, and newer CUDA or
NCCL packages of the same major version with `DEPENDENCY_NOT_YET_QUALIFIED`. Results on such versions are not covered by
the release's qualification evidence, so name your versions when you report a problem. A build below the tested floor,
or another branch, is refused. See the install and doctor page.

### Where are the models and the launcher's files stored?

Under `${XDG_DATA_HOME:-$HOME/.local/share}/rexl3/<runtime-id>/`. Set `XDG_DATA_HOME` to an absolute path on a larger disk
before `install-deps`, and keep it set for every command.

### I already have the model files. Can I use them?

For most single-node models, yes: name the folder as `model_dir` in a site file. The launcher checks every file against
the bundle's lock, read-only, and never downloads into that folder or repairs it. Models with two packs (a target and a
draft) must be downloaded by the launcher; the known issues page names them. See the single-node setup page.

### Can I run two models on one machine?

Not at the same time. One server runs per machine: `start` refuses a busy GPU (`GPU_BUSY_OR_IDLE_PROBE_FAILED`) and a
port another process holds (`PORT_OCCUPIED_OR_UNAVAILABLE`). Several models share port 8889 by default.

## Using the server

### Which model id do I send?

The id that `GET /v1/models` returns. It is not the Hugging Face repository name.

### Does the server need an API key?

A single-node server listens on `127.0.0.1` only and needs none. You can still require one: name a key file as
`api_key_file` in a site file, and clients then send `Authorization: Bearer <key>`; a request without it is answered
401 with `"code": "invalid_api_key"`. `rexl3-serve` refuses to listen on a network address without a key unless it is
started with `--allow-keyless-network-bind`. See the single-node and two-node setup pages.

### The answer is empty and `finish_reason` is `length`. Why?

The model spent its whole output budget thinking. Raise `max_tokens`, or lower the reasoning effort. Always set
`max_tokens` yourself. See the API reference.

### How do I turn thinking on or off?

Send `chat_template_kwargs`, for example `{"enable_thinking": false}` or `{"reasoning_effort": "low"}`. What a model does
when a request names neither differs per model, and some models cannot turn thinking off; `GET /v1/models` shows each
model's reasoning controls, and the known issues page lists those models.

### Why do I get the same reply every time?

With no `seed`, the server derives its random numbers from the conversation, so the same request returns the same reply
even at a non-zero temperature. Send a different integer `seed` per request for varied replies.

### Does speculative decoding change the output?

No. The engine drafts several tokens and checks them against the model; the reply is the one normal decoding gives.
`usage.spec` reports how many tokens were drafted and accepted.

### Does the server support structured JSON output or forced tool calls?

Yes, both on chat completions. `response_format` takes `json_object` and `json_schema` (see the chat completions page,
"Structured output"); the model is told about your schema, you need not put it in the prompt. `tool_choice` takes
`"required"` and a named function (see the tools page, "Force a call"); Inkling-2 does not take these two.

### Are video and audio supported?

No. Images are supported by the models whose profile says so (`capabilities.images`); video and audio are not a
capability of any profile.

### Can I serve a model that is not in a release?

You can serve a pack the engine's family supports, with `rexl3-serve`. A pack that is not on the release's validated
list is refused unless a local validation receipt covers it or you pass `--allow-unvalidated-pack`. See the quantize a
checkpoint page.

## Operations

### How do I keep the server running after I log out?

`start` runs in the foreground and stops when its terminal closes. Run it inside `tmux`, `screen` or your own service
manager.

### `stop` exited 24. Did it fail?

Not if it printed `STOPPED_FORCED`: the server did not finish its graceful stop in time and the launcher killed it. It has
stopped. `diagnostics` records `forced_stop: true`.

### How do I update to a new release?

Stop the server, run `bash rexl3-update.sh install latest` in `~/rexl3/tools`, and start again from `~/rexl3/current`. The
older version stays beside it, so you can go back. See the upgrading page.

### What do I include when I report a problem?

The release tag, the bundle asset name and its SHA-256, the profile, the exact command with its exit code and error name,
and the output of `./launch.sh diagnostics` after you have read it. Do not include raw logs, prompts, credentials or
keys. Report a security problem privately, as [SECURITY.md](https://github.com/REXL3/REXL3/blob/main/SECURITY.md) describes, never in a public issue.
