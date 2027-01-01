# Upgrading

This page collects every change that affects an upgrade, from v0.1.0 to the current release, so you can move from any
earlier release in one read. Each release's notes have the full list of changes.

## How to upgrade

```bash
cd ~/rexl3/tools
bash rexl3-update.sh check                 # the version in use, the latest release and the latest main
bash rexl3-update.sh install latest        # or: install main, for tested fixes and new models before the next release
```

1. Stop the running server first: `./launch.sh stop`, with the same profile and site file as its `start`. The script never
   stops a server. While one runs it downloads the new version but refuses to switch to it (`SERVER_RUNNING`).
2. Run the `install` command. It ends with `now on <version>`.
3. Start your model from the new version: `cd ~/rexl3/current/<runtime-id> && ./launch.sh --yes start`.

If `start` names a missing package or model, run `install-deps`, `doctor` and `setup` as in the quick start. The weights
stay in the state directory and are downloaded again only when a model's pack changed.

**Going back.** Installed versions stay in `~/rexl3/<version>/`. `bash rexl3-update.sh install v0.1.6` switches to that
release again without a new download. It works for v0.1.6 and later. Delete a version's folder when you no longer want it.

**From an install without the updater**, by hand or with `rexl3-install.sh`: stop its server, get the two scripts as the
quick start shows, and run `install latest`. Your old folder stays as it is, and is the way back.

**Two nodes.** Run the same command, with the same folder, on both nodes before you start. Two different builds refuse to
work together. If a site file names `binary_dir`, remove the field: it would keep pointing at the version you had before.
A two-node site file without it needs a launcher newer than the one v0.1.6 was published with, which the updater
installs. The original bundles of v0.1.6 and earlier refuse it (`INVALID_SITE_NODE_FIELDS`), so keep the old site file
with an old bundle.

Never extract a new bundle over one that is running, and never copy launcher records from one version to another.

## Changes that affect an upgrade, by release

Read every section from the release after yours up to the release you install.

### v0.1.7

- **Qwen3.8-Flash-Next and Nemotron-3.5-Super-VL think by default.** Raise a small `max_tokens`, or send
  `chat_template_kwargs: {"enable_thinking": false}`.
- **Qwen4-35B-A3B and DeepSeek-V4.1 read prompts exactly.** Until now they rounded them to FP8, which changed some answers, so the
  same request and seed can give another reply. Each DeepSeek entry keeps the faster FP8 reading as its `-fp8-prompts` choice.
- **A timeout while a request is prepared or received** has the code `request_timeout`, no longer a number.

### v0.1.6

Nothing to change.

### v0.1.5

- **Both DeepSeek-V4.1-Flash-1017 runtimes answer differently.** Two fixes change the model's output, so the same
  request and seed do not give the reply of v0.1.4. Other models are not affected.
- **Send tool results as `tool` messages.** A tool result wrapped in `<tool_response>` inside a user message is plain text
  from v0.1.5 on, in the chat formats of Qwen, Ling-3.1 and MiniCPM-V.

### v0.1.4

- **A two-node server needs an API key.** The leader's HTTP API listens on the leader's `address` from the site file,
  which other machines can reach, and from v0.1.4 `rexl3-serve` does not start on such an address without a key. A
  two-node site that ran without a key on v0.1.3 must add one, or the leader refuses to start and `start` reports
  `CHILD_EXITED_BEFORE_READY` with this line:

  ```text
  --host <address> is reachable from other machines and no API key is set: start with --api-key-file PATH (a file only you can read, holding one line of 16 or more characters), or pass --allow-keyless-network-bind to serve everyone who can reach the port
  ```

  Make a key file on the leader and on the controller, and name both in the site file: `api_key_file` (the file on the
  controller) and `nodes.leader.api_key_file` (the file on the leader). The two-node setup page has the steps. Clients
  then send `Authorization: Bearer <key>`. A two-node profile cannot run without a key: it does not pass
  `--allow-keyless-network-bind`, and a site file cannot add it.

- **Some requests are refused, or read differently.**
  - `/v1/completions` refuses `logprobs` or `top_logprobs` without `prompt_logprobs` (HTTP 400). Earlier releases read
    them as `prompt_logprobs`. For the prompt's probabilities, send `prompt_logprobs: k`.
  - `top_k` below `-1` is refused with HTTP 400. `-1` and `0` still mean no cutoff.
  - A request body that sends nothing for 30 seconds gets HTTP 408, as does a large one that arrives slower than
    256 KiB/s. For large images over a slow link, start the server with a longer `--body-read-timeout`.
- **A request without sampling fields can get another reply** on Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and
  MiniCPM-V-4.7. Those profiles now use the sampling values of the model's card. Send the fields yourself to keep the
  earlier behaviour. `GET /v1/models` shows the values under `sampling_defaults`.
- **A server on `127.0.0.1` checks the `Host` header.** A request under another name, such as an SSH alias or a reverse
  proxy, gets HTTP 403. Start the server with `--allowed-host NAME` for each such name.
- **Qwen3.8-Flash-Next has a new pack and a new runtime id,** `qwen38-flash-next-sage-rexl3-3.67`. Its default choice
  drafts with the DFlash2 draft at 16 slots; the MTP head is the choice `qwen38-flash-next-single-262k-mtp`. The choice
  `qwen38-flash-next-single-262k-draft` is gone: change a site file that names it. The launcher downloads the new pack.
- **For servers you start by hand:** `--kv-tokens` is the pool of all slots together and is refused above `--slots` times
  `--max-model-len`; `--kv-dtype` refuses a value the model's family does not have; `REXL3_DSV41_SPEC_TREE=1` is refused.
- **`rexl3-cluster` keeps its state in `$HOME/.local/state/rexl3-cluster/`** when a cluster file names no `state_dir`.
  Stop running groups with the old build before you upgrade it. The launcher's two-node profiles are not affected.

### v0.1.3

- **Ling-3.1-Flash-1019 thinks by default.** A request that names neither `chat_template_kwargs.enable_thinking` nor
  `reasoning_effort` is served as if it sent `enable_thinking: true`. The reasoning comes back in `reasoning_content` and
  counts against `max_tokens`: a client that relied on the old default with a small `max_tokens` should raise it or turn
  thinking off. `GET /v1/models` shows the default under `reasoning.default`.
- **Ling-3.1-Flash-1019 needs more free memory at start.** The 262,144-token boot plans from exact free memory with a
  1.5 GiB floor. Start it on an idle host. A boot short of memory is refused by name; the engine never starts at a
  smaller window.
- **`./launch.sh stop` can exit 24 with `STOPPED_FORCED`.** The server has stopped, but not gracefully. A script that
  treated any non-zero exit of `stop` as a failure to stop should accept this one.
- **`rexl3-serve --intervention DIR` is refused at startup.** Remove the flag. No shipped profile passes it.
- **Host versions are judged by a tested floor.** `DRIVER_NOT_YET_QUALIFIED`, `DEPENDENCY_NOT_YET_QUALIFIED`,
  `NATIVE_NOT_YET_QUALIFIED` and `REBOOT_PENDING` are warnings, and the command continues. Before v0.1.3 the driver
  packages were pinned to one exact build. Results on a version newer than the qualified ones are not covered by the
  release's qualification evidence.
- **`parallel_tool_calls` is accepted.** Earlier releases refused it with HTTP 400. With `false`, the reply ends at its
  first complete tool call.
- Each runtime moves to a new version. The earlier versions stay in the release tree and keep verifying.

### v0.1.2

No change affects an upgrade.

### v0.1.1

No change affects an upgrade. Two known issues of v0.1.1 bundles are fixed by later releases:

- The DeepSeek-V4.1 bundles of v0.1.1 pin a pack revision that is no longer on Hugging Face, so their download fails
  with `MODEL_DOWNLOAD_FAILED`. Use a later release, whose bundles pin the current revision.
- v0.1.1 and v0.1.2 bundles pin the NVIDIA driver packages at one exact build, which package repositories no longer
  offer, so `install-deps` and `doctor` refuse a current host. Use v0.1.3 or later.

### v0.1.0

- Runtimes use the `runtimes/<family>/<model>/v<N>/` layout, and release assets are named `<runtime-id>-v<N>-*`.
- A profile that ships with images off (`--no-vision`) declares vision off, with the reason, in its recipe, and its
  known issues say so.
