# Quick start

This page takes one model from a release to a running, OpenAI-compatible server on one NVIDIA GB10 machine.
Each step is explained on the Install and doctor page. Read that page if a step does not print what is shown here.

## Before you start

- An NVIDIA GB10 machine (DGX Spark class) with Ubuntu 24.04 on ARM64, and an idle GPU.
- A normal user account with `sudo` for system packages. Do not run the launcher as root.
- A login session on that machine (SSH or console), not `su` or `sudo -u`.
- `curl` and `python3` 3.11 or later (both are in a standard Ubuntu 24.04 install).
- Free disk for the model. The release notes give each model's download size, and `doctor` shows what is needed and free.

## 1. Install REXL3

Get the updater, and the installer that it uses, once:

```bash
mkdir -p ~/rexl3/tools && cd ~/rexl3/tools &&
  curl -fsSLO --proto '=https' "https://raw.githubusercontent.com/REXL3/REXL3/main/tools/{rexl3-update.sh,rexl3-install.sh}"
```

Then install the latest release:

```bash
bash rexl3-update.sh install latest
```

Expected: the last lines are `rexl3-update: now on <version>` and what to do next. The updater checks every file against
its SHA-256 before it uses it. It asks for no password and no account.

A version holds every model, without the weights: a download of 0.5 to 0.9 GB. `~/rexl3/current` always points at the
version in use.

## 2. Pick a model

```bash
ls ~/rexl3/current                     # one folder per model
cd ~/rexl3/current/<runtime-id>        # the folder of the model you want
```

The model and profile page compares the models. A folder's `README.md` lists that model's profiles.

## 3. Check the machine, download the model, start

```bash
./launch.sh --yes install-deps                       # system packages (sudo) and a private Python environment
./launch.sh doctor                                   # read-only checks; ends with "Result: DOCTOR_PASS"
./launch.sh --yes setup --accept-model-download      # downloads and verifies the model
./launch.sh --yes start                              # foreground; leave this terminal open
```

`start` prints one line per step, then a line that begins with `READY: http://127.0.0.1:<port>`.

## 4. Send a request

In a second terminal on the same machine:

```bash
PORT=<port>                                          # from the READY line
curl -s http://127.0.0.1:$PORT/v1/models
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "<id from /v1/models>",
  "messages": [{"role": "user", "content": "In two sentences, what is a hash table?"}],
  "max_tokens": 512
}'
```

Use the model id that `/v1/models` returns, not the Hugging Face repository name.

## 5. Stop

Press Ctrl-C in the `start` terminal, or run `./launch.sh stop` from the model's folder. `STOPPED` means a clean stop.

## If a step fails

The launcher prints an error name in capitals, such as `INSUFFICIENT_MODEL_DISK`, with what it found and what to do.
Run `./launch.sh doctor` first: it lists every check and marks the failing ones `FAIL`.

The updater does the same, for example `SERVER_RUNNING` with the model whose server you must stop first.

## Next time

`cd ~/rexl3/current/<runtime-id> && ./launch.sh --yes start` is all a later start needs. To move to a newer version, see
the upgrading page.
