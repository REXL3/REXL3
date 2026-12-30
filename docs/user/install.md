# Install and doctor

This page explains each step of the quick start: what it does, what success looks like, and where to look when it does
not succeed. Commands run in Bash on the GB10 machine, from the model's folder (`~/rexl3/current/<runtime-id>`), unless the
page says otherwise. The pages call that folder the bundle.

## Requirements

| Need | Detail |
| --- | --- |
| Machine | One NVIDIA GB10 (DGX Spark class) per node. Ubuntu 24.04 on ARM64. Another GPU, OS or architecture is refused by `doctor`. |
| GPU | Idle. One server runs per machine. |
| Driver | An NVIDIA driver of the 580 branch, at or above the tested floor in the bundle's `dependencies.lock.json`. `install-deps` installs one if none is present. |
| System services | systemd 255 or newer, cgroup v2, and a systemd user session (log in directly over SSH or on the console). |
| Account | A normal user with `sudo` for system packages only. `start` refuses to run as root. |
| Network | Outbound HTTPS to GitHub and its package registry `ghcr.io` (REXL3), Hugging Face (the model), and the Ubuntu and NVIDIA package repositories. |
| Disk | Room for the model under the state directory (see "Download the model"). `doctor` says how much the model needs and how much is free. |

A two-node profile needs two such machines and a direct network link between them. See the two-node setup page.

### Other GPUs

A release holds kernels for one GPU architecture, the GB10's (compute capability 12.1). On another card `doctor` stops
with `GPU_ARCH_MISMATCH`.

| GPU | Compute capability | Status |
| --- | --- | --- |
| NVIDIA GB10 on ARM64 | 12.1 | Supported: every release is qualified on it |
| Ampere, Ada, Hopper and the other Blackwell cards | 8.0, 8.6, 8.9, 9.0, 10.0, 12.0 | Unverified: the source compiles for them (`REXL3_CUDA_ARCH`), but no release is tested on one |
| AMD | | Unsupported: the kernels are CUDA |

One run on another card is on record, Inkling-2-Mini on a GeForce RTX 3090, without a qualification receipt. An x86_64
host is unverified too. Each bundle carries the full list with its evidence as `architectures.json`.

## What the launcher does and does not do

- It installs only the packages its lock names, at accepted versions, and a private Python environment. It asks
  before it installs; `--yes` answers yes to that.
- It downloads a model only when you pass `--accept-model-download`. `--yes` is not consent to a download.
- It never reboots the machine. It never changes the GPU driver unless you pass `--allow-driver-change`.
- It runs the server as your user, in the foreground of the terminal that ran `start`.
- It stops only the server it started. It never kills another process.

`--yes` and `--allow-driver-change` go before the command. Every other option goes after it:

```bash
./launch.sh --yes setup --profile <name> --accept-model-download
```

## Install a version

`rexl3-update.sh` shows, installs and switches versions. It sits in `~/rexl3/tools` after the quick start, beside
`rexl3-install.sh`, which it uses to check and unpack each model.

| Command | What it does |
| --- | --- |
| `bash rexl3-update.sh check` | Shows the version in use, the latest release and the latest `main` |
| `bash rexl3-update.sh install latest` | Installs the latest release |
| `bash rexl3-update.sh install main` | Installs the latest `main`: tested fixes and new models before the next release |
| `bash rexl3-update.sh install v0.1.6` | Installs that release (v0.1.6 or later), also to go back to it |

A profile that is going to leave stays in releases for at least one release and 30 days after its notice. Meanwhile
`check` and `install` name it, its date and what to use instead. Its last release stays installable. When a switch would
lose a profile that ran on this machine, `install` asks first; `--yes` answers where nobody can type.

A version holds every model. You pick a version, never a model:

| Path | What it is |
| --- | --- |
| `~/rexl3/<version>/<runtime-id>/` | One folder per model: launcher, profiles, locks and that model's own docs. The models of a version share one copy of the server. No weights |
| `~/rexl3/current` | A link to the version in use. Start your model from there |

Each file is checked against a SHA-256 before it is used: a release's against its approval records, whose own hashes
stand in the release manifest of the public repository; a `main` build's against `updates/main.json` there. A failed
check stops the script, and the version in use stays as it was. The script runs as your normal user, never uses
`sudo`, and never stops a server.

| You see | Meaning |
| --- | --- |
| `now on <version>` | Done. The next line says how to start |
| `SERVER_RUNNING` | A server still runs. The line names its model: run `./launch.sh stop` in the folder it was started from, then the same command again. What was downloaded is kept |
| `LEAVING`, `NOT IN THIS VERSION` | A profile is going to leave, or this version no longer has it. The next lines name its last release and what to use instead |
| `ASK_FIRST` | The new version lacks a profile that ran on this machine, and nobody could answer. Run it again with `--yes` to switch. The version in use has not changed |
| `RUN_AS_NORMAL_USER` | You used `sudo` or a root shell |
| `MISSING_TOOL` | Python 3.11 or `rexl3-install.sh` is missing. Both scripts must sit in the same folder |
| `DOWNLOAD_FAILED` | A download stopped. Run the same command again |
| `VERIFY_FAILED` | A file is not the listed one. Run the same command again, and report it if it stays |

### One model of one release, without the updater

`rexl3-install.sh` alone installs one model of a release from v0.1.4 on into `~/rexl3/<tag>/<runtime-id>`. The release's
notes list the script's SHA-256 under "Assets and checksums":

```bash
bash rexl3-install.sh --tag v0.1.6 --runtime-id <runtime-id>
```

It keeps the approval, the manifest and the bundle archive in `<runtime-id>.release/` beside the folder, for rollback
and bug reports.

Without an engine binary the launcher refuses with `CONTRACT_OR_BUNDLE_INVALID`, and says that `bin/rexl3-serve` (or
`bin/rexl3-cluster`) is missing and how to fetch it.

## Install the dependencies

```bash
./launch.sh --yes install-deps
```

`install-deps` checks what the host needs, shows the packages it will install, installs them with `sudo`, builds a
private, hash-pinned Python environment, and then runs `doctor` on the result. It does not download a model and does
not start anything. Package tool output goes to a private log file, named on screen.

| You see | Meaning |
| --- | --- |
| `DEPENDENCIES_INSTALLED_AND_VERIFIED` | Done. The fresh `doctor` passed |
| `PREFLIGHT_FAILED` | The `doctor` run after the install failed. The line repeats the first problem `doctor` reported; run `./launch.sh doctor` for the rest |
| `DEPENDENCY_SUPERVISION_UNAVAILABLE` | This host lacks systemd 255+, cgroup v2 or a user session. The text after `Found:` says which. Usual cause: a shell from `su`, `sudo -u`, cron or a remote-execution tool. Log in directly as the user who runs the launcher |
| `DEPENDENCY_COMMAND_FAILED` | A package tool failed. Its output is in the file the message names, under the runtime's `install-logs/`. Read it, fix what it names, and run `install-deps` again |

Run every command as your normal user. The installer asks for `sudo` only for the package step, and `--yes` cannot
supply a password.

## Run doctor

```bash
./launch.sh doctor
```

`doctor` is read-only: it changes nothing, starts nothing and downloads nothing. On a terminal it prints one line per
check, then a verdict:

| State | Meaning |
| --- | --- |
| `ok` | The check passed |
| `warn` | The check passed with a warning (see "How host versions are judged") |
| `FAIL` | The check failed. Fix the `FAIL` lines from the top, then run `doctor` again |
| `skip` | Not checked, because a check it depends on failed |
| `note` | A fact a first start depends on, not part of the verdict: whether the model is downloaded, the space it needs and the space free, and who is using the GPU |

The checks run in this order: bundle, inherited environment, platform, pending restart, system packages, driver module,
tools, libraries, python environment, engine binary, gpu.

The last line is the verdict:

- `Result: DOCTOR_PASS. ...` Exit code 0.
- `Result: FAIL. ... Fix the FAIL lines from the top, then run ./launch.sh doctor again.` The exit code is that of the
  first failure (see the troubleshooting page for exit codes).

`DOCTOR_PASS` is a static check. It does not prove that the model files are present and intact, that there is enough
disk, that the port is free, or that the model answers. `setup` and `start` check those.

For scripts, `./launch.sh doctor --json` prints the passing report as JSON on standard output, and every warning and
failure on standard error. This is also the default when the output is piped. The JSON includes:

| Field | Meaning |
| --- | --- |
| `status` | `DOCTOR_PASS` |
| `host_policy` | How host versions are judged; `known-working` for current bundles |
| `driver_qualification` | Whether the driver build is one the release was qualified on |
| `dependency_qualification` | `tested`, or `not-yet-qualified` when an accepted version is newer than the qualified ones |
| `host_versions` | Every locked package as installed, the CUDA library versions the engine binary read, and `reboot_pending` |

### How host versions are judged

Each bundle's `dependencies.lock.json` states a tested floor and the versions the release was qualified on. A version
at or above the floor, on the same major version, is accepted. A version newer than the qualified ones is accepted with
a warning, so a routine `apt upgrade` does not stop the launcher.

| Warning | Meaning |
| --- | --- |
| `DRIVER_NOT_YET_QUALIFIED` | The driver build is newer than the builds the release was qualified on |
| `DEPENDENCY_NOT_YET_QUALIFIED` | A CUDA runtime, cuBLAS or NCCL package is newer than its qualified versions |
| `NATIVE_NOT_YET_QUALIFIED` | A CUDA library the engine binary loaded is newer than the qualified one |
| `REBOOT_PENDING` | The system asks for a restart |
| `UNVERIFIED_HOST`, `UNVERIFIED_GPU`, `UNVERIFIED_ARCHITECTURE` | The host machine, the card or the GPU architecture is allowed but has no qualification receipt for this release |

These are warnings: the command continues and can exit 0. A result on a version newer than the qualified ones is not
covered by the release's qualification evidence, so name your versions when you report a problem.

These are refused:

| Refusal | Meaning |
| --- | --- |
| `SYSTEM_DEPENDENCY_VERSION_MISMATCH` | A package is below its tested floor or on another major version, the driver is not a 580-branch build at or above the floor, or the two driver packages are different builds. The message names what is accepted |
| `DRIVER_MODULE_MISMATCH` | The driver was upgraded without a restart, so the loaded kernel module is not the installed build. Restart the machine |
| `UNSUPPORTED_OS`, `UNSUPPORTED_ARCH`, `UNSUPPORTED_HOST` | Not Linux, not the host machine (ARM64 or x86-64) the bundle's binary was built for, or a host machine the architecture registry calls unsupported |
| `GPU_ARCH_MISMATCH`, `UNSUPPORTED_ARCHITECTURE` | The GPU's compute capability is not the one the bundle's kernels were compiled for, or the architecture registry calls it unsupported |

## Choose a profile

A bundle can offer more than one profile, for example different context windows or one and two nodes. The bundle's
`README.md` lists them, and the model and profile page compares them. Without `--profile`, the launcher uses the
bundle's default profile. An unknown name is refused with `UNKNOWN_PROFILE`, which lists the bundle's profiles and its
default.

To see what a profile will run, without starting or downloading anything:

```bash
./launch.sh print-command --profile <name>
```

It prints JSON with the resolved command, `http_host` and `http_port`. A two-node profile also needs `--site FILE`;
see the two-node setup page. Do not edit a profile's flags.

## Download the model

```bash
./launch.sh --yes setup --accept-model-download        # add --profile <name> if needed
```

`setup` checks the host, then fetches only the repository revision and files that the bundle's `model.lock.json`
pins, and checks every file's size and SHA-256. It prints progress as it goes. An interrupted download resumes at the
same pin when you run `setup` again. On success it prints `SETUP_VERIFIED`.

Models and runtime state live under `${XDG_DATA_HOME:-$HOME/.local/share}/rexl3/<runtime-id>/`. To use another disk,
set `XDG_DATA_HOME` to an absolute path before `install-deps` and keep it set for every command.

| You see | Meaning |
| --- | --- |
| `MODEL_DOWNLOAD_APPROVAL_REQUIRED` | The model is missing and you did not pass `--accept-model-download` |
| `INSUFFICIENT_MODEL_DISK` | Not enough free space. The message gives the space needed (the missing files plus a 1 GiB reserve) and the space free |
| `MODEL_DOWNLOAD_FAILED` | The download stopped. The message names the file and the pinned revision. Run `setup` again to resume |

If the model needs a Hugging Face token, set `HF_TOKEN` in the environment. Never put a token on a command line, in a
URL, in a site file or in a report. The server does not inherit it.

If you already hold a complete copy of the pinned model, a site file can point a single-node profile at it with
`model_dir`. The launcher then checks it read-only and never downloads into it or repairs it. See the single-node setup
page.

To check the model again later without downloading:

```bash
./launch.sh verify
```

On success it prints `BUNDLE_AND_MODELS_VERIFIED`.

## Start

```bash
./launch.sh --yes start                                # add --profile <name> if needed
```

`start` checks the host, checks the model files, starts the server and waits for it. It prints one line per step,
each stamped with the seconds since the command began:

```text
[    0.0 s] checking this host (the same checks as ./launch.sh doctor)
[    ... s] host check passed
[    ... s] preparing the model for profile <name>
[    ... s] starting the server (it has <N> s ...
[    ... s] the server answers; sending the profile's test requests
[    ... s] ready in ... s: host check ... s, model ... s, server boot ... s, first requests ... s
READY: http://127.0.0.1:<port> (foreground; Ctrl-C or launch.sh stop to stop)
```

`READY` means the server answered its health check, listed the expected model, and completed a real chat request (and
a streaming one when the profile streams). Another server that happens to be healthy on the same port cannot pass this
check.

`start` stays in the foreground. Ctrl-C, closing the terminal, or `SIGTERM` stops the server. To keep it running after
you log out, run `start` inside `tmux`, `screen` or your own service manager.

When a site file configures an API key, `start` also prints `API_KEY_REQUIRED` and the file that holds the key. See the
single-node setup page.

If the server stops during boot, `start` prints `CHILD_EXITED_BEFORE_READY` with the server's exit code or signal and
its last `error:` lines. If it is not ready in time, it prints `READINESS_TIMEOUT` with the profile's deadline, the
launcher's own check that was still failing, if there was one, and the server's last lines. In both cases the launcher has already cleaned up.

## Check that it works

From a second terminal on the same machine:

```bash
PORT=<port>                                            # from the READY line, or print-command's http_port
curl -s http://127.0.0.1:$PORT/v1/models
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:$PORT/health/ready     # 200 when ready
```

`/v1/models` returns the model id to use in requests, `max_model_len` (the window you must stay within) and
`configured_max_model_len` (the window the profile asked for). Each profile pins its own port, and two models can pin
the same port, so always take it from `READY` or `print-command`.

To wait for readiness from a script, poll `./launch.sh status`: exit 0 means ready, exit 24 means not ready (stopped,
preparing, starting or failed). Do not treat a timeout as ready.

## Day to day

Use the same bundle, profile and site file for every command on one server.

```bash
./launch.sh status                          # JSON; exit 0 = ready, 24 = not ready
./launch.sh logs --lines 80 --no-follow     # a bounded tail of the server log (1 to 1000 lines)
./launch.sh stop                            # stop the server this bundle started
./launch.sh diagnostics                     # a report you can share, after you read it
```

| `stop` prints | Exit | Meaning |
| --- | --- | --- |
| `STOPPED` | 0 | A clean stop, or already stopped |
| `STOPPED_FORCED: server required SIGKILL; ...` | 24 | The server did not finish its graceful stop in time and the launcher killed it. It has stopped. `diagnostics` records `forced_stop: true` |

Raw logs can hold prompts, answers and local paths. `diagnostics` prints an allow-listed JSON report without them; read
it before you share it.

If a launcher was killed and its server kept running, run `stop` with the same bundle and profile. It stops the
recorded server only if its process identity still matches. `./launch.sh reset-state` clears the launcher's records
(it keeps models, logs and the Python environment); run it only after you have checked that no server from this bundle
is running.

## Update and roll back

Treat a new version as a new install:

1. Stop the old server with the old bundle.
2. Download and verify the new release into a new directory.
3. Run `install-deps`, `doctor`, `setup` and `start` from the new bundle.

Keep the old download directory. To roll back, stop the new server and start the old bundle the same way. Downloaded
models stay in the state directory and are reused when the pin is the same.

## Quick reference

```text
./launch.sh --yes install-deps                               install packages and the private Python environment
./launch.sh doctor [--json | --summary]                      read-only host and bundle checks
./launch.sh print-command [--profile P] [--site F]           what would run; changes nothing
./launch.sh --yes setup [--profile P] [--site F] --accept-model-download
                                                             download and verify the model
./launch.sh verify [--profile P] [--site F]                  check the model again, no download
./launch.sh --yes start [--profile P] [--site F]             run in the foreground until READY, then serve
./launch.sh status [--profile P] [--site F]                  0 = ready, 24 = not ready
./launch.sh logs [--profile P] [--site F] --lines N --no-follow
./launch.sh stop [--profile P] [--site F]                    0 = STOPPED, 24 = STOPPED_FORCED
./launch.sh diagnostics [--profile P] [--site F]             sanitized report
./launch.sh reset-state [--profile P] [--site F]             only after checking nothing is running
./launch.sh --help
```
