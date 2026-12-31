# Launcher command reference

Every runtime bundle has one entry point, `./launch.sh`, in the bundle directory. This page lists its commands: what
each one changes, its options, what it prints on success, its exit codes and the refusals that belong to it. The quick
start and the install and doctor page show the commands in the order you run them; this page is the reference.

Refusal names are quoted as the launcher prints them. Each name has one entry, with its cause and fix, on the
troubleshooting page; the same entries are in the machine-readable error registry (errors.json, schema
`rexl3.errors.v1`) that the troubleshooting page names, for scripts.

## Command line

```text
./launch.sh [--yes] [--allow-driver-change] COMMAND [OPTIONS]
```

| Part | Rule |
| --- | --- |
| `--yes`, `--allow-driver-change` | Go **before** the command. They are passed to the dependency installer, which `install-deps` runs, and `setup` and `start` when the host is not ready. Any other command ignores them |
| `COMMAND` | One of `doctor`, `install-deps`, `setup`, `print-command`, `start`, `status`, `stop`, `logs`, `verify`, `diagnostics`, `reset-state`. Without a command, `./launch.sh` runs `start` |
| `OPTIONS` | Go **after** the command. Which options a command reads is listed in its section |
| `-h`, `--help`, `help` | As the command, or anywhere after it (except after `install-deps`, which takes nothing): prints the usage text and exits 0 |

`--yes` answers yes to the installer's package prompt. It is not consent to a model download: that is
`--accept-model-download`, after `setup` or `start`. `--allow-driver-change` lets the installer change the NVIDIA driver
packages; without it a plan that would change them is refused.

Use the same bundle, `--profile` and `--site` for every command on one server. The launcher keeps its records per
runtime under `${XDG_DATA_HOME:-$HOME/.local/share}/rexl3/<runtime-id>/` (the state directory), and refuses a command
whose profile, site or bundle does not match the record (`INSTANCE_PROFILE_OR_RELEASE_MISMATCH`).

### Options

| Option | Read by | Meaning |
| --- | --- | --- |
| `--profile <name>` | every command except `doctor` and `install-deps` | The profile to use. Default: the bundle's default profile |
| `--site <file>` | every command except `doctor` and `install-deps` | A site file: host, port, model directory or API key for a single node; required for a two-node profile |
| `--accept-model-download` | `setup`, `start` | Allows downloading missing model files |
| `--lines <n>` | `logs` | Lines of the log tail, 1 to 1000. Default 80 |
| `--follow`, `--no-follow` | `logs` | Follow the log, or print the tail and exit (the default). Not both |
| `--rank <n>` | `logs` | Two-node only: which rank's log. Default 0 |
| `--json`, `--summary` | `doctor` | Output form. Not both |

`setup` and `start` accept only `--profile`, `--site` and `--accept-model-download`. `doctor` accepts only `--json` and
`--summary`. `install-deps` accepts nothing after the command.

### Refusals of the command line

These come from `launch.sh` itself, before any check runs. All exit 2 unless noted.

| Message | When |
| --- | --- |
| `Unknown command: <command>` | The command is not one of the eleven |
| `Installer flags must precede install-deps; unexpected extra arguments.` | Anything after `install-deps` |
| `A profile or site option needs a value.` | `setup` or `start` with `--profile` or `--site` and no value |
| `Unsupported startup option; use --profile, --site or --accept-model-download.` | Any other option after `setup` or `start` |
| `RUN_AS_NORMAL_USER` | `start` run as root (for example under `sudo`) |
| `DEPENDENCY_MISSING` (exit 20) | No `python3` on the host for a command other than `install-deps`, `setup` or `start`. Run `./launch.sh --yes install-deps` |

An option a command does not know is refused by its argument parser with a usage message and exit 2.

### Refusals shared by profile commands

Every command that takes `--profile` (all but `doctor` and `install-deps`) first checks the bundle, the profile and the
site file. These refusals can come from any of them:

| Name | Exit | Meaning |
| --- | --- | --- |
| `UNKNOWN_PROFILE` | 2 | The profile is not in this bundle. The message lists the bundle's profiles and its default |
| `CONTRACT_INVALID` | 2 or 23 | The bundle's sealed files do not pass validation. The reason follows the colon; a missing engine binary is named there. Exit 23 when the reason is an integrity failure |
| `INVALID_SITE_OVERLAY`, `UNAPPROVED_SITE_FIELD`, `UNSUPPORTED_SITE_OVERRIDE` | 2 | The site file is not an object, or sets a field this profile does not take |
| `INVALID_HTTP_PORT`, `HTTP_HOST_MUST_BE_LITERAL_ADDRESS`, `UNSAFE_HTTP_BINDING`, `UNSUPPORTED_NONLOOPBACK_SINGLE_BINDING` | 2 | The site's `http_host` or `http_port` is not accepted. A single-node server binds a loopback address only |
| `XDG_DATA_HOME_MUST_BE_ABSOLUTE` | 2 | `XDG_DATA_HOME` is set to a relative path |
| `EXPLICIT_TWO_NODE_SITE_REQUIRED` | 2 | A two-node profile without a site file that names both nodes |
| `INSTANCE_PROFILE_OR_RELEASE_MISMATCH` | 22 | The state directory records a server of another profile, site or bundle of this runtime |
| `ENGINE_BINARY_IDENTITY_FAILED` | 23 | The site's `binary_dir` (one node) does not lead to this version's `rexl3-serve`. The code after the colon says why |
| `RUNTIME_OPERATION_FAILED` | 24 | A file or process operation failed without a named cause. Read the log |

## doctor

```bash
./launch.sh doctor [--json | --summary]
```

**Changes:** nothing. It installs nothing, downloads nothing, takes no lock and starts nothing. It does not read a
profile or a site file.

It runs every static check of the bundle and the host (bundle, inherited environment, platform, pending restart, system
packages, driver module, tools, libraries, python environment, engine binary, gpu) and reports each one. On a terminal
it prints a table, one line per check marked `ok`, `warn`, `FAIL` or `skip`, then a verdict. When the output is piped
or redirected, it prints the passing report as JSON on standard output and every warning and failure on standard
error. `--summary` and `--json` choose the form explicitly.

**On success** the last line of the table is:

```text
Result: DOCTOR_PASS. <n> checks passed. This is a static check: setup and start still verify the model files, disk space, ports and readiness. Machine-readable report: ./launch.sh doctor --json
```

With `--json`, the report on standard output has `"status": "DOCTOR_PASS"`. Warnings (`DRIVER_NOT_YET_QUALIFIED`,
`DEPENDENCY_NOT_YET_QUALIFIED`, `NATIVE_NOT_YET_QUALIFIED`, `REBOOT_PENDING`) do not change the result.

**Exit codes:** 0 when every check passed; otherwise the exit code of the first failure (20, 21 or 23); 2 for
`PROFILE_NOT_READY`; 130 when interrupted.

**Its refusals:** a failed check prints its name, for example `UNSUPPORTED_OS`, `UNSUPPORTED_ARCH`, `UNSUPPORTED_HOST`,
`GPU_ARCH_MISMATCH`, `UNSUPPORTED_ARCHITECTURE`, `EXPECTED_ONE_LOCAL_GPU`, `UNSAFE_INHERITED_ENV`,
`SYSTEM_DEPENDENCY_VERSION_MISMATCH`, `DRIVER_MODULE_MISMATCH`, `NATIVE_VERSION_MISMATCH`, `NATIVE_BINARY_NOT_EXECUTABLE`.
A failure that is not a named check is `DOCTOR_CONTRACT_OR_PROBE_FAILED` (exit 20) or `CONTRACT_OR_BUNDLE_INVALID`
(exit 23); an interruption is `DOCTOR_INTERRUPTED`. The troubleshooting page lists every check failure under "doctor
and host versions".

`DOCTOR_PASS` does not prove that the model is present, that there is disk space, that the GPU is idle, that the port
is free, or that the model answers.

## install-deps

```bash
./launch.sh [--yes] [--allow-driver-change] install-deps
```

**Changes:** system packages and the runtime's private Python environment. It installs only the packages the bundle's
`dependencies.lock.json` names, at accepted versions, using `sudo` for the package step only. It never removes,
downgrades or upgrades another package, never reboots, and changes the NVIDIA driver packages only with
`--allow-driver-change`. It builds a hash-pinned Python environment under the state directory, writes the package
tools' output to a private file under `install-logs/` there, then runs `doctor` on the result. It does not download a
model and starts nothing.

If `python3` itself is missing, the bundle's bootstrap first offers a fixed minimal Python package set from the signed
Ubuntu repositories, and asks before installing it.

Without `--yes` it asks before installing anything; with no terminal to ask on, it refuses with `APPROVAL_REQUIRED`.

**On success:** one progress line per step, stamped with the seconds since the command began, then:

```text
DEPENDENCIES_INSTALLED_AND_VERIFIED: fresh doctor passed; model/start readiness remains separate
Next: ./launch.sh setup prepares the model (add --accept-model-download to let it download; a two-node profile needs --site); see README section 3.
```

**Exit codes:** 0 on success; 2 for an option after the command (`INVALID_INSTALLER_OPTION` or the launcher's own
message) or `PROFILE_NOT_READY`; 20 for a missing approval, privilege, package or restart; 21 for an unsupported
platform; 22 when another installer holds the lock; 23 for an integrity failure; 130 when interrupted. When the final
`doctor` run fails, `install-deps` prints `PREFLIGHT_FAILED` and exits with `doctor`'s exit code.

**Its refusals:** `APPROVAL_REQUIRED`, `INSTALL_DECLINED`, `SUDO_REQUIRED`, `BOOTSTRAP_PRIVILEGE_FAILED`,
`DRIVER_CHANGE_APPROVAL_REQUIRED`, `DRIVER_CHANGE_REQUIRES_IDLE_VERIFIED_GPU`, `REBOOT_REQUIRED`,
`DEPENDENCY_SUPERVISION_UNAVAILABLE`, `DEPENDENCY_COMMAND_FAILED`, `DEPENDENCY_PACKAGE_UNAVAILABLE`, `INSTALL_BUSY`,
`BUNDLE_CHANGED_DURING_INSTALL`, `UNSUPPORTED_INSTALLER_PLATFORM`, `PREFLIGHT_FAILED`,
`DEPENDENCY_VALIDATION_OR_IO_FAILED`, `INSTALL_INTERRUPTED`, and the package-plan refusals (`PACKAGE_REMOVAL_REFUSED`,
`PACKAGE_DOWNGRADE_REFUSED`, `BOOTSTRAP_APT_PLAN_REFUSED` and others). The troubleshooting page lists all of them
under "install-deps".

## setup

```bash
./launch.sh [--yes] [--allow-driver-change] setup [--profile <name>] [--site <file>] [--accept-model-download]
```

**Changes:** if the host does not pass `doctor` yet, first everything `install-deps` changes (it runs the installer with the
same `--yes` and `--allow-driver-change`). Then, for a single-node profile, it downloads the missing model files the bundle's
`model.lock.json` pins into the state directory, and records them as verified. With a site `model_dir` it checks that
directory read-only and never writes to it. For a two-node profile it verifies both nodes over SSH, at the same time, and
downloads nothing. It starts no server.

It begins with the host check (`doctor`). A host that passes goes straight on to the model. On any other the installer runs
first, and the check again after it. Every model file present is hashed. When files are missing,
it prints `MODEL_DOWNLOAD: up to <bytes> bytes into <directory>`; without `--accept-model-download` it asks on a
terminal, and refuses with `MODEL_DOWNLOAD_APPROVAL_REQUIRED` when there is none. An interrupted download resumes at
the same pin on the next `setup`. While it runs, a line every ten seconds says how much has arrived, and when nothing new
has arrived for a minute it says that too: stop it with Ctrl-C and run `setup` again to go on from what is there.

The check of the model reads several files at a time: 92 GiB took 11 seconds on a GB10's own disk. A disk that reports a
moving head is read one file at a time. What the check has read does not stay in the file cache, so the server does not
have to win that memory back first.

**On success:**

```text
[    0.0 s] checking this host (the same checks as ./launch.sh doctor)
[    ... s] host check passed
[    ... s] preparing the model for profile <name>
...
SETUP_VERIFIED
```

If the host check did not pass at first, the installer's own lines, ending with `DEPENDENCIES_INSTALLED_AND_VERIFIED`, come in
between.

**Exit codes:** 0 on success; 2 for usage, profile and site refusals; 20 for a missing approval or download consent;
22 for a busy model lock or too little disk; 23 when a model file or a rank does not match its lock; 24 for a runtime
failure; 130 when interrupted. A failed host check prints `PREFLIGHT_FAILED` and exits with the host check's exit code.

**Its refusals:** `MODEL_DOWNLOAD_APPROVAL_REQUIRED`, `MODEL_DOWNLOAD_DECLINED`, `INSUFFICIENT_MODEL_DISK`,
`MODEL_DOWNLOAD_FAILED`, `MODEL_REVISION_NOT_FOUND`, `MODEL_SETUP_BUSY`, `MODEL_INTEGRITY`,
`EXISTING_MODEL_IDENTITY_FAILED`, `PREFLIGHT_FAILED`, and every refusal of `install-deps`. The troubleshooting page lists
them under "setup, the model and site fields".

## print-command

```bash
./launch.sh print-command [--profile <name>] [--site <file>]
```

**Changes:** nothing. It resolves the profile and the site file and prints what `start` would run. It downloads
nothing, contacts no other node and starts nothing.

**On success:** a JSON object on standard output with the resolved `argv` and `env`, `profile`, `kind`, `http_host`,
`http_port`, `foreground` (always `true`), `api_key` (`configured` or `none`, never the key) and the profile, model
lock, release and site digests. The output can hold local paths; read it before you share it.

**Exit codes:** 0 on success; 2 or 23 for the shared refusals above.

**Its refusals:** only the shared ones.

## start

```bash
./launch.sh [--yes] [--allow-driver-change] start [--profile <name>] [--site <file>] [--accept-model-download]
```

**Changes:** everything `setup` changes, then it starts the server as your user, in the foreground of this terminal.
It holds the runtime's instance lock and, on a single node, the machine's GPU lock while the server runs. It writes
its record (`instance.json`) and a private server log (`logs/<run-id>.log`) in the state directory. It never kills a
process it did not start.

Steps, each printed as one line stamped with the seconds since the command began: the host check, the dependency installer
if that check did not pass, a check that the GPU is idle and the port is free (single node), the model step, the server boot (with the
server's own boot phases), and the profile's test requests. `start` is ready only when the server answered its health
check, listed the expected model and completed a real chat request (and a streamed one when the profile streams).

**On success:**

```text
[    ... s] the server answers; sending the profile's test requests
[    ... s] ready in ... s: host check ... s, model ... s, server boot ... s, first requests ... s
READY: http://127.0.0.1:<port> (foreground; Ctrl-C or launch.sh stop to stop)
```

When the site file sets `api_key_file`, `start` also prints
`API_KEY_REQUIRED: clients send "Authorization: Bearer <key>" with the key in <file>`.

**A smaller window (boot-to-fit).** An engine that boots at a smaller window than the profile's when the memory free
at start-up does not hold the whole window (Ling-3.1) says so in its log, with the window asked for, the window granted
and the least it boots at. `start` reads those three numbers from this launch's log and accepts the smaller window only
when the server's report matches what `/v1/models` states (`configured_max_model_len` is the profile's window and
`max_model_len` the granted one) and the granted window is at or above the server's minimum. It prints a step line and,
before `READY`, a warning on standard error:

```text
[    ... s] server: booted at a <granted>-token window, not the profile's <requested> (boot-to-fit; minimum <minimum>)
BOOT_WINDOW_REDUCED: the server booted at a <granted>-token window, not the profile's <requested> tokens, ...
```

The record (`instance.json`), `status` and `diagnostics` carry `boot_window_fit` with `requested`, `granted` and
`minimum`. Requests are limited to the granted window; stop the server, free host memory and start again for the whole
window. Any other window still fails readiness: a smaller one without the server's report, one that does not match it,
or a larger one.

`start` then keeps running. Ctrl-C, `SIGTERM`, a closed terminal or `./launch.sh stop` from another terminal stops the
server it started and returns.

**Exit codes:** 0 when the server was stopped on request (Ctrl-C, a signal or `stop`), also before it was ready; 2 for
usage, profile and site refusals and `RUN_AS_NORMAL_USER`; 20 for a missing approval or download consent; 21 for an
unsupported platform; 22 for a busy GPU, GPU lock, port or instance; 23 for an integrity failure; 24 when the server
failed to become ready, failed its test requests, or exited on its own; 130 when interrupted before the server step
(during the host check or the installer). A failed host check prints `PREFLIGHT_FAILED`
and exits with the host check's exit code. Use `status`, not the exit of `start`, to decide readiness.

**Its refusals:**

| Name | Exit | When |
| --- | --- | --- |
| `RUN_AS_NORMAL_USER` | 2 | Run as root |
| `GPU_LOCK_BUSY` | 22 | Another REXL3 server or gate on this machine holds the GPU lock |
| `GPU_BUSY_OR_IDLE_PROBE_FAILED` | 22 | Another process uses the GPU, or the idle check could not run |
| `PORT_OCCUPIED_OR_UNAVAILABLE` | 22 | The profile's port cannot be bound |
| `RUNTIME_BUSY` | 22 | Another launcher command of this runtime holds the instance lock |
| `STALE_OR_REUSED_PID_REFUSED`, `ORPHANED_CLUSTER_REFUSED` | 22 | The record names a server that may still be running. Run `stop` first |
| `CHILD_EXITED_BEFORE_READY` | 24 | The server ended during boot. The message gives its exit code or signal and its last `error:` lines |
| `READINESS_TIMEOUT` | 24 | The server was not ready within the profile's readiness deadline, and has been stopped. If the launcher's own check of the ranks, or of the served model and window, was still failing, the message names it |
| `SMOKE_...` names, `MODEL_IDENTITY_MISMATCH`, `MODEL_LIMIT_MISMATCH`, `MODEL_NOT_VALIDATED` | 24 | The server answered, but the model, its limit or a test request was not what the profile expects |
| `OWNERSHIP_LOST_BEFORE_READY`, `SERVER_EXITED` | 24 | The server stopped being this launch's own process, or exited while serving |
| `API_KEY_FILE_MISSING`, `INVALID_API_KEY_FILE`, `UNSAFE_API_KEY_FILE` | 22 | The site's `api_key_file` cannot be used |

A two-node profile adds `CLUSTER_UP_FAILED`, `CLUSTER_STATUS_FAILED`, `CLUSTER_DEGRADED` and `CLUSTER_CLEANUP_FAILED`.
Every refusal of `setup` applies too. The troubleshooting page lists them under "start and boot" and "Two-node
profiles".

## status

```bash
./launch.sh status [--profile <name>] [--site <file>]
```

**Changes:** nothing. When the record says ready, it checks that the recorded process still owns the port and asks
the server for its model identity.

**Output:** one JSON line: `phase` (`stopped`, `preparing`, `starting`, `ready`, `stopping`, `failed`), `api_key`
(`configured` or `none`) and the profile and digests, and `boot_window_fit` (`requested`, `granted`, `minimum`) when the
server booted at a smaller window than the profile's (see `start`). `status` checks the server's window against that
record: a smaller window other than the recorded granted one is not ready. On success:

```text
{"phase": "ready", "api_key": "none", "profile": "<name>", ...}
```

**Exit codes:** 0 only when the phase is `ready` and every check passed; 24 for every other phase (including no
record: `"phase": "stopped"`) and when the ready checks fail; 22 for an ownership conflict.

**Its refusals:** `STALE_OR_REUSED_PID_REFUSED`, `SERVER_OWNERSHIP_MISMATCH` (22); `SMOKE_NOT_VERIFIED`,
`CLUSTER_DEGRADED`, `MODEL_IDENTITY_MISMATCH` (24); `INSTANCE_PROFILE_OR_RELEASE_MISMATCH`.

To wait for readiness from a script, poll `status` until it exits 0, with your own deadline. Treat any exit other than
0 and 24 as a failure.

## stop

```bash
./launch.sh stop [--profile <name>] [--site <file>]
```

**Changes:** stops the server this bundle started with this profile and site. While the `start` that owns it is
running, `stop` asks that `start` to stop its server and waits for it. When that `start` is gone (killed, or its
session ended) and the recorded server is still running, `stop` sends it `SIGTERM`, then `SIGKILL`, only if its process
id and start identity still match the record. It never signals another process. It updates the record.

**On success:**

| Output | Exit | Meaning |
| --- | --- | --- |
| `STOPPED` | 0 | A clean stop, or nothing was running |
| `STOPPED_FORCED: server required SIGKILL; inspect server_exit_code in diagnostics` | 24 | The server did not finish its graceful stop and was killed. It has stopped; `diagnostics` shows `forced_stop: true` |

**Exit codes:** 0 or 24 as above; 22 for a refused stop; 24 when the stop timed out.

**Its refusals:** `INSTANCE_STARTING_RETRY_STOP` (a `start` holds the lock but has not written its record yet: run
`stop` again), `STALE_OR_REUSED_PID_REFUSED`, `INSTANCE_CHANGED_DURING_STOP`, `ORPHANED_CLUSTER_REFUSED` (22);
`STOP_TIMEOUT`, `CLUSTER_CLEANUP_FAILED` (24). The troubleshooting page lists them under "stop, status, logs and
reset-state".

## logs

```bash
./launch.sh logs [--profile <name>] [--site <file>] [--lines <n>] [--follow | --no-follow] [--rank <n>]
```

**Changes:** nothing. It prints the last `--lines` lines (default 80) of the server log of the latest `start`, and
exits. With `--follow` (single node only) it keeps printing new lines until the server's `start` ends. A two-node
profile prints the log of rank `--rank` (default 0).

**On success:** the log lines, exit 0. The log is raw server output: it can hold prompts, answers and local paths.
Read it before you share it.

**Exit codes:** 0 on success; 2 for invalid options; 24 when there is no log yet.

**Its refusals:** `INVALID_LOG_OPTIONS` (`--lines` outside 1 to 1000, or a negative `--rank`),
`NO_OWNED_LOG` (no server has been started from this bundle with this profile and site), and for two nodes
`CLUSTER_LOG_FOLLOW_UNSUPPORTED` and `CLUSTER_LOGS_FAILED`.

## verify

```bash
./launch.sh verify [--profile <name>] [--site <file>]
```

**Changes:** nothing; it downloads nothing. It checks the bundle and hashes every model file the profile uses against
`model.lock.json`. For a two-node profile it verifies both nodes over SSH.

**On success:**

```text
BUNDLE_AND_MODELS_VERIFIED
```

**Exit codes:** 0 on success; 2 for usage, profile and site refusals; 22 when `setup` holds the model lock; 23 when a
file is missing or does not match.

**Its refusals:** `MODEL_INTEGRITY` (a file is missing, changed or not listed; `verify` never downloads, so run
`setup`), `EXISTING_MODEL_IDENTITY_FAILED` (a site `model_dir` does not match), `MODEL_SETUP_BUSY`.

## diagnostics

```bash
./launch.sh diagnostics [--profile <name>] [--site <file>]
```

**Changes:** writes `diagnostics.json` in the state directory. Nothing else.

**On success:** the same report, printed as JSON (schema `rexl3.diagnostics.v1`): `runtime_id`, the profile and the
profile, model lock, release and site digests, the recorded `phase`, `state_matches`, `bundle_integrity`,
`model_revision`, `production_commit`, `forced_stop`, `api_key`, `server_exit_code` and `boot_window_fit` (the
recorded boot's `requested`, `granted` and `minimum` windows when it booted at a smaller window than the profile's, else
`null`). It holds no logs, prompts,
answers, environment values, credentials, host names or paths. Read it before you share it. `phase` is what the record
says, not a fresh check: use `status` for that.

**Exit codes:** 0 on success; 2 or 23 when the bundle does not validate.

**Its refusals:** `DIAGNOSTICS_REFUSED_INVALID_CONTRACT`, printed in place of `CONTRACT_INVALID` so that no file content
reaches the report.

## reset-state

```bash
./launch.sh reset-state [--profile <name>] [--site <file>]
```

**Changes:** deletes the launcher's records of the server (`instance.json` and any pending stop request) in the state
directory. It keeps the models, the logs, the Python environment and your site files. If the record names a server
whose `start` is gone, it first stops that server the way `stop` does. Run it only after you have checked that no
server from this bundle is running.

**On success:**

```text
STATE_RESET: models, logs, dependency environment and user configuration preserved
```

**Exit codes:** 0 on success; 22 when a recorded process may still be running or a command holds the lock; 24 when a
stop it had to make failed.

**Its refusals:** `RUNTIME_BUSY` (a `start` or another command holds the instance lock), `STALE_OR_REUSED_PID_REFUSED`
(a recorded process id is in use), `ORPHANED_CLUSTER_REFUSED`, `UNSAFE_INSTANCE_STATE`.

## Exit codes

| Exit | Meaning |
| --- | --- |
| 0 | Succeeded. For `status`, ready. For `start`, stopped on request |
| 2 | Usage: an unknown command or option, an unknown profile, a refused site field, or a bundle that does not validate |
| 20 | A dependency, privilege, approval, restart or download consent is missing |
| 21 | Unsupported platform or GPU, or an unsafe inherited environment variable |
| 22 | A conflict: a busy GPU, port or lock, too little disk, unsafe state, or a recorded process that may still run |
| 23 | Integrity: the bundle, the engine binary or the model does not match its lock |
| 24 | Runtime: the server did not become ready or stopped; `status` not ready; `stop` had to kill the server |
| 130 | Interrupted |

The troubleshooting page has the same table and every refusal name with its cause and fix.
