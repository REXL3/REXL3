# Troubleshooting

This page is keyed by the name the launcher or the server prints. Find the name, read what it means, do what the row
says. The same entries, with the exact message text, the exit code and the code location, are in
`docs/reference/errors.json` (schema `rexl3.errors.v1`), for scripts and agents.

## Start here

1. Run `./launch.sh doctor`. It runs every static check and marks each `ok`, `warn`, `FAIL` or `skip`. Fix the `FAIL`
   lines from the top, then run it again.
2. Run `./launch.sh status` with the same `--profile` and `--site` you used for `start`. Exit 0 means ready; exit 24
   means not ready.
3. Read the server log: `./launch.sh logs --lines 200 --no-follow` (two nodes: add `--rank 0` or `--rank 1`).
4. Run `./launch.sh diagnostics`. It prints an allow-listed JSON report without logs, prompts or credentials. Read it
   before you share it.

Use the same bundle, profile and site file for every command on one server. Never edit a lock, a hash or a profile to
get past a refusal, and never kill a process the launcher did not start.

## Exit codes of the launcher

| Exit | Meaning |
| --- | --- |
| 0 | Succeeded. Only `status` 0 means the server is verified ready; `stop` returns 0 when already stopped; `doctor` 0 is a static check, not inference |
| 2 | Usage: an unsupported option, profile or site field, or an invalid bundle contract |
| 20 | A dependency, privilege or approval is missing, a package is at a refused version, a restart is required, or model-download consent is missing |
| 21 | Unsupported platform or GPU, or an unsafe inherited environment variable |
| 22 | A conflict: a busy GPU, port or lock, too little disk, an unsafe state path, or a stale process identity |
| 23 | Integrity: the bundle, the engine binary or the model does not match its lock, or a rank failed its identity check |
| 24 | Runtime: the server failed to become ready or stopped, `status` is not ready, or `stop` had to kill the server (`STOPPED_FORCED`) |
| 130 | Interrupted |

A warning (`..._NOT_YET_QUALIFIED`, `REBOOT_PENDING`) does not change the exit code.

## Exit codes of the server

The launcher reports these as `CHILD_EXITED_BEFORE_READY` or `SERVER_EXITED` with the code, and the server's log has the
named event.

| Exit | Log line | Meaning | What to do |
| --- | --- | --- | --- |
| 1 | `error: <reason>` | A refused start after the arguments parsed: the pack's family refused by preflight, a tokenizer or chat template that does not load, no eos_token_id, the port in use, image preprocessing that cannot be set up. | Fix what the error: line names; restarting repeats it. |
| 2 | `<usage message>` | A usage error: an unknown flag, a missing --model, or a flag value that does not parse or is out of range. | Correct the command line. Under the launcher this means the bundle was changed; download it again. |
| 70 | `event=tp_group_lost_exit` | Two-node: a rank lost its peer and ended the group. | Stop and start the whole two-node group again; check the direct link. |
| 70 | `event=exit code=70` | The engine cannot go on: a fatal CUDA or backend error, the engine failing to quiesce, or too many consecutive recoverable step errors. Requests in flight are answered with an error first. | Start again after a pause; report a repeat with the server log. |
| 101 | `error: cannot start the engine: <reason>` | A panic on the engine thread, including a boot refused there: an unvalidated pack, a memory plan that does not fit, a pack the loader refuses. | Read the error: line before it. A memory plan that does not fit usually means other work holds memory: stop it and start again. |
| 134 (SIGABRT) | `event=engine_join_failed` | The engine thread panicked while stopping. | Report it with the server log. |
| 134 (SIGABRT) | `event=progress_watchdog` | The engine's heartbeat was older than the budget of its phase (loading, prefill or steady), so the server aborted (SIGABRT) rather than hold the port. | Start again; report a repeat with the server log. |
| 134 (SIGABRT) | `event=shutdown_watchdog` | The process was still alive the shutdown grace plus 3 s after a stop. | None for a stop you asked for; report a repeat. |
| 134 (SIGABRT) | `event=tp_boot_timeout` | Two-node: the group did not finish booting within --tp-ready-timeout. | Check that both nodes started and can reach each other on the site's tp_port; start the group again. |
| 134 (SIGABRT) | `event=tp_follower_panicked` | Two-node: the follower panicked. | Report it with both ranks' logs. |
| 134 (SIGABRT) | `event=tp_follower_stop_timeout` | Two-node: the follower did not stop inside the grace. | None for a stop you asked for; report a repeat. |
| 134 (SIGABRT) | `event=tp_group_lost_hang` | Two-node: a collective call stuck with a lost peer, so the rank aborted. | Stop and start the whole group; check the direct link. |

## Download, verify and the bundle

The release assets, the extracted bundle and its sealed locks.

| Name | Exit | What it means | What to do |
| --- | --- | --- | --- |
| `BOOTSTRAP_PACKAGE_MAPPING_INCOMPLETE`, `CLUSTER_GROUP_MISSING_OR_AMBIGUOUS`, `CLUSTER_HTTP_BINDING_MISMATCH`, `CLUSTER_KNOBS_NOT_PINNED`, `CLUSTER_MUST_USE_PINNED_LOCAL_BINARY_AND_MANAGED_PACK`, `CLUSTER_NCCL_MUST_BE_EXPLICIT`, `CLUSTER_NODE_MISSING`, `CLUSTER_PROFILE_ARGV_OR_ENV_MISMATCH`, `CLUSTER_PROFILE_DRIFT`, `CLUSTER_REMOTE_IDENTITY_UNSUPPORTED`, `CLUSTER_TIMEOUT_MUST_BE_EXPLICIT`, `COMMAND_INSTALL_MAPPING_MISSING`, `CONTRACT_INVALID`, `CONTRACT_OR_BUNDLE_INVALID`, `CPU_STUB_OR_DIRTY_NATIVE_IDENTITY_REFUSED`, `DEPENDENCY_APT_LIST_INVALID`, `DEPENDENCY_PACKAGE_RECORD_INVALID`, `DEPENDENCY_POLICY_INVALID`, `DEPENDENCY_QUALIFICATION_INVALID`, `DEPENDENCY_VERSION_POLICY_REQUIRED`, `DIAGNOSTICS_REFUSED_INVALID_CONTRACT`, `DRAFT_PATH_MISMATCH`, `DRIVER_RANGE_INCOMPLETE`, `DRIVER_RANGE_INVALID`, `DUPLICATE_PACKAGE_RECORD`, `DUPLICATE_PROFILE_FLAG`, `HTTP_HOST_ARGV_MISMATCH`, `HTTP_PORT_ARGV_MISMATCH`, `INVALID_ATTESTED_CLUSTER`, `INVALID_ATTESTED_TOPOLOGY`, `INVALID_CLUSTER_CLEANUP_BUDGET`, `INVALID_CLUSTER_ENV`, `INVALID_PACKAGE_NAME`, `INVALID_PACKAGE_VERSION`, `LIBRARY_INSTALL_MAPPING_MISSING`, `MISSING_PROFILE_FLAG_VALUE`, `MODEL_CONTRACT_INVALID`, `MODEL_PATH_MUST_BE_MANAGED`, `NATIVE_COMMIT_MISMATCH`, `NATIVE_COMMIT_NOT_BOUND_TO_PRODUCTION`, `NATIVE_CUDA_ARCH_MISMATCH`, `NATIVE_GPU_ARCH_MISMATCH`, `NATIVE_KERNEL_HASH_INVALID`, `NATIVE_PACKAGE_REQUIRES_STRICT_VERSION`, `NATIVE_RELEASE_VERSION_MISMATCH`, `NATIVE_VERSION_CONTRACT_INCOMPLETE`, `NATIVE_VERSION_CONTRACT_INVALID`, `NVIDIA_SMI_INSTALL_MAPPING_MISSING`, `OFFICIAL_HF_CLIENT_PIN_REQUIRED`, `PYTHON_REQUIREMENTS_DUPLICATE`, `PYTHON_REQUIREMENTS_INCOMPLETE`, `PYTHON_REQUIREMENTS_NOT_HASH_LOCKED`, `PYTHON_REQUIREMENTS_NOT_IN_RELEASE`, `PYTHON_REQUIREMENTS_TOO_LARGE`, `RELEASE_DIGEST_ALIAS_MISMATCH`, `RELEASE_IDENTITY_MISMATCH`, `RELEASE_LOCK_INVALID`, `RELEASE_LOCK_MODE_MISMATCH`, `RELEASE_SBOM_MISSING`, `STRICT_SSH_TRUST_REQUIRED`, `UNPINNED_REMOTE_LIBRARY`, `UNRESOLVED_CLUSTER_TOKEN`, `UNRESOLVED_ENV_TOKEN`, `UNREVIEWED_PACKAGE_MAPPING`, `UNSAFE_CLUSTER_ENV`, `UNSAFE_OR_UNRESOLVED_CLUSTER_CONFIG`, `UNSUPPORTED_CLUSTER_ENV_FILE`, `UNSUPPORTED_CLUSTER_RANK_MAP` | 2, 23 | The bundle's sealed contract (profile, locks, cluster file or the engine binary's recorded identity) did not pass validation. A released bundle passes these checks, so the bundle was changed, is incomplete or is not a release. CONTRACT_OR_BUNDLE_INVALID and CONTRACT_INVALID carry the reason after the colon; a missing engine binary is named there. | Do not edit profile.json, the locks or the cluster file. Download the release assets again into a new directory, verify them against the approval and extract again. If it repeats with verified assets, report it with the release tag and the bundle SHA-256. |
| `BUNDLE_INTEGRITY_FAILED`, `BUNDLE_MODE_MISMATCH`, `CONFIGURATION_HASH_MISMATCH`, `EXTRA_MANAGED_FILE`, `PATH_ESCAPES_ROOT`, `RELEASE_INVENTORY_INCOMPLETE`, `SYMLINK_REFUSED`, `UNSAFE_BUNDLE_PATH`, `UNSAFE_OR_MISSING_FILE` | 2, 23 | A file of the extracted bundle differs from the release lock: changed, missing, extra, a link, or with another mode. The message names the file. | Do not edit the bundle or its locks. Download the release assets again into a new directory, verify them against the approval and extract again. If it repeats with verified assets, report it with the release tag and the bundle SHA-256. A missing bin/rexl3-serve or bin/rexl3-cluster is the engine binary: download it from the release as the approval names it and install it with mode 0755. |
| `PROFILE_NOT_READY` | 2 | The directory is not a finished release bundle (for example a development tree). | Use a bundle extracted from a release asset. |

## install-deps

System packages, the package manager and the private Python environment.

| Name | Exit | What it means | What to do |
| --- | --- | --- | --- |
| `APPROVAL_REQUIRED` | 20 | install-deps needs to install packages, was run without --yes, and has no terminal to ask on (for example from a script). | Run ./launch.sh --yes install-deps. |
| `APT_CONFIGURATION_PLAN_UNPARSEABLE`, `APT_PINNED_VERSION_UNAVAILABLE_OR_PLAN_INCOMPLETE`, `APT_PLAN_UNPARSEABLE`, `APT_PLAN_VERSION_MISMATCH`, `BASE_PACKAGE_UPGRADE_REFUSED`, `BASE_PACKAGE_VERSION_CHANGE_REFUSED`, `BOOTSTRAP_APT_PLAN_REFUSED`, `PACKAGE_DOWNGRADE_REFUSED`, `PACKAGE_REMOVAL_REFUSED`, `UNREVIEWED_APT_CONFIGURATION`, `UNREVIEWED_APT_SOLVER_CHANGE` | 20 | The package manager's simulated plan would do something the installer never does: remove, downgrade or change an installed package, install a package the lock does not list, or install a locked package at another version. Nothing was installed. The message names the package; the simulated plan is in the install log. | Resolve the named package with the host administrator (for example finish or undo a half-installed package, or install an accepted version yourself), then run ./launch.sh --yes install-deps again. |
| `BOOTSTRAP_APT_INSTALL_FAILED`, `BOOTSTRAP_APT_PLAN_FAILED`, `BOOTSTRAP_APT_UPDATE_FAILED`, `BOOTSTRAP_DPKG_FAILED`, `DPKG_QUERY_FAILED`, `DPKG_VERSION_COMPARISON_FAILED`, `DPKG_VERSION_READBACK_INVALID`, `SYSTEM_DEPENDENCY_READBACK_FAILED`, `SYSTEM_DEPENDENCY_READBACK_VERSION_FAILED` | 20 | The host package manager (apt or dpkg) failed or returned something the installer could not read. | Check the network, the signed Ubuntu and NVIDIA repositories, and that no other package operation holds the package lock (apt, unattended-upgrades). Fix what the package manager reports, then run ./launch.sh --yes install-deps again. |
| `BOOTSTRAP_BASE_REQUIRED` | 20 | apt, dpkg, coreutils or the systemd tools do not work on this host. | Use a standard Ubuntu 24.04 installation. |
| `BOOTSTRAP_DRAIN_PENDING`, `DEPENDENCY_DRAIN_PENDING` |  | A supervised package command was stopped, and the installer is waiting until its systemd unit and cgroup are verified empty. It keeps its lock until then. | Wait, or ask the host administrator to stop the named unit. Do not kill the installer to get past it. |
| `BOOTSTRAP_PRIVILEGE_FAILED` | 20 | sudo could not be used for the package step. | Run install-deps from an interactive terminal where sudo works for your account. |
| `BOOTSTRAP_PYTHON_READBACK_FAILED`, `HF_CLIENT_DESCRIPTOR_INVALID`, `HF_CLIENT_MISSING`, `HF_CLIENT_REQUIREMENTS_MISMATCH`, `PYTHON_ENVIRONMENT_DESCRIPTOR_MISMATCH`, `PYTHON_ENVIRONMENT_INCOMPLETE`, `PYTHON_ENVIRONMENT_MISSING`, `PYTHON_ENVIRONMENT_NOT_ISOLATED`, `PYTHON_ENVIRONMENT_READBACK_INVALID`, `PYTHON_OR_HF_INSTALL_INCOMPLETE`, `PYTHON_PACKAGE_VERSION_READBACK_FAILED`, `PYTHON_REQUIREMENTS_CHANGED_DURING_INSTALL`, `PYTHON_REQUIREMENTS_SNAPSHOT_READBACK_FAILED`, `UNPINNED_PYTHON_PACKAGE_REFUSED`, `VENV_CONTEXT_READBACK_FAILED`, `VENV_CREATION_READBACK_FAILED`, `VENV_NOT_ISOLATED` | 20, 23 | The runtime's private Python environment is missing, incomplete, not isolated from the system Python, or does not match the hash-locked requirements of this bundle. | Run ./launch.sh --yes install-deps; it rebuilds the private environment. Do not install packages into it with pip yourself. |
| `BOOTSTRAP_SUPERVISION_REQUIRED` | 20 | systemd with cgroup v2 is not running (for example inside a container or chroot). | Run the launcher on the host itself, logged in directly. |
| `BUNDLE_CHANGED_DURING_INSTALL`, `INSTALL_BUSY`, `UNSAFE_INSTALL_LOCK` | 22, 23 | Another installer is running for this runtime, the bundle changed while installing, or the installer lock file is unsafe. | Let the other install finish, then run ./launch.sh --yes install-deps again. Do not change bundle files during an install. |
| `DEPENDENCIES_INSTALLED_AND_VERIFIED` | 0 | install-deps finished and the doctor run after it passed. | Continue with setup. |
| `DEPENDENCY_COMMAND_FAILED`, `DEPENDENCY_COMMAND_INVALID`, `DEPENDENCY_COMMAND_UNAVAILABLE`, `DEPENDENCY_INTERRUPTED`, `DEPENDENCY_OUTPUT_LIMIT`, `DEPENDENCY_SUPERVISION_FAILED`, `DEPENDENCY_SUPERVISION_REQUIRES_MAIN_THREAD`, `DEPENDENCY_TIMEOUT`, `INTERACTIVE_COMMAND_REFUSED`, `PRIVILEGED_COMMAND_REFUSED` | 20 | A package or probe command run by the installer failed, was not found, ran too long, printed too much, was interrupted, or lost its systemd supervision. Its output is kept in a private file under the runtime's install-logs/ directory, named in the message. | Read that file, fix what the tool names (a repository, a package lock held by another operation, the network), then run ./launch.sh --yes install-deps again. Review the file before sharing it. |
| `DEPENDENCY_MISSING`, `LIBRARY_MISSING`, `SYSTEM_DEPENDENCY_MISSING` | 20 | A locked system package, command or library is not installed. | Run ./launch.sh --yes install-deps. |
| `DEPENDENCY_PACKAGE_UNAVAILABLE` | 20 | A locked package version is not offered by the configured repositories. | Install an accepted version (the message names the range) with the host package manager, then run install-deps again. |
| `DEPENDENCY_SUPERVISION_UNAVAILABLE` | 20 | install-deps and doctor run every command as a systemd unit of your login. The text after "Found:" says what this host lacks: systemd, cgroup v2, systemd-run, systemd 255 or newer, or a systemd user session. The last is usual after su or sudo -u, in cron, and in remote-execution tools that open no login session. | Log in directly (SSH or console) as the user who runs the launcher, then run the command again. |
| `DEPENDENCY_VALIDATION_OR_IO_FAILED` | 20 | install-deps failed reading or checking a file and recorded no successful install. | Run ./launch.sh doctor to see which check fails, then install-deps again. |
| `DRIVER_CHANGE_APPROVAL_REQUIRED` | 20 | Installing the locked packages would change the NVIDIA driver, and --allow-driver-change was not given. | Agree the driver change with the host administrator, then run ./launch.sh --yes --allow-driver-change install-deps, or install an accepted 580-branch driver yourself. |
| `DRIVER_CHANGE_REQUIRES_IDLE_VERIFIED_GPU` | 20 | A driver change was asked for but the GPU is not idle or the current driver does not work. | The host administrator must repair or install the driver; the launcher does not. |
| `DRIVER_PACKAGE_UNAVAILABLE` | 20 | The driver build install-deps would install is no longer offered by the configured repositories. | Install any 580-branch driver at or above the tested floor (the message names it) with the host package manager, restart, and run ./launch.sh doctor. |
| `INSTALL_DECLINED` | 20 | You answered no at the install prompt. | Run it again and answer y, or pass --yes. |
| `INSTALL_INTERRUPTED` | 130 | install-deps was interrupted (Ctrl-C or a signal). | Run it again. No server was started. |
| `INVALID_INSTALLER_OPTION` | 2 | An option other than --yes or --allow-driver-change was given to install-deps. | Put --yes and --allow-driver-change before the command and nothing after install-deps. |
| `PREFLIGHT_FAILED` |  | The doctor run that ends install-deps (or begins start) failed. The message repeats the first problem it found. | Run ./launch.sh doctor and fix the FAIL lines from the top. |
| `PYTHON_VERSION_UNSUPPORTED` | 20 | The Python used is not Ubuntu 24.04's base Python 3.12. | Use the system python3 of Ubuntu 24.04. |
| `REBOOT_REQUIRED` | 20 | This install-deps run changed the NVIDIA driver packages. | Restart the machine, then run ./launch.sh doctor. The launcher never reboots. |
| `SUDO_REQUIRED` | 20 | sudo is not available to this account, and packages are missing. | Ask the host administrator to install the packages the message names, or to grant sudo for package installs. |

## doctor and host versions

Static host checks, including the warnings for versions newer than the qualified ones.

| Name | Exit | What it means | What to do |
| --- | --- | --- | --- |
| `CPU_STUB_BINARY_REFUSED`, `DIRTY_NATIVE_BINARY_REFUSED`, `NATIVE_BINARY_ARCH_MISMATCH`, `NATIVE_VERSION_FIELD_INVALID`, `NATIVE_VERSION_OUTPUT_INCOMPLETE`, `NATIVE_VERSION_OUTPUT_INVALID` | 21, 23 | bin/rexl3-serve is not the sealed release build: it is a test build, a build from a modified tree, a binary for another architecture, or its --version output does not have the recorded form. | Download the engine binary the approval names under engine_binaries, check its SHA-256 and install it with mode 0755. |
| `DEPENDENCY_NOT_YET_QUALIFIED` (warning) |  | A CUDA runtime, cuBLAS or NCCL package is newer than its qualified versions, on the same major version. This is a warning; it is accepted. | Nothing is required. Name your versions when you report a problem. |
| `DOCTOR_CONTRACT_OR_PROBE_FAILED` | 20 | doctor could not read a bundle file or run a probe before any named check failed. | Check the bundle (download it again if needed) and run doctor again. |
| `DOCTOR_INTERRUPTED` | 130 | doctor was interrupted. | Run it again. Nothing was changed. |
| `DOCTOR_PASS` | 0 | Every static check passed. | Continue with setup and start; they check the model, disk, port and readiness. |
| `DRIVER_MODULE_MISMATCH` | 20 | The NVIDIA driver packages were upgraded without a restart, so the loaded kernel module is another build. | Restart the machine. The launcher never reboots. |
| `DRIVER_NOT_YET_QUALIFIED` (warning) |  | The NVIDIA driver build is newer than the builds this release was qualified on. This is a warning; it is accepted. | Nothing is required. Name your driver version when you report a problem. |
| `EXPECTED_ONE_LOCAL_GPU` | 21 | nvidia-smi listed no GPU or more than one. | Run on a machine with exactly one GPU, an NVIDIA GB10, and check the driver with nvidia-smi. |
| `GPU_ARCH_MISMATCH` | 21 | The GPU's compute capability is not the one the bundle's kernels were compiled for. | Use the bundle built for this GPU's compute capability, or build REXL3 for it (`REXL3_CUDA_ARCH`). |
| `NATIVE_BINARY_NOT_EXECUTABLE` | 23 | bin/rexl3-serve is not executable. | Run chmod 0755 bin/rexl3-serve in the bundle directory. |
| `NATIVE_NOT_YET_QUALIFIED` (warning) |  | A CUDA library the engine binary loaded reports a newer version than the qualified one, on the same major version. This is a warning; it is accepted. | Nothing is required. Name your versions when you report a problem. |
| `NATIVE_VERSION_MISMATCH` | 23 | A CUDA library the engine binary loaded is older than the qualified one, or the binary is not the sealed build. | Run ./launch.sh --yes install-deps and check that no other CUDA library directory comes first in the loader path; if the binary is wrong, download it again from the release. |
| `REBOOT_PENDING` (warning) |  | The host has a pending restart (/var/run/reboot-required). This is a warning. | Nothing is required. Restart when convenient. |
| `SYSTEM_DEPENDENCY_VERSION_MISMATCH` | 20 | A locked package is below its tested floor, on another major version or built for another CUDA major version; or the driver is not a 580-branch build at or above the floor; or the two driver packages are different builds. | Run ./launch.sh --yes install-deps, or install an accepted version (named in the message) with the host package manager. |
| `UNSAFE_INHERITED_ENV` | 21 | The shell exports variables the launcher refuses to pass on: GPU selection, loader injection (LD_PRELOAD, LD_LIBRARY_PATH), CPU-stub or engine tuning overrides. | Unset them (or start a clean login shell) and run the command again. |
| `UNSUPPORTED_ARCH` | 21 | The host machine (ARM64 or x86-64) is not the one the bundle's engine binary was built for. | Use the bundle built for this host machine, or build REXL3 for it. |
| `UNSUPPORTED_ARCHITECTURE` | 21 | The GPU's compute capability is listed as unsupported in the architecture registry (`architectures.json`). | Run it on a GPU architecture the registry supports; see docs/SETUP.md in the bundle. |
| `UNSUPPORTED_HOST` | 21 | The host machine is listed as unsupported in the architecture registry (`architectures.json`). | Run it on a host machine the registry supports; see docs/SETUP.md in the bundle. |
| `UNSUPPORTED_INSTALLER_PLATFORM` | 21 | The OS is not Ubuntu 24.04 on ARM64, the only platform with a reviewed installer. | Use Ubuntu 24.04 on ARM64. |
| `UNSUPPORTED_OS` | 21 | The host is not Linux. | Use Ubuntu 24.04 on an ARM64 GB10 machine. |
| `UNVERIFIED_ARCHITECTURE`, `UNVERIFIED_GPU`, `UNVERIFIED_HOST` (warning) |  | The GPU architecture, the card or the host machine is allowed but has no qualification receipt for this release (the compute capability matches the bundle's kernels). This is a warning; it is accepted. | Nothing is required. Name your GPU and host when you report a problem. |

## setup, the model and site fields

Profiles, site files, the model download and its verification.

| Name | Exit | What it means | What to do |
| --- | --- | --- | --- |
| `BUNDLE_AND_MODELS_VERIFIED` | 0 | verify finished: bundle and model files match their locks. | None. |
| `DEPRECATED_MODEL_REFUSED` | 2 | The model lock names a model repository this launcher refuses as withdrawn. | Use a current release of this model. |
| `ENGINE_BINARY_IDENTITY_FAILED` | 23 | rexl3-serve failed the check against release.lock.json: the one in the folder the site file's binary_dir names (single node), or the bundle's own before it describes or serves a local pack. The code after the colon says which check, ENGINE_BINARY_MISMATCH for another version's file. | For a site file with binary_dir: remove the field, or correct it to this version's folder. Without one: run ./launch.sh doctor and reinstall the bundle. |
| `EXISTING_MODEL_IDENTITY_FAILED` | 23 | An external model_dir failed the read-only check. The code after the colon says which: UNLISTED_MODEL_DIRECTORY, UNLISTED_MODEL_PAYLOAD, PAYLOAD_HASH_MISMATCH, NONREGULAR_OR_LINKED_FILE or an UNSAFE_ code, or DIRECTORY_MISSING, NOT_A_DIRECTORY or SYMBOLIC_LINK_IN_PATH for the folder itself. | Remove the unlisted entry yourself, or point model_dir at an exact copy of the locked revision. The launcher never edits that directory. |
| `EXISTING_MODEL_ROLES_MISMATCH` | 2 | An external model_dir was given for a profile that also needs a draft model, or for roles the lock does not have. | Use the managed download for this profile, or a site file that matches its model roles. |
| `HTTP_HOST_MUST_BE_LITERAL_ADDRESS` | 2 | http_host is a host name, not an IP address. | Use an IP address literal, for example 127.0.0.1. |
| `INSUFFICIENT_MODEL_DISK` | 22 | Not enough free space for the missing model files plus a 1 GiB reserve. The message gives both figures. | Free space on that filesystem, or set XDG_DATA_HOME to a larger disk before install-deps and setup. |
| `INVALID_HTTP_PORT` | 2 | http_port is not an integer from 1 to 65535. | Fix http_port in the site file. |
| `INVALID_SITE_LOG_REQUESTS` | 2 | log_requests in the site file is neither true nor false. | Write true or false without quotation marks, or remove the field. |
| `INVALID_SITE_OVERLAY` | 2 | The site file is not a JSON object. | Write the site file as a JSON object; see site.example.json. |
| `LOCAL_PACK_NOT_SERVABLE` | 2 | The local pack's record says it is not servable. | Validate the pack (its record must say servable) before serving it. |
| `LOCAL_PACK_NOT_VALIDATED` | 2 | The local pack's record has no validation receipt. | Run the local validation that writes the receipt beside the pack, then generate the profile again. |
| `LOCAL_PACK_RECORD_CHANGED` | 2 | The local pack's record changed after its profile was generated. | Generate the local profile again. |
| `LOCAL_PROFILE_STATE_INVALID` | 2 | A profile generated for a pack made on this machine is not in the local state. | Generate the local profile again with the tool that made it. |
| `MODELS_VERIFIED` | 0 | The model files were verified. | None. |
| `MODEL_DOWNLOAD` | 0 | Informational: how many bytes the download may fetch and where it writes. | None. |
| `MODEL_DOWNLOAD_APPROVAL_REQUIRED` | 20 | The model is not downloaded and --accept-model-download was not given. --yes is not download consent. | Check the size doctor reports, then run ./launch.sh --yes setup --accept-model-download. |
| `MODEL_DOWNLOAD_DECLINED` | 20 | You declined the download at the prompt. | Run setup again with --accept-model-download when ready. |
| `MODEL_DOWNLOAD_FAILED` | 23 | The download stopped at the named file of the pinned revision. | Run setup again; it resumes. If it stops at the same file, check access to huggingface.co and that the revision is still served; a complete copy you hold can be used read-only through model_dir. |
| `MODEL_FINGERPRINT_INVALID` | 23 | The model's recorded fingerprint does not have the expected form. | Download the release assets again into a new directory, verify them against the approval and extract again. If it repeats with verified assets, report it with the release tag and the bundle SHA-256. |
| `MODEL_FINGERPRINT_MISMATCH` | 23 | The engine computed a different fingerprint for the model files than the lock records. | Do not edit the lock. Run setup again to re-verify; report it if it repeats. |
| `MODEL_FINGERPRINT_PROBE_FAILED` | 23 | The engine could not compute the model fingerprint. | Run ./launch.sh doctor, then setup again; report it if it repeats. |
| `MODEL_INDEX_INVALID` | 23 | The model's shard index does not list the shards the lock records. | Run setup again to re-verify; report it if it repeats. |
| `MODEL_INTEGRITY` | 23 | A model file is missing or does not match its lock (size, hash, index or fingerprint). For a missing file the message names it and the setup command. | If the model was never downloaded, run setup with --accept-model-download. Otherwise do not edit hashes: keep the files for diagnosis, and report it. |
| `MODEL_REVISION_NOT_FOUND` | 23 | A download failed and the runtime's Hugging Face client reports that the pack repository no longer has the commit the lock pins (its history was rewritten). Every fresh install of this runtime fails the same way. | Do not edit the lock or retry. Download the locked files from the revision the maintainers name and point the runtime at them: see [The locked model revision is gone](#the-locked-model-revision-is-gone). |
| `MODEL_SETUP_BUSY` | 22 | Another setup for this runtime holds the model lock. | Wait for it to finish, then run setup again. |
| `RESERVED_MODEL_PATH` | 2 | A model file in the lock uses a path the launcher reserves for its own records. | Download the release assets again into a new directory, verify them against the approval and extract again. If it repeats with verified assets, report it with the release tag and the bundle SHA-256. |
| `SETUP_VERIFIED` | 0 | setup finished: the model is present and verified. | Continue with start. |
| `UNAPPROVED_SITE_FIELD` | 2 | The site file has a field the selected profile does not accept. | Remove the field. Each profile lists the site fields it accepts. |
| `UNKNOWN_MODEL_ROLE` | 2 | The site file's pack field names a model role this bundle does not have. | Remove pack from the site file or use a role from model.lock.json. |
| `UNKNOWN_PROFILE` | 2 | The --profile name is not one of this bundle's profiles. The message lists them and the default. | Pass one of the listed names. |
| `UNSAFE_HF_FILENAME` | 2 | A file name in the model lock is not a safe relative path. | Download the release assets again into a new directory, verify them against the approval and extract again. If it repeats with verified assets, report it with the release tag and the bundle SHA-256. |
| `UNSAFE_HTTP_BINDING` | 2 | http_host is an unspecified (0.0.0.0, ::) or multicast address. | Use a specific address. |
| `UNSUPPORTED_NONLOOPBACK_SINGLE_BINDING` | 2 | A single-node profile was given a non-loopback http_host. Single-node servers listen on loopback only. | Use 127.0.0.1 and reach it from other machines through an SSH tunnel or your own proxy. |
| `UNSUPPORTED_SITE_OVERRIDE` | 2 | The site file sets a field this kind of profile cannot take (for example an external model directory on a profile without that binding, or api_key_file on a two-node profile without the attested adapter). | Remove the field, or choose a profile that supports it. |
| `UNUSED_SITE_OVERRIDE` | 2 | A site field was given that the resolved command does not use. | Remove the field from the site file. |
| `XDG_DATA_HOME_MUST_BE_ABSOLUTE` | 2 | XDG_DATA_HOME is set to a relative path. | Set it to an absolute path, or unset it. |

### The locked model revision is gone

A runtime downloads each pack at the exact commit its `model.lock.json` pins. If the pack's repository on Hugging Face
is rewritten later, that commit disappears and `setup` stops with `MODEL_REVISION_NOT_FOUND` (bundles before v0.1.4
show `MODEL_DOWNLOAD_FAILED` at the same file on every retry instead). The lock is still right: the launcher checks
every file's size and SHA-256 against it, whichever revision the files came from. The manual route:

1. Find the revision the maintainers name for the pack, with the same files: the model's pack sheet
   (`docs/packs/<model>.md` in `REXL3/REXL3`), the bundle's `KNOWN_ISSUES.md` or the release notes. If none is named,
   report the runtime id, repository and revision.
2. Download only the files the lock lists for that role, at that revision, with the runtime's own Hugging Face client.
3. Point the runtime at them: a site file `model_dir` for a single-node profile that accepts one, each rank's
   `model_dir` for a two-node profile, or, for a profile with a draft pack, the managed cache directory of the locked
   revision (`${XDG_DATA_HOME:-$HOME/.local/share}/rexl3/<runtime_id>/models/<role>/<locked revision>`). Then run
   `setup`: it hashes every file against the lock before anything is served.

The commands are in the bundle's own troubleshooting page, section "The locked model revision is gone" (its source is
`runtimes/template-v1/docs/TROUBLESHOOTING.md`). The maintainers check every pinned revision daily, so a successor is
usually named before you hit this.

## The state directory

The launcher's records under `${XDG_DATA_HOME:-$HOME/.local/share}/rexl3/<runtime-id>/`.

| Name | Exit | What it means | What to do |
| --- | --- | --- | --- |
| `INVALID_CLUSTER_RUN_ID`, `INVALID_INSTANCE_STATE`, `UNSAFE_INSTANCE_STATE`, `UNSAFE_STATE_DIRECTORY`, `UNSAFE_STATE_FILE`, `UNSAFE_STATE_FILE_TYPE`, `UNSAFE_STATE_PATH`, `UNSAFE_STATE_PERMISSIONS`, `UNSAFE_STATE_SYMLINK`, `UNSAFE_STOP_REQUEST` | 2, 22, 23 | A file or directory in the runtime state directory (${XDG_DATA_HOME:-$HOME/.local/share}/rexl3/<runtime-id>/) is a link, has unsafe permissions or an unexpected type, or holds a record the launcher cannot read. | Make the state directory and its parents yours alone and not writable by group or others. Do not delete records while a server may run: stop it with the same bundle and profile first, then ./launch.sh reset-state if a record is still invalid. |
| `UNSAFE_STATE_OWNERSHIP_OR_MODE` | 23 | A state directory is owned by another user or is writable by group or others. The message names it and the chmod. | Run the launcher as the directory's owner, run the chmod go-w the message gives, or set XDG_DATA_HOME to a directory of your own. |
| `UNSAFE_STATE_PARENT_PERMISSIONS` | 22 | A parent of the state directory is writable by group or others, so another account could replace it. | Remove that write access (chmod go-w), or set XDG_DATA_HOME to a directory only you can write. |

## start and boot

Starting the server and the readiness checks before `READY`.

| Name | Exit | What it means | What to do |
| --- | --- | --- | --- |
| `API_HTTP_FAILURE`, `API_REQUEST_FAILED`, `INVALID_OR_UNBOUNDED_RESPONSE`, `MODEL_IDENTITY_MISMATCH`, `MODEL_IDENTITY_RESPONSE_INVALID`, `MODEL_LIMIT_INVALID`, `MODEL_LIMIT_MISMATCH`, `SMOKE_CHOICES_INVALID`, `SMOKE_CONTENT_MISMATCH`, `SMOKE_EMPTY_RESPONSE`, `SMOKE_IDENTITY_INVALID`, `SMOKE_NOT_COMPLETE`, `SMOKE_RESPONSE_INVALID`, `SMOKE_SSE_AFTER_DONE`, `SMOKE_SSE_CHOICE_INVALID`, `SMOKE_SSE_IDENTITY_INVALID`, `SMOKE_SSE_INCOMPLETE`, `SMOKE_SSE_NOT_COMPLETE`, `SMOKE_USAGE_INVALID`, `SMOKE_USAGE_MISSING` | 24 | The server started, but its answer to the launcher's readiness checks was wrong: /v1/models named another model or window, or the profile's test chat request (or its streaming twin) failed, came back empty, incomplete or malformed. The launcher stopped the server. | Read ./launch.sh logs --no-follow for the server's own errors and run ./launch.sh diagnostics. Check that no other program answers on the port. Report it with the diagnostics; do not change the profile. |
| `API_KEY_FILE_MISSING` | 22 | The site file names an api_key_file that does not exist. | Create the file, or remove api_key_file from the site file. |
| `API_KEY_REQUIRED` | 0 | Informational: the server requires an API key. Clients send "Authorization: Bearer <key>" with the key in the named file. | Give clients the key. |
| `BOOT_WINDOW_REDUCED` (warning) |  | The engine booted at a smaller window than the profile's because the memory free at start-up did not hold the whole window (boot-to-fit, Ling-3.1), and reported it in its log. The launcher checked the report against /v1/models and became ready at the granted window. This is a warning; the server is ready. | Nothing is required to use the granted window. For the profile's whole window, stop the server, free host memory (wait a minute or two after a large job ends) and start again. status and diagnostics show the windows as boot_window_fit. |
| `CHILD_EXITED_BEFORE_READY` | 24 | The server ended during boot. The message gives its exit code or signal and its last error: lines (for example a memory plan that does not fit). | Fix what the server names; the launcher has already cleaned up. ./launch.sh logs with the same profile and site shows the whole log. Read quoted lines before sharing them. |
| `GPU_BUSY_OR_IDLE_PROBE_FAILED` | 22 | The GPU is in use (the message lists up to four processes), or nvidia-smi could not be asked. One server runs per machine. | Stop that workload with its own tool, then start again. Check the driver with nvidia-smi if it could not be queried. |
| `GPU_LOCK_BUSY` | 22 | Another REXL3 server or gate on this machine holds the GPU lock. | Stop it with the launcher or tool that started it, then start again. |
| `INVALID_API_KEY_FILE` | 22 | The API key file does not hold one line of 16 to 512 visible ASCII characters. | Write one such line to the file. |
| `MODEL_NOT_VALIDATED` | 24 | The server reports that the pack it loaded is not validated (or carries a pack warning), so the launcher will not call it ready. | Use the release's pinned model; for a pack made on this machine, validate it first. |
| `OPERATION_INTERRUPTED`, `OPERATION_TIMEOUT`, `RUNTIME_OPERATION_FAILED` | 24 | A launcher operation was interrupted, ran past its time limit, or failed in a way the launcher has no name for. | Read ./launch.sh logs --no-follow and run ./launch.sh diagnostics; run the command again. |
| `OWNERSHIP_LOST_BEFORE_READY` | 24 | The launcher lost its own record of the server (state changed under it) before readiness. | Run ./launch.sh stop with the same bundle and profile, then start again. |
| `PORT_OCCUPIED_OR_UNAVAILABLE` | 22 | The profile's port cannot be bound. Two models can pin the same port. | Find the listener with ss -ltnp, stop it with its own launcher, then start again. |
| `READINESS_TIMEOUT` | 24 | The server was not ready within the profile's deadline. The message gives the deadline, the launcher's own check of the ranks or of the served model and window if one was still failing, and the server's last lines. | If the message names a last failed check, look that code up first. Read ./launch.sh logs --no-follow and ./launch.sh diagnostics; let the cleanup finish. Do not change the sealed timeout. |
| `READY` | 0 | The server answered its health check, listed the expected model and completed the profile's test requests. | Send requests to the printed address. |
| `RUNTIME_BUSY` | 22 | Another launcher command for this runtime holds its instance lock (a server is starting or running). | Use status or stop with the same bundle and profile; wait for a running start to finish. |
| `RUN_AS_NORMAL_USER` | 2 | start was run as root or with sudo. | Run it as your normal user. Only the installer uses sudo, for packages. |
| `UNSAFE_API_KEY_FILE` | 22 | The API key file is a link, or another account can read or write it. | Make it a regular file owned by you with mode 600 (chmod 600). |

## Running: HTTP errors and server events

What a client receives, as `{"error": {"message", "type", "code", "param"}}`, and the server's log events. For HTTP rows the code column is the status.

| Name | Exit | What it means | What to do |
| --- | --- | --- | --- |
| `SERVER_EXITED` | 24 | The server process ended with a non-zero exit while serving. diagnostics records its exit code. | Read ./launch.sh logs --no-follow and ./launch.sh diagnostics; the server exits table says what each code means. |
| `SERVER_OWNERSHIP_MISMATCH` | 22 | The process listening on the port is not the server this launcher started. | Find the listener with ss -ltnp and stop it with its own tool. |
| `SMOKE_NOT_VERIFIED` | 24 | The record says ready but the test requests were never confirmed. | Stop and start again. |
| `client_closed_request` | 499 | The client closed the connection while the request was being prepared. | None; this is recorded for the client that left. |
| `context_length_exceeded` | 400 | The prompt plus the requested output does not fit the served window (max_model_len). The request is refused, not truncated. | Shorten the prompt or lower max_tokens; read max_model_len from /v1/models. |
| `event=drained` | 0 | A clean stop: queued requests were refused and running ones finished. | None. |
| `event=shutdown_flush_timeout` | 0 | A stop could not flush every open response by the end of the grace; the rest were cut. | None; clients of cut responses retry. |
| `invalid_api_key` | 401 | The server was started with an API key and the request had none, a wrong one, another scheme or more than one Authorization header. Health routes need no key. | Send Authorization: Bearer <key>. OpenAI clients send it when given an API key. |
| `invalid_request_error:400` | 400 | The request is malformed or names a field or value this server does not serve; error.message names it and error.param the field. | Read error.message, then remove or correct the field. Unsupported fields are refused by name, never ignored. |
| `invalid_request_error:403` | 403 | The request's Host header names a host the server does not answer to. | Use the server's address or localhost, or have the operator start the server with --allowed-host NAME. |
| `invalid_request_error:404` | 404 | The path is not a route of this server. | Use a path under /v1 (for example /v1/chat/completions) or a health route. |
| `invalid_request_error:405` | 405 | The route exists but not for this HTTP method. | Use POST for generation routes and GET for /v1/models and the health routes. |
| `invalid_request_error:413` | 413 | The request is larger than a limit: body bytes, tools per request, image bytes or similar. error.message names the limit. | Send a smaller request. |
| `invalid_request_error:415` | 415 | The request body was not sent as JSON. | Send Content-Type: application/json. |
| `model_not_found` | 404 | The model field names another model than the one served. | Use the id from GET /v1/models, or leave model out. |
| `request_deadline_too_short` | 400 | The prompt would take longer to read than the server's request deadline allows. | Shorten the prompt, or ask the operator for a longer --request-timeout. |
| `request_timeout` | 504 | The request's deadline (--request-timeout) passed before it finished or was admitted. | Retry with a shorter prompt or a smaller max_tokens, or send fewer requests at once. |
| `server_error` | 500, 503 | An internal step failed while preparing or serving the request. | Retry once; if it repeats, report it with the server log lines around the time. |
| `server_overloaded` | 429, 503 | All slots are busy and the queue is full (429), or the request waited too long or found no capacity (503). A Retry-After header gives the wait. | Retry after the Retry-After delay; send fewer requests at once. |
| `server_shutting_down` | 503 | The server received a stop and no longer admits requests. | Wait for the restart, then retry. |
| `service_unavailable` | 503 | The engine is still loading, or it has stopped ("the engine has stopped: <reason>"). | Wait for GET /health/ready to return 200. If the engine stopped, read the server log; the launcher reports the exit. |

## stop, status, logs and reset-state

Stopping and inspecting a server.

| Name | Exit | What it means | What to do |
| --- | --- | --- | --- |
| `INSTANCE_CHANGED_DURING_STOP` | 22 | The recorded server changed while stop was running. | Run ./launch.sh status, then stop again. |
| `INSTANCE_PROFILE_OR_RELEASE_MISMATCH` | 22 | The command used another bundle, profile or site than the one that started the server. | Use the same bundle, profile and site as start. |
| `INSTANCE_STARTING_RETRY_STOP` | 22 | A start is still in progress. | Run stop again after a moment. |
| `INVALID_LOG_OPTIONS` | 2 | logs was given a --lines value outside 1 to 1000, or options that do not go together. | Use --lines 1 to 1000 and --no-follow. |
| `NO_OWNED_LOG` | 24 | No server has been started from this bundle with this profile and site yet. | A log exists after the first start. |
| `ORPHANED_CLUSTER_REFUSED` | 22 | A two-node server from an earlier launch is still recorded. | Run ./launch.sh stop with the original bundle, profile and site; it runs the cluster down for a matching record. |
| `PROCESS_IDENTITY_UNAVAILABLE` | 22 | The launcher could not read a process's start identity, so it will not signal it. | Run ./launch.sh status; report it with diagnostics. |
| `PROCESS_SIGNAL_REFUSED` | 22 | The kernel refused the safe way to signal the server (pidfd). | Report it with your kernel version and the diagnostics report. |
| `STALE_OR_REUSED_PID_REFUSED` | 22 | The recorded process is gone or its PID now belongs to another process. | Do not signal the PID. Use the original bundle and profile; run ./launch.sh reset-state only after checking nothing from this bundle runs. |
| `STATE_RESET` | 0 | reset-state cleared the launcher's records. Models, logs, the Python environment and your configuration are kept. | None. |
| `STOPPED` | 0 | stop finished cleanly, or the server was already stopped. | None. |
| `STOPPED_FORCED` | 24 | The server did not finish its graceful stop in time and the launcher killed it (SIGKILL). It has stopped. diagnostics records forced_stop: true and the exit code. | None needed; report it if it repeats, with diagnostics. |
| `STOP_TIMEOUT` | 24 | stop could not confirm the server ended in time. | Run ./launch.sh status; ask the host administrator before stopping anything by hand. |

## Two-node profiles

Site fields of a two-node profile, rank identity checks before launch, and the running group. A rank's own reason code appears after `RANK_IDENTITY_FAILED` or `REMOTE_IDENTITY_REFUSED`.

| Name | Exit | What it means | What to do |
| --- | --- | --- | --- |
| `ACCESS_ACL_MODE_MISMATCH`, `ACCESS_ACL_VERIFICATION_FAILED`, `ACCESS_METADATA_CHANGED`, `AMBIGUOUS_MEMBERSHIP_AUTHORITY`, `ANCESTOR_CHANGED`, `FILESYSTEM_VERIFICATION_FAILED`, `INVALID_ACCESS_ACL`, `INVALID_MEMBERSHIP_AUTHORITY`, `INVALID_STATE_NAMESPACE`, `MEMBERSHIP_AUTHORITY_CHANGED`, `MEMBERSHIP_AUTHORITY_UNVERIFIABLE`, `MEMBERSHIP_CHANGED`, `NONCANONICAL_ABSOLUTE_PATH`, `NONREGULAR_OR_LINKED_FILE`, `NSS_MEMBERSHIP_AUTHORITY_MISMATCH`, `UNKNOWN_GROUP_MEMBERSHIP`, `UNSAFE_MEMBERSHIP_AUTHORITY`, `UNSAFE_OWNER`, `UNSAFE_REMOTE_STATE`, `UNSAFE_WRITE_ACCESS_ACL`, `UNSAFE_WRITE_PERMISSIONS`, `UNSUPPORTED_ACCESS_MECHANISM`, `UNSUPPORTED_FILESYSTEM`, `UNSUPPORTED_MEMBERSHIP_AUTHORITY` |  | A rank refused the files the launcher asked it to check: a path in its model_dir or binary_dir (or a parent) is a link, is writable by another account (by mode, ACL or group membership the rank cannot verify), sits on an unsupported filesystem, or changed during the check. It reaches you inside RANK_IDENTITY_FAILED or REMOTE_IDENTITY_REFUSED. A rank's own refusal: it is shown after RANK_IDENTITY_FAILED, REMOTE_IDENTITY_REFUSED or EXISTING_MODEL_IDENTITY_FAILED, which set the exit code (23). | On the named rank, give model_dir, binary_dir and their parents a single owner (the launcher user), remove group and other write access and extra ACL entries, and use real directories on a local filesystem. Then run setup again. |
| `CLUSTER_VALIDATE_FAILED`, `CLUSTER_CHECK_FAILED` | 24 | Before the group starts, `rexl3-cluster validate` or `check` refused the two-node configuration built from the bundle and the site file. | Read ./launch.sh logs --rank 0 --no-follow for the tool's reason; correct the site file (addresses, fabric_interface, hca, tp_port, paths) and start again. |
| `CLUSTER_CLEANUP_FAILED`, `CLUSTER_DEGRADED`, `CLUSTER_LOGS_FAILED`, `CLUSTER_OPERATION_FAILED`, `CLUSTER_STATUS_FAILED`, `CLUSTER_UP_FAILED`, `MATERIALIZED_CLUSTER_CHANGED`, `NO_OWNED_CLUSTER` | 22, 23, 24 | A rexl3-cluster operation on the two-node group failed, or the group stopped being healthy. CLUSTER_DEGRADED means a rank or the leader stopped answering while serving. | Read ./launch.sh logs --rank 0 --no-follow and --rank 1, and ./launch.sh diagnostics. Stop with ./launch.sh stop and the same site, then start again. Report a repeat with the diagnostics. |
| `CLUSTER_LOG_FOLLOW_UNSUPPORTED` | 2 | logs --follow is not available for a two-node profile. | Use --no-follow, repeatedly. |
| `DEPENDENCY_VERSION_MISMATCH`, `INVALID_BINARY_NAME`, `INVALID_NATIVE_VERSION`, `NATIVE_ARCH_MISMATCH` |  | A rank's engine binaries or host packages do not match the release: another build, another architecture, or a package version the release does not accept; or the identity check could not run there. A rank's own refusal: it is shown after RANK_IDENTITY_FAILED, REMOTE_IDENTITY_REFUSED or EXISTING_MODEL_IDENTITY_FAILED, which set the exit code (23). | On that rank, install the engine binaries the approval names (checked by SHA-256) in binary_dir and run ./launch.sh --yes install-deps from the same bundle. Then run setup again on the leader. |
| `DIRECTORY_MISSING`, `NOT_A_DIRECTORY`, `SYMBOLIC_LINK_IN_PATH` |  | A folder is not there, is not a folder, or is reached through a symbolic link, which the launcher never follows: model_dir or binary_dir of the site file, this bundle's own bin folder on a node without binary_dir, or, for a rank, the SSH user's home folder or the run state in it. It is shown after EXISTING_MODEL_IDENTITY_FAILED (model_dir), ENGINE_BINARY_IDENTITY_FAILED (binary_dir on a single node), or RANK_IDENTITY_FAILED or REMOTE_IDENTITY_REFUSED (a rank); those set the exit code (23). | Correct the folder in the site file, on the named node if there are two. For the engine binaries, leave binary_dir out (two nodes: install the same version at the same path on both), or set it to the real folder and not to the updater's current. If both fields are right, look at the SSH user's home folder on that node: it must be a real folder, and the run state in it goes away when it is deleted while the server runs. |
| `ENGINE_BINARY_MISMATCH` |  | rexl3-serve or rexl3-cluster is not the file this version's release.lock.json names, most often because the site file's binary_dir still points to an earlier version. It is shown after ENGINE_BINARY_IDENTITY_FAILED on a single node, and after RANK_IDENTITY_FAILED or REMOTE_IDENTITY_REFUSED for a rank; those set the exit code (23). | Remove binary_dir from the site file, or change it to this version's folder. For two nodes, install the same version on both. |
| `DEPENDENCY_VERSION_MISMATCH_ACROSS_RANKS` | 23 | The two nodes have different versions of the named package. | Install the same version on both; upgrade or hold the package on both together. |
| `DRIVER_VERSION_MISMATCH_ACROSS_RANKS` | 23 | The two nodes run different NVIDIA driver builds. Each may be accepted alone; the pair is not. | Install the same driver build on both nodes. |
| `DUPLICATE_SITE_NODE`, `EXACT_TWO_SITE_NODES_REQUIRED`, `INVALID_SITE_ADDRESS`, `INVALID_SITE_HCA`, `INVALID_SITE_INTERFACE`, `INVALID_SITE_NODE_FIELDS`, `INVALID_SITE_PACK`, `INVALID_SITE_PORT`, `INVALID_SSH_USER`, `PORT_COLLISION` | 2 | A field of the two-node site file has the wrong form: an address, port, network interface, HCA rail, SSH user or node entry, or the same machine for both nodes, or tp_port equal to the HTTP port. | Fix the named field in the site file; copy the bundle's site.example.json for the shape. Nothing was started. |
| `EXPLICIT_TWO_NODE_SITE_REQUIRED` | 2 | A two-node profile was used without --site naming nodes.leader and nodes.follower. | Copy site.example.json, replace its example values and pass --site FILE. |
| `IDENTITY_PROBE_FAILED` |  | The identity check could not run its probe on the rank. A rank's own refusal: it is shown after RANK_IDENTITY_FAILED, REMOTE_IDENTITY_REFUSED or EXISTING_MODEL_IDENTITY_FAILED, which set the exit code (23). | Check the rank's binaries and packages; run setup again. |
| `INVALID_PAYLOAD_PATH`, `MISSING_MODEL_PAYLOAD`, `MODEL_INDEX_MISMATCH`, `PAYLOAD_CHANGED`, `PAYLOAD_HASH_MISMATCH`, `PAYLOAD_SIZE_MISMATCH`, `UNLISTED_MODEL_DIRECTORY`, `UNLISTED_MODEL_PAYLOAD` |  | The model copy in a rank's model_dir (or an external single-node model_dir) is not an exact copy of the locked revision: a file is missing, changed, of another size, or not listed in the lock. A .cache/huggingface/ folder left by hf download is tolerated. A rank's own refusal: it is shown after RANK_IDENTITY_FAILED, REMOTE_IDENTITY_REFUSED or EXISTING_MODEL_IDENTITY_FAILED, which set the exit code (23). | Make model_dir an exact copy of the pinned revision: download the missing files, replace changed ones, remove unlisted files and directories. The launcher never edits that directory. |
| `INVALID_RANK_PID`, `INVALID_RANK_START`, `RANK_ENVIRONMENT_MISMATCH`, `RANK_PROCESS_CHANGED`, `RANK_SAVED_LIFETIME_MISMATCH`, `RANK_STATE_CHANGED`, `WRONG_LEADER_LISTENER`, `WRONG_RANK_ARGV`, `WRONG_RANK_PROCESS` |  | While checking a running two-node server, a rank's process, arguments, environment or listener was not the one this launcher recorded. A rank's own refusal: it is shown after RANK_IDENTITY_FAILED, REMOTE_IDENTITY_REFUSED or EXISTING_MODEL_IDENTITY_FAILED, which set the exit code (23). | Do not signal anything by hand. Run ./launch.sh status and ./launch.sh stop with the same bundle, profile and site; if a rank still runs a server this launcher did not start, stop it with the tool that started it. |
| `NATIVE_VERSION_MISMATCH_ACROSS_RANKS` | 23 | The engine binary reads a different CUDA library version on each node. | Install the same CUDA packages on both nodes. |
| `RANK_IDENTITY_FAILED` | 23 | A rank failed the identity check before launch. The number is the rank; the code in brackets is the rank's own reason, or one that starts with SSH_ when ssh could not hold a session with it. | Pre-stage that rank: exact engine binaries, the complete locked model and the locked packages, with SSH trust set up. Fix the reason code (see its entry) and run setup again. There is no remote download or repair. |
| `RANK_IDENTITY_MISMATCH` |  | A rank's identity reply did not match the request the leader sent (another bundle or an unverified reply). A rank's own refusal: it is shown after RANK_IDENTITY_FAILED, REMOTE_IDENTITY_REFUSED or EXISTING_MODEL_IDENTITY_FAILED, which set the exit code (23). | Run the same bundle on both nodes, check SSH trust to the rank, and run setup again. |
| `RANK_IDENTITY_RESPONSE_INVALID` | 23 | A rank's answer to the identity check could not be read. | Check SSH access to the rank and that it runs the same bundle; run setup again. |
| `REMOTE_HELPER_CHANGED` | 23 | A rank's engine binaries or host packages do not match the release: another build, another architecture, or a package version the release does not accept; or the identity check could not run there. | On that rank, install the engine binaries the approval names (checked by SHA-256) in binary_dir and run ./launch.sh --yes install-deps from the same bundle. Then run setup again on the leader. |
| `REMOTE_IDENTITY_REFUSED` | 23 | The identity helper on a rank refused, with its reason code after the colon. | Fix the reason code on that rank (see its entry). |
| `SITE_API_KEY_FILES_REQUIRED` | 2 | A two-node API key needs both api_key_file (the copy on this machine) and nodes.leader.api_key_file (the file on the leader). | Set both in the site file. |
| `SITE_FABRIC_INTERFACE_PLACEHOLDER` | 2 | fabric_interface still holds the example value from site.example.json. | Replace it with your real interface name. |
| `SITE_FABRIC_INTERFACE_REQUIRED` | 2 | The two-node site file has no fabric_interface. | Set it to your direct-link network interface. |
| `SITE_HCA_PLACEHOLDER` | 2 | hca still holds the example values from site.example.json. | Replace them with your real device:port rails. |
| `SITE_HCA_REQUIRED` | 2 | The two-node site file has no hca. | Set one or more device:port rails of your direct link. |
| `SITE_TP_PORT_REQUIRED` | 2 | The two-node site file has no tp_port. | Set the port the leader opens for the follower. |
| `SSH_CONNECTION_FAILED` |  | ssh failed for another reason than the three below, or the connection ended during the check (for example because the node went down). It is shown after RANK_IDENTITY_FAILED, which sets the exit code (23). | As that account on this machine, `ssh -F /dev/null -o BatchMode=yes USER@ADDRESS true` with the node's user and address from the site file must end without a word. What it prints is the reason. |
| `SSH_HOST_KEY_NOT_TRUSTED` |  | This account has no trusted host key for the node, or the node shows another one. It is shown after RANK_IDENTITY_FAILED, which sets the exit code (23). | Connect once by hand, compare the fingerprint with the one the node itself shows (ssh-keygen -lf on its host key), and accept it only if they match. |
| `SSH_LOGIN_REFUSED` |  | The node refused the login. The launcher uses this account's default key files in ~/.ssh, not ~/.ssh/config and not an ssh agent. It is shown after RANK_IDENTITY_FAILED, which sets the exit code (23). | As that account on this machine, `ssh -F /dev/null -o BatchMode=yes USER@ADDRESS true` with the node's user and address from the site file must end without a word. Add this account's public key to that user's authorized_keys on the node. |
| `SSH_UNREACHABLE` |  | Nothing answered at the node's address from the site file. It is shown after RANK_IDENTITY_FAILED, which sets the exit code (23). | Check the address, that the node is up, and that its SSH server runs. |

## Reporting a problem

Include the release tag, the bundle asset name and its SHA-256, the profile, the exact command, its exit code and the
name it printed, and the `diagnostics` report after you have read it. Name your driver and CUDA package versions when
`doctor` printed a `..._NOT_YET_QUALIFIED` warning. Do not paste raw logs, prompts, credentials or SSH keys.
