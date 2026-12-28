<p align="center">
  <img src="docs/assets/rexl3-logo.jpg" alt="REXL3 logo" width="240">
</p>

# REXL3

REXL3 is an inference engine for **NVIDIA GB10** systems (DGX Spark class, `sm_121`) that serves
EXL3-quantized language models behind an **OpenAI-compatible HTTP API**. It is written in Rust with
CUDA kernels and runs recipes: sealed, hash-pinned per-model runtime configurations that pin the model
pack, the serving profile and every file in the tree.

This repository is the **production** repository. It holds:

- the sealed recipe trees under `runtimes/<family>/<model>/`, each produced by the maintainers'
  approval and promotion tooling ([docs/PROMOTION.md](docs/PROMOTION.md)) and never edited by hand;
- the policy that decides which trees production accepts (`runtimes/templates/APPROVED.json` and
  `runtimes/templates/APPROVALS.json`);
- the stdlib-Python verifier and promotion tools in `tools/`;
- the AGPL-3.0 corresponding source of the engine release (`crates/`, `third_party/`, `testdata/`, `Cargo.toml`,
  `Cargo.lock`, `rust-toolchain.toml`, `SOURCE_BUILD.md`, `SOURCE_IDENTITY.json`), a snapshot of the
  engine source at the release's engine commit.

Engine development, model validation and sealing happen before a release reaches this repository;
the engine source here is a snapshot taken at the release's engine commit, `SOURCE_BUILD.md` says how to build it,
and [docs/REPRODUCIBLE_BUILDS.md](docs/REPRODUCIBLE_BUILDS.md) says what must match for two builds to
give the same binaries.
Rules for contributing are in
[CONTRIBUTING.md](CONTRIBUTING.md); how a recipe gets here is in [docs/PROMOTION.md](docs/PROMOTION.md).

> **Status: v0.1.6 is the latest release.** The v0.1.6 models below are published in the
> [v0.1.6 release](https://github.com/REXL3/REXL3/releases/tag/v0.1.6). The three DeepSeek-V4.1-Flash-1214 recipes were
> sealed on engine commit `1e9a390d13a331532966f54b563ee381bec0f27c`; the other thirteen are those of the
> [v0.1.5 release](https://github.com/REXL3/REXL3/releases/tag/v0.1.5), unchanged, on engine commit
> `5b710c61554ea4a65ba798a32e3405a12ce3a9c1`. The earlier versions stay available: the
> [v0.1.4 release](https://github.com/REXL3/REXL3/releases/tag/v0.1.4), built from engine commit
> `5dc1d10c4cee1364e7a5d69066777a7d1f6afd0e`; the
> [v0.1.3 release](https://github.com/REXL3/REXL3/releases/tag/v0.1.3), built from engine commit
> `0c8bc43cf37318210544cd54da80b5b0bb6ccd76`; the
> [v0.1.1 release](https://github.com/REXL3/REXL3/releases/tag/v0.1.1) and the
> [v0.1.2 release](https://github.com/REXL3/REXL3/releases/tag/v0.1.2) (the same recipes, repackaged),
> both on engine commit `75031112ba1279b6da97d5604be5160648cc9f2c`; and the
> [v0.1.0 release](https://github.com/REXL3/REXL3/releases/tag/v0.1.0), built from engine commit
> `afc9b5dfb69d070a306ffe6696d9b4f96db4ddec`.

## v0.1.6 models

| Model | Version | Architecture | Runtime id | Profiles: context, nodes, port | Vision | Pack sheet |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.8-27B | v7 | `qwen3_5` (family `qwen`) | `qwen38-27b-dflash2-exl3-4.00` | `qwen38-single-262k`: 262,144 tokens, one node, port 8889 | on | [qwen3.8-27b](docs/packs/qwen3.8-27b.md) |
| Qwen3.8-Flash-Next | v6 | `qwen4_exp` (family `qwen_flash_next`) | `qwen38-flash-next-sage-rexl3-3.67` | `qwen38-flash-next-single-262k` (default, DFlash2, 16 slots) and `qwen38-flash-next-single-262k-mtp` (MTP, 2 slots): 262,144 tokens, one node, port 8899 | off | [qwen3.8-flash-next](docs/packs/qwen3.8-flash-next.md) |
| Qwen4-35B-A3B | v2 | `qwen4_moe` (family `qwen4_moe`) | `qwen4-35b-a3b-sage-rexl3-5.89` | `qwen4-35b-a3b-single-262k-mtp` (default, MTP) and `qwen4-35b-a3b-single-262k` (DFlash2): 262,144 tokens, one node, 16 slots, port 8965 | off | [qwen4-35b-a3b](docs/packs/qwen4-35b-a3b.md) |
| CYBER-FROST-3.8 | v3 | `qwen4_exp` (family `qwen_flash_next`) | `cyberfrost-3.8-sage-rexl3-3.35` | `cyberfrost-3.8-single-262k` (default, MTP) and `cyberfrost-3.8-dflash-single-262k` (DFlash2): 262,144 tokens, one node, port 8899 | off | [cyber-frost-3.8](docs/packs/cyber-frost-3.8.md) |
| GLM-5.3-Flash | v5 | `glm` (glm5_next) | `glm53-flash-sage-2.25` | `glm53-flash-single` (default) and `glm53-flash-2.48-dflash-single`: 262,144 tokens, one node, port 8950 | on | [glm-5.3-flash](docs/packs/glm-5.3-flash.md) |
| GLM-5.3-Flash, two nodes | v4 | `glm` (glm5_next) | `glm53-flash-tp2-sage-2.25` | `glm53-flash-tp2-1m`: 1,048,576 tokens, two nodes, port 8950 | on | [glm-5.3-flash-tp2](docs/packs/glm-5.3-flash-tp2.md) |
| RED-SNOW-5.3-Flash, two nodes | v4 | `glm` (glm5_next) | `redsnow-5.3-flash-tp2-sage-4.91` | `redsnow-tp2-512k`: 524,288 tokens, two nodes, port 8952 | on | [red-snow-5.3-flash-tp2](docs/packs/red-snow-5.3-flash-tp2.md) |
| Nemotron-3.5-Super-VL | v5 | `nemotron_h_omni` | `nemotron35-super-vl-sage-3.85` | `nemotron35-super-vl-single-1m`: 1,048,576 tokens, one node, port 9100 | on | [nemotron-3.5-super-vl](docs/packs/nemotron-3.5-super-vl.md) |
| MiniCPM-V-4.7-35B-A3B | v4 | `minicpmv4_7` | `minicpmv47-35b-a3b-rexl3-sage-6.08` | `minicpmv47-single-262k`: 262,144 tokens, one node, port 8889 | on | [minicpm-v-4.7-35b-a3b](docs/packs/minicpm-v-4.7-35b-a3b.md) |
| DeepSeek-V4.1-Flash-1214 | v1 | `deepseek_v41` (family `deepseek-v4.1`) | `dsv41-flash-1214-sage-1.55` | `dsv41-1214-single-262k`: 262,144 tokens, one node, port 8940 | off | [deepseek-v4.1-flash-1214](docs/packs/deepseek-v4.1-flash-1214.md) |
| DeepSeek-V4.1-Flash-1214-Defused | v1 | `deepseek_v41` (family `deepseek-v4.1`) | `dsv41-flash-1214-defused-sage-1.55` | `dsv41-1214-defused-single-262k`: 262,144 tokens, one node, port 8940 | off | [deepseek-v4.1-flash-1214-defused](docs/packs/deepseek-v4.1-flash-1214-defused.md) |
| DeepSeek-V4.1-Flash-1214, two nodes | v1 | `deepseek_v41` (family `deepseek-v4.1`) | `dsv41-flash-1214-sage-2.84` | `dsv41-1214-2.84-tp2-1m`: 1,048,576 tokens, two nodes, port 8940 | off | [deepseek-v4.1-flash-1214-tp2](docs/packs/deepseek-v4.1-flash-1214-tp2.md) |
| DeepSeek-V4.1-Flash-1017 | v4 | `deepseek_v41` (family `deepseek-v4.1`) | `dsv41-flash-1017-sage-1.55` | `dsv41-single-262k`: 262,144 tokens, one node, port 8940 | off | [deepseek-v4.1-flash-1017](docs/packs/deepseek-v4.1-flash-1017.md) |
| DeepSeek-V4.1-Flash-1017, two nodes | v4 | `deepseek_v41` (family `deepseek-v4.1`) | `dsv41-flash-1017-sage-rexl3-1.55` | `dsv41-tp2-1m`: 1,048,576 tokens, two nodes, port 8940 | off | [deepseek-v4.1-flash-1017-tp2](docs/packs/deepseek-v4.1-flash-1017-tp2.md) |
| Ling-3.1-Flash-1019 | v4 | `bailing_moe_v3` | `ling31-flash-1019-sage-1.51` | `ling31-single-262k`: 262,144 tokens, one node, port 8889 | off | [ling-3.1-flash-1019](docs/packs/ling-3.1-flash-1019.md) |
| Inkling-2-Mini | v2 | `inkling2_loop` | `inkling2-mini-sage-4.23` | `inkling2-mini-single-262k`: 262,144 tokens, one node, port 8961 | on | [inkling-2-mini](docs/packs/inkling-2-mini.md) |

Notes on this table:

- The three **DeepSeek-V4.1-Flash-1214** recipes are new in v0.1.6.
- In v0.1.5 every recipe moved to one engine build. Replies change on both **DeepSeek-V4.1-Flash-1017** recipes, and on the
  Qwen, Ling-3.1 and MiniCPM-V chat formats a tool result must be sent as a `tool` message: see the v0.1.5 release notes,
  "Breaking changes".
- **Qwen3.8-Flash-Next** serves, from version 5 (v0.1.4) on, the pack `r0b0tlab/Qwen3.8-Flash-Next-EXL3-3.67bpw-SAGE-REXL3`, under a
  runtime id of its own. Its default choice drafts with DFlash2 at 16 slots; the MTP head is the opt-in choice. The
  `qwen38-flash-next-single-262k-draft` choice of earlier versions is gone.
- **GLM-5.3-Flash, single node,** and **CYBER-FROST-3.8** have two choices each; the second is the opt-in
  drafting choice.
- **Inkling-2-Mini:** its `profile.json` also lists two choices for a 24 GiB card (`inkling2-mini-sm86-single-64k`
  and `inkling2-mini-sm86-dflash-single-64k`), which are not part of the release; use the GB10 choice.
- **RED-SNOW-5.3-Flash** has no single-node recipe.
- **Two-node profiles need an API key** from v0.1.4 (below, and the v0.1.4 release notes, "Breaking changes").
- A pack sheet names the version it describes. Where that is an earlier version than this table's, the
  release notes hold the current version's figures.

## New models in the build of `main`

These four are in no release yet. They come with the build that [`updates/main.json`](updates/main.json) names, and
`rexl3-update.sh install main` installs them with every other model. They passed the full gate and the quality suite on
that build.

| Model | Version | Architecture | Runtime id | Profiles: context, nodes, port | Vision | Pack sheet |
| --- | --- | --- | --- | --- | --- | --- |
| NemoChonk-Nano-95B-A7B-Preview | v1 | `nemochonk` | `nemochonk-nano-95b-a7b-sage-rexl3-5.06` | `nemochonk-nano-single-262k`: 262,144 tokens, one node, port 8975 | on | [nemochonk-nano-95b-a7b](docs/packs/nemochonk-nano-95b-a7b.md) |
| NemoChonk-Flash-422B-A24B-Preview, two nodes | v1 | `nemochonk` | `nemochonk-flash-422b-a24b-tp2-sage-rexl3-2.72` | `nemochonk-flash-tp2-262k` (default, 4 slots, images) and `nemochonk-flash-tp2-1m` (1,048,576 tokens, 2 slots, text only): two nodes, port 8976 | on | [nemochonk-flash-422b-a24b](docs/packs/nemochonk-flash-422b-a24b.md) |
| LFM3-1.7B | v1 | `lfm3` | `lfm3-1.7b-sage-rexl3-8.00` | `lfm3-1.7b-single-262k`: 262,144 tokens, one node, port 8966 | off | [lfm3-1.7b](docs/packs/lfm3-1.7b.md) |
| LFM3-VL-2B | v1 | `lfm3` | `lfm3-vl-2b-sage-rexl3-8.00` | `lfm3-vl-2b-single-128k`: 128,000 tokens, one node, port 8967 | on | [lfm3-vl-2b](docs/packs/lfm3-vl-2b.md) |

Their weights have licences with limits on commercial use. Each pack sheet names its licence.

## First release (v0.1.0) models

| Model | Architecture | Runtime id | Profiles: context, nodes, port | Vision |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B | `qwen3_5` (family `qwen`) | `qwen38-27b-dflash2-exl3-4.00` | `qwen38-single-262k`: 262,144 tokens, one node, port 8889 | on |
| Qwen3.8-Flash-Next | `qwen4_exp` (family `qwen_flash_next`) | `qwen38-flash-next-exl3-3.05` | `qwen38-flash-next-single-262k`: 262,144 tokens, one node, port 8899 | off |
| GLM-5.3-Flash | `glm` (glm5_next) | `glm53-flash-2.25bpw-sm121` | `glm53-flash-single`: 262,144 tokens, one node, port 8950; `glm53-flash-tp2-1m`: 1,048,576 tokens, two nodes, port 8950 | on |
| Nemotron-3.5-Super-VL | `nemotron_h_omni` | `nemotron35-super-vl-sage-3.85` | `nemotron35-super-vl-single-1m`: 1,048,576 tokens, one node, port 9100 | on |
| DeepSeek-V4.1-Flash-1017 | `deepseek_v41` (family `deepseek-v4.1`) | `dsv41-flash-1017-sage-1.55` | `dsv41-single-262k`: 262,144 tokens, one node, port 8940 | off |

The runtime id is the prefix of that model's release asset names. A model with a single-node and a
two-node profile ships as two independent runtime units: `tp1` (single node) as `<model>`, and `tp2`
(two nodes) as `<model>-tp2`. They are packaged, sealed and approved separately, so a `tp1` unit never
waits on its `tp2` sibling. In v0.1.0 the GLM-5.3-Flash approval is the combined approval 1
(`glm53-flash-2.25bpw-sm121`) covering both `glm53-flash-single` and `glm53-flash-tp2-1m`; from v0.1.1
GLM-5.3-Flash ships as two units, `glm-5.3-flash` (single node, version 2) and `glm-5.3-flash-tp2`
(two nodes, version 1). The
release page and each recipe's sealed `profile.json` are authoritative: a sealed runtime id, profile
or port can differ from the table above. A recipe with vision off says so in its `KNOWN_ISSUES.md`.

**The `tp2` two-node profiles** (GLM-5.3-Flash's `glm53-flash-tp2-1m`, RED-SNOW-5.3-Flash's
`redsnow-tp2-512k` and DeepSeek-V4.1-Flash-1017's `dsv41-tp2-1m`) listen on the leader node's network
address, not on localhost, and the server has no request log. From v0.1.4 they need an API key:
`rexl3-serve` does not start on a network address without one, so name a key file in the site file
(`api_key_file` and `nodes.leader.api_key_file`; the recipe's `docs/SETUP.md` has the steps), and
clients send `Authorization: Bearer <key>`. The key is sent in clear text, and the link between the two
nodes is not encrypted: run them on a private, trusted network, or behind a firewall or an SSH tunnel.
Recipes of v0.1.3 and earlier have no API key at all.

## Supported hardware

- **Single node: NVIDIA GB10** (DGX Spark class) — Ubuntu 24.04 on ARM64, 128 GB unified memory.
  The engine's kernels target `sm_121`. Other GPUs, OSes or architectures are not supported.
- **Two nodes (tensor parallel, TP=2):** two GB10 systems on a fabric NCCL can use (measured over
  RoCE). Only two ranks are operationally verified; larger groups are built but unmeasured on a real
  fabric and are not part of a release.

See [docs/USER_GUIDE.md](docs/USER_GUIDE.md) for the full requirements list (GPU, memory, disk,
privileges, network, GitHub access).

## How releases work

There is **one versioned product release** — the engine and its recipes ship together — not a release
per runtime. Versioning is SemVer 0.x; the first release is **v0.1.0**.

- Releases are cut from an agreed group of models listed in the release manifest; v0.1.0's current
  manifest holds the five already-sealed models (Qwen3.8-27B, Qwen3.8-Flash-Next,
  GLM-5.3-Flash, Nemotron-3.5-Super-VL and DeepSeek-V4.1-Flash-1017).
  Each model enters prod through its own `model/<model>` PR, validated
  (LOCAL-VALIDATION v1) and approved by the maintainer who did not submit it; the release is cut
  only after every in-scope model PR has been validated and merged. No model gets its own release or
  release candidate; a later release may add a single newly validated model as a new version only
  after v0.1.0 is released.
- Every model in a release is either sealed on the release's freeze commit, or carries forward a previously
  sealed approval whose newer engine commits do not touch its scope, or re-seals on the new engine
  build with carried gate receipts; the freeze exists only so the whole group is validated on one
  engine build, and is never a release per model.
- A release is a `v<X.Y.Z>` tag on the prod repository. Per-runtime releases are retired; a release
  contains the bundle archives and `approval.json` records for every recipe in it (published either per
  model, as in v0.1.0–v0.1.4, or packed into one `rexl3-runtimes-v<X.Y.Z>.tar.gz` archive when the
  manifest carries `runtime_assets`), the engine binaries, and the engine corresponding source.
- Releases are immutable: a bad release is superseded by a patch release, never edited.
- Between releases, tested fixes and new models will be installable from `main` as soon as they merge. This starts with
  the first tested build; [CONTRIBUTING.md](CONTRIBUTING.md) section 11 describes it.
- Cutting a release is a maintainer ceremony following [docs/RELEASING.md](docs/RELEASING.md); agents
  never create or publish releases.

## Install and run a recipe

A **recipe** is one sealed runtime tree: the model, its serving profile, and the launcher. Operators
install a released recipe from the release's assets, never from a development checkout.

Everything is public: installing needs no GitHub account, no login and no GitHub CLI, only `curl`,
Python 3.11 or later, `bash` and coreutils, as on any Ubuntu 24.04 host. From v0.1.4 each release carries
an install script, `rexl3-install.sh`. This command downloads it, checks its SHA-256, and only then runs
it. The SHA-256 in the command is that of the v0.1.6 script, the value the v0.1.6 release notes list
under "Assets and checksums"; for a later release, use the value its notes list:

```bash
TAG=v0.1.6
RUNTIME_ID=<runtime-id>                  # from the model table, e.g. qwen38-27b-dflash2-exl3-4.00
curl -fsSLO --proto '=https' "https://github.com/REXL3/REXL3/releases/download/$TAG/rexl3-install.sh" &&
  echo "5191e99989ca71892bb40fc88250dedb0c0280af679986acce8f9c37d3be0386  rexl3-install.sh" | sha256sum -c - &&
  bash rexl3-install.sh --tag "$TAG" --runtime-id "$RUNTIME_ID"
```

To read the script before you run it, run the `curl` line alone, open `rexl3-install.sh`, compare
`sha256sum rexl3-install.sh` with the release notes, then run the `bash` line.

The script runs as your normal user: it refuses to run as root (`RUN_AS_NORMAL_USER`) and never uses
`sudo`. It does not check the host's operating system, machine type or GPU; the launcher's `doctor` and
`install-deps` do that after the install. It reads your model's version and its approval's SHA-256 from
the release manifest in this repository at the tag (`releases/<tag>/manifest.json`), then checks each
file against a SHA-256 before it uses it: the approval against the manifest, the bundle, every file in it
and each engine binary against the approval. Only then does the tree appear in
`~/rexl3/<tag>/<runtime-id>`, with the approval, manifest and bundle archive kept beside it in
`<runtime-id>.release/` for updates, rollback and bug reports. It refuses a destination that already
exists. Any failed check stops it with a non-zero exit and removes what it downloaded. If a check fails,
run it again, and if it still fails report it (see "Reporting a problem" below). Releases before v0.1.4
do not carry the script. To install without it, follow section 4 of the [user guide](docs/USER_GUIDE.md).

Then run the launcher lifecycle:

```bash
cd "$HOME/rexl3/$TAG/$RUNTIME_ID"
./launch.sh --yes install-deps                # pinned system packages (asks for sudo), private Python env
./launch.sh doctor                            # read-only checks; must exit 0
./launch.sh print-command                     # the exact command, including the profile's port
./launch.sh --yes setup --accept-model-download   # downloads and verifies the pinned model
./launch.sh --yes start                       # foreground; verified READY before serving
```

From v0.1.3 the launcher judges host packages by known-working versions, not by one exact build. Any
NVIDIA 580-branch driver build from 580.142 is accepted. A build after 580.178.04, the highest that
v0.1.3 was qualified on, prints the warning `DRIVER_NOT_YET_QUALIFIED` and the command continues.
`DEPENDENCY_NOT_YET_QUALIFIED`, `NATIVE_NOT_YET_QUALIFIED` and `REBOOT_PENDING` are warnings in the same
way. Results on a version newer than the qualified ones are not covered by the release's qualification
evidence. A two-node recipe also needs `libnccl2` 2.30.7 or later, the same version on both nodes.
Section 8 of the [user guide](docs/USER_GUIDE.md) lists what is still refused.

The recipes of v0.1.1 and v0.1.2 pin the driver packages at exactly `580.173.02-0ubuntu0.24.04.1`, and
their `install-deps` and `doctor` exit 20 on a host that has moved past that build: see "Known issues"
in the [v0.1.1 release notes](releases/v0.1.1/NOTES.md), or use v0.1.3.

Run the launcher as your normal user, never with `sudo`. `--yes` approves routine package
installation only; the model download needs the separate `--accept-model-download` consent. From a
second terminal:

```bash
PORT=<port>                                                    # from print-command (--port)
curl -s http://127.0.0.1:$PORT/v1/models                       # the served model id and effective window
curl -s http://127.0.0.1:$PORT/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"<id from /v1/models>","messages":[{"role":"user","content":"Reply with the single word: ready"}],"max_tokens":512}'
```

Each profile pins its own port (`http_port` in `profile.json`; the model table above lists them), and
two recipes can pin the same port, so take it from `print-command` and never assume one. `./launch.sh status`, `logs`, `stop`, `verify` and `diagnostics`
operate from a second terminal. The server has no TLS, and from v0.1.4 an optional API key (site option
`api_key_file`; required for two-node profiles). A single-node profile
binds `127.0.0.1` only; a two-node profile binds the leader's address from your site file, so keep both
nodes on a private network or firewall the port (see [SECURITY.md](SECURITY.md) and
[docs/USER_GUIDE.md](docs/USER_GUIDE.md) section 2.2).

`launch.sh` commands: `doctor`, `install-deps`, `setup`, `print-command`, `start`, `status`, `stop`,
`logs`, `verify`, `diagnostics`, `reset-state`. `install-deps` and `--yes`/`--allow-driver-change`
precede the command; `--profile`, `--site` and `--accept-model-download` follow it.

### Stay up to date

One script shows, installs and switches versions. A version holds every model; you pick a version, never a model. Get the
script and the installer it uses once:

```bash
mkdir -p ~/rexl3/tools && cd ~/rexl3/tools &&
  curl -fsSLO --proto '=https' "https://raw.githubusercontent.com/REXL3/REXL3/main/tools/{rexl3-update.sh,rexl3-install.sh}"
```

| Command | What it does |
|---|---|
| `bash rexl3-update.sh check` | Shows the version in use, the latest release and the latest `main` |
| `bash rexl3-update.sh install latest` | Installs the latest release |
| `bash rexl3-update.sh install main` | Installs the latest `main`: tested fixes and new models before the next release |
| `bash rexl3-update.sh install v0.1.6` | Installs that release (v0.1.6 or later), also to go back to it |

`~/rexl3/current` always points at the version in use, so start your model from there:

```bash
cd ~/rexl3/current/<runtime-id> && ./launch.sh --yes start
```

- **Nothing updates by itself**, and the script never stops a server. It refuses to switch while one runs, keeps what it
  downloaded, and tells you which one to stop.
- **Going back is instant.** Installed versions stay in `~/rexl3/<version>/`; a version is a download of 0.5 to 0.9 GB and
  takes about as much on disk. Delete a version's folder when you no longer want it.
- **Weights are kept.** They are downloaded again only when a model's pack changes.
- **A model that is new to your machine** still needs the steps above once: `install-deps`, `doctor`, `setup`.
- **Two-node models:** run the same command on both nodes before you start. Two different builds refuse to work together.
  Leave `binary_dir` out of the site file, or remove it once: it would keep pointing at the version you had before.
- Every file is checked against its SHA-256 before it is used. On `main` that list is `updates/main.json` in this
  repository.

## Recipe structure

Recipes live under `runtimes/<family>/<model>/`, lowercase, for example
`runtimes/qwen3.8/qwen3.8-27b/`. The `<model>` name never carries a quantization format, bit width or
draft method; those live in `MODEL.json` and the sealed approval.

```
runtimes/
  <family>/
    <model>/
      MODEL.json        # reviewed metadata (schema rexl3.prod-model.v1): schema, family, model,
                        # display_name, architectures, engine_family, runtime_id, and pack
                        # (required key: format; descriptive keys may include bits, draft,
                        # target_repo, draft_repo, vision_does_not_fit)
      LATEST            # one line: the current sealed version, e.g. v1
      v<N>/             # the sealed tree, produced by tools/promote_runtime.py; never edited
        approval.json   # who approved which bytes: source commit, tree, template, archive hashes
        profile.json    # the serving profile: argv, env, capabilities, smoke request
        model.lock.json # the pinned model repository, revision and per-file hashes
        launch.sh       # the launcher (the command lifecycle above)
        KNOWN_ISSUES.md # what was and was not qualified, behaviour to expect
        docs/           # SETUP and TROUBLESHOOTING for this recipe
        sbom/           # software bill of materials
        dependencies.lock.json, requirements-runtime.lock, LICENSE, NOTICE, ...
  templates/
    APPROVED.json        # template versions and digests production accepts
    APPROVALS.json       # approval registry: the protected anchor for each tree
```

`APPROVALS.json` keys are `<family>/<model>/v<N>`; each entry pins the approval hash, the source
commit and tree, and the runtime id. The verifier (`verify`, section "Checks and CI" below) requires
every tree under `runtimes/` to match a registry entry exactly — file inventory, hashes, sizes and
modes — and refuses a template digest that is not in `APPROVED.json`. `APPROVED.json` maps each
template version to one approved digest or to a list of approved digests (trees sealed against an
earlier digest of a version keep verifying); an unlisted version or digest is refused.

## Run your own model or recipe (advanced)

Advanced users can point the engine at their own model directory or pack with the server binary
`rexl3-serve` (built from this repository's engine source, see `SOURCE_BUILD.md`), e.g.:

```bash
rexl3-serve --model <model-dir> [--draft <draft-dir>] --host 127.0.0.1 --port 8889 \
  --slots 8 --max-model-len 262144 [--kv-dtype fp16|q4|int8] [--spec auto|mtp|copy|none] \
  [--prefix-cache on|off] [--prefix-cache-mib N] --served-model-name NAME
```

- **Pack fingerprints:** every boot checks the pack before any plan or weight load. Only packs on the
  engine's validated fingerprint list boot without extra flags; `--verify-pack` checks the shard
  CRC-32s, `--print-fingerprints` prints the fingerprints, and `--print-crc32` prints shard CRCs.
- **Unvalidated pack override:** a pack that is not on the validated list is refused unless you
  explicitly pass `--allow-unvalidated-pack`. This is a deliberate, explicit override — never a
  default.
- **Your own profile:** a runtime profile is a JSON file (`rexl3.runtime-profile.v1`) that pins argv,
  environment, capabilities and the model lock. Writing a new profile and getting it sealed is the
  promotion path described in this repository's [docs/PROMOTION.md](docs/PROMOTION.md) and
  [CONTRIBUTING.md](CONTRIBUTING.md).

## Engine features

All details below are read from the engine source in this repository (`crates/`).

### OpenAI-compatible API

| Route | What it does |
| --- | --- |
| `GET /v1/models` | served model id, effective/configured window, reasoning controls, pack validation status |
| `POST /v1/chat/completions` | chat; streaming (`"stream": true`, SSE ending in `[DONE]`); tool calls (`tool_choice` `auto` or `none`); images; video frames; reasoning returned as `reasoning_content` |
| `POST /v1/completions` | plain completion |
| `POST /v1/chat/completions/render` | the rendered prompt's token ids, nothing generated |
| `POST /v1/decisions` | decision endpoint |
| `POST /tokenize` | tokenizer |
| `GET /health/live` | 200 while the process answers |
| `GET /health`, `/health/ready`, `/v1/health` | 200 when ready; 503 while loading/draining/failed; under TP=2 the body carries `tensor_parallel` |
| `GET /metrics` | Prometheus text: requests, queue, tokens, speculation, prefix-cache counters, build info |

From v0.1.4 chat completions serve `response_format` `json_object` and `json_schema`, and
`presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` are applied exactly where
`GET /v1/models` lists them under `sampling` (v0.1.3 and earlier refuse all of these). `n` other than 1,
`tool_choice` `required`/named function and per-token logprobs are refused by name with a 400. From v0.1.3 `parallel_tool_calls` is accepted: `true`, null
or absent returns every tool call the reply makes, and `false` ends the reply at its first complete
tool call. Earlier releases refuse the field with a 400.

### Speculative decoding

Drafting is on and is the engine's invariant: **a drafted reply is byte-identical to the serial
reply** — speculation changes speed, never text. Modes: `--spec auto` (default), `mtp`, `copy`,
`none` (serial; `--no-drafts`). `--spec-tree`/`--no-spec-tree` control the draft tree. Drafters are
per-family: native draft heads where the model has them (e.g. Qwen's DFlash2, GLM/NextN in-pack, the
DeepSeek DSpark stages, Nemotron's MTP head). `usage.spec` reports drafted/accepted token counts; the
metrics expose the same counters.

### Prefix caching

On by default (`auto`): the engine keeps state of earlier prompts and reuses a shared beginning.
`--prefix-cache on|off` and `--prefix-cache-mib N` (MiB; 0 disables) control it. `usage.prompt_tokens_details.cached_tokens` reports what was reused; a cached reply equals the uncached one. The automatic cap is at most half the spare memory and 8 GiB.

### KV cache formats

`--kv-dtype fp16` (default) | `q4` (DeepSeek-V4.1) | `int8` (Nemotron, opt-in). Environment
equivalents: `REXL3_DSV41_KV` (q4) and `REXL3_KV_DTYPE` (int8/fp16). fp8 was evaluated and rejected.

### Tensor parallel / cluster

TP=2 is measured over RoCE (NCCL): sharded attention, weights halved per node, vision tower on rank
0. Start a pair with `rexl3-cluster` and a cluster JSON file (validate/check/up/status/down/logs/
supervise over ssh), or by hand with `--tp-ranks 2 --tp-rank 0|1 --tp-peer <leader-ip>:<port>`
(env: `REXL3_TP_RANKS`, `REXL3_TP_RANK`, `REXL3_TP_PEER`, timeouts). A boot gate compares identity
between ranks and refuses a mismatch before any weight is read. Only two ranks are verified.

### Vision

Image input is inline base64 in a data URI (`image_url` part). Remote HTTPS image URLs are off unless
`--image-urls on` (policy-guarded). `--no-vision` disables the tower (a released profile runs it only
with a vision declaration; see the capability contract below); `--max-image-tokens` bounds image tokens. Towers exist for Qwen, GLM
(glm5_next, 24-layer), MiniCPM-V-4.7 and Nemotron Omni; the Nemotron engine also accepts video as a
frame list (`--max-video-frames`, `--max-video-tokens`, `--video-pruning-rate`, `--video-evs-strict`,
`--no-video`), but no released profile declares video (`capabilities.video` is `false` in every
profile). Audio is refused by every family.

### Reasoning controls

Reasoning models return their thinking separately in `message.reasoning_content` (streaming:
`delta.reasoning_content`); `message.content` holds the answer. Request fields:
`chat_template_kwargs.reasoning_effort` (the level names depend on the family; `/v1/models` reports the
controls the model offers) and `chat_template_kwargs.enable_thinking`. Every model that offers an
effort accepts it by name in `chat_template_kwargs`; some also accept a top-level `reasoning_effort`,
and template-driven families such as GLM refuse the top-level field with HTTP 400. Server defaults: `--default-thinking off|template` and
`--default-reasoning-effort LEVEL` for requests that name neither; `max_reasoning_tokens` caps the
thought.

### Memory admission planning

Before reading a weight, the engine plans from `MemAvailable` and **refuses a configuration that does
not fit** (fail-closed). `REXL3_MEMORY_FLOOR_GIB` sets the free-memory floor (engine default 8, fractions
allowed, ≥0.25 validated; a recipe's `profile.json` can set its own, as Ling-3.1-Flash-1019 does with
1.5 from v0.1.3). KV pool and slots are sized from the plan (`--slots`, `--kv-tokens`,
`--kv-headroom-tokens`); the prefix cache is carved from spare memory.

### EXL3 formats

The engine serves EXL3 quantized packs only and refuses other architectures by name. EXL3 in this
engine means trellis-coded tensors with a per-tensor bit width K from 1 to 8 (half-integer widths such
as 2.5 bpw included), mixed-precision and mixed-K pack forms, an EXL3 `lm_head`, F16 router gates and
latent projections, BF16 control surfaces, F8/E4M3 native masters handled at load, and NVMe-mmap'ed
engram tables where a pack uses them (e.g. DeepSeek-V4.1). `exl3-inspect`, `--verify-pack`,
`--print-fingerprints` and `--print-crc32` inspect and verify packs.

## The capability contract

Every released model must deliver, and prove at its real context and slot count:

- **speculative decoding on**, proven — drafted output is byte-identical to serial;
- **prefix cache on**, proven at the real contract;
- **vision on and tested by default**; off only when the profile **declares it off with a reason**: a
  record in each vision-off profile's sealed qualification receipt stating why. The verifier refuses a
  vision-off receipt without one, or with a malformed one. Receipts sealed before declarations carry
  an older record that also names the maintainer and dates; those fields are not checked. A
  `vision_does_not_fit` note in `MODEL.json` may record why the tower does not fit.

`SAGE is our own mixed-precision quantization method for EXL3. The method is not published.`

## Checks and CI

Every PR to `main` must pass six required checks, each of which always reports (job-level conditions
that succeed as a no-op; never workflow-level path or branch filters):

- `verify` — the production gate: from the protected base revision, it downloads the authenticated seal
  assets (approvals and archives) for newly added or changed candidate trees (`tools/fetch_dev_assets.py`, diff-scoped against
  `main` with 4-worker concurrency; full sweep on `main` pushes), verifies every tree, `MODEL.json`, `LATEST`,
  and immutable/append-only registry anchor under `runtimes/templates/APPROVALS.json` +
  `runtimes/templates/approvals/<family>/<model>.json` (`tools/verify_runtime_tree.py`), and runs the unit tests.
- `pr-rules` — title (`TYPE: Past-tense summary`), branch name, path scope per branch type, and the
  `changes/unreleased/` fragment rule.
- `model-completeness` — runs `tools/check_model_branch.py` across every changed model folder on `release/v<X.Y.Z>`
  and `model/<model>` PRs; no-op success otherwise.
- `local-validation` — for `release/v<X.Y.Z>` and `model/<model>` PRs that touch model trees, an APPROVED review
  at the exact PR head `commit_id` by a maintainer other than the author carrying a `LOCAL-VALIDATION v1` block
  covering every changed model; no-op success when no model trees changed.
- `community-import-only` — fails, by design, an outside PR that changes engine source, which is imported into
  the development repository and never merged here (CONTRIBUTING.md section 10.1); success otherwise.
- `license/cla` — the CLA bot's status for the PR author (CONTRIBUTING.md section 10).

`governance-audit` is a scheduled daily plus manual, read-only audit (not required): it fails when live
releases, merged-PR reviews or live rulesets deviate from the committed policy on `main`.

The workflows read code and policy from the protected base checkout only (`pull_request_target`); a PR
head is checked out as inert data and never executed. `DEV_ASSETS_TOKEN` is the only secret, used by a
single download step; actions are pinned by full commit SHA.

## Reporting a problem or submitting a coded fix/feature

Before opening a new issue, search existing open and closed issues (`gh issue list -R REXL3/REXL3 --state all`)
and check the model's `KNOWN_ISSUES.md`; if an open issue already covers the same symptom or bottleneck, add your findings,
diagnostics, or tested patch as a comment on that issue instead of opening a duplicate.
Always use the structured templates in `.github/ISSUE_TEMPLATE/` (including when submitting via `gh issue create`, preserving the `[report] ` or `[finding] ` title prefix and all required headings):

- **Bug or failure report (`.github/ISSUE_TEMPLATE/tester-report.yml`, `[report] `):** asks for the release
  tag, the bundle asset name and its `bundle.sha256`, the profile, the server's `rexl3 event=start` log
  line, the exact command with its exit code and error token, the request and response for a bad answer,
  the output of `./launch.sh diagnostics` (an allow-list report — read it before pasting), and what you
  expected.
- **Finding, fix, or feature proof (`.github/ISSUE_TEMPLATE/tester-fix-or-improvement.yml`, `[finding] `):**
  **no bare feature requests.** Because this repository ships the complete engine source tree (`crates/`,
  `Cargo.toml`, `SOURCE_BUILD.md`), any proposed feature, drafter integration, kernel optimization, or
  runtime improvement must include a **working `git diff` that you built, tested, and validated on your
  own setup at the profile's full context window (`--max-model-len` in its sealed `profile.json`:
  262,144, 524,288 or 1,048,576 depending on the profile)**,
  together with exactness checks (`drafted == serial`) and measured before/after numbers so the
  maintainers can test it, validate it, and promote it into a release.

Issues are public: anyone can read them and anyone can open one. If you only need to report a failure,
use the short **Bug report** form (`.github/ISSUE_TEMPLATE/bug-report.yml`, `[bug] `): the release tag, the
runtime id and profile, what happened, the steps, and the output of `./launch.sh diagnostics`. Questions,
help with a setup, and ideas without a tested patch go to
[Discussions](https://github.com/REXL3/REXL3/discussions). Testers submit code as a `git diff` in an issue and do not open pull requests. Never paste raw logs, prompts, credentials or tokens. Report a security problem via [SECURITY.md](SECURITY.md), never as an issue.

## Licence and corresponding source

AGPL-3.0-only for everything here that the REXL3 authors wrote (`LICENSE`, `NOTICE`). Model weights
are not in this repository: each recipe's `model.lock.json` pins the upstream repository and revision,
and that repository's own licence governs the weights. Third-party notices are in each tree's
`THIRD_PARTY_NOTICES.md` and `sbom/`.

Binaries in a release archive are built from the source commit recorded in the recipe's approval
record (`approval.json` in the sealed tree, published as `<runtime-id>-v<N>-approval.json` on the
release or inside `rexl3-runtimes-v<X.Y.Z>.tar.gz` when the manifest carries `runtime_assets`). The same Corresponding Source is in this repository (`SOURCE_BUILD.md`,
`SOURCE_IDENTITY.json`) and is attached to each release as an asset; anyone who receives a binary and
needs its Corresponding Source can also ask the maintainers.
