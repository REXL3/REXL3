<p align="center">
  <img src="docs/assets/rexl3-logo.jpg" alt="REXL3 logo" width="240">
</p>

# REXL3

REXL3 runs large language models on your own **NVIDIA GB10** machine (DGX Spark class) and serves them through an
**OpenAI-compatible API**. It is an inference engine of its own, written in Rust with CUDA kernels, for models quantized
in the EXL3 format.

- **Large models on one machine, larger ones on two.** 18 models, with context windows of up to 1,048,576 tokens.
- **Fast replies, the same text.** Every model drafts ahead (speculative decoding). A drafted reply is byte for byte the
  one the model writes without drafts, and every release is tested for it.
- **Long conversations continue quickly.** The engine keeps the state of earlier prompts and reads only what is new.
- **Tested as a whole.** A model comes as a recipe: its weights, settings, launcher and engine are pinned by SHA-256 and
  were tested together on a GB10, at the full context window.

The latest release is [v0.1.7](https://github.com/REXL3/REXL3/releases/tag/v0.1.7). It adds five models, images on two more,
forced tool calls, and the quantizer as a download.

[Install](#install-and-start-a-model) · [Models](#models) · [What the server does](#what-the-server-does) ·
[Updates](#stay-up-to-date) · [Two machines](#two-machines) · [Your own pack](#run-your-own-pack) ·
[Help](#get-help-and-contribute) · [User guide](docs/USER_GUIDE.md)

## What you need

- **One GB10 machine** with Ubuntu 24.04 on ARM64, an idle GPU and an NVIDIA driver of the 580 branch, build 580.142 or
  later. Other GPUs, operating systems and processors are not supported.
- **Two of them for a two-node model**, on a network that NCCL can use (tested over RoCE).
- A normal user with `sudo` for system packages, `curl`, and Python 3.11 or later. No GitHub account.
- Free disk for the model you choose: from 2.5 to 383 GiB, see [Models](#models).

## Install and start a model

Get the updater, and the installer that it uses, once. Then install a version:

```bash
TOOLS=https://raw.githubusercontent.com/REXL3/REXL3/main/tools
mkdir -p ~/rexl3/tools && cd ~/rexl3/tools
curl -fsSLO --proto '=https' "$TOOLS/{rexl3-update.sh,rexl3-install.sh}"

bash rexl3-update.sh install latest
```

This installs the latest release; `install main` installs the newest tested build of `main`. A version holds every model,
without the weights: a download of about 0.5 GB. Every file is checked against its SHA-256 before it is used.

Now choose a model from the [table below](#models), by its runtime id:

```bash
cd ~/rexl3/current/<runtime-id>
./launch.sh --yes install-deps                     # system packages, asks for sudo
./launch.sh doctor                                 # checks this machine
./launch.sh --yes setup --accept-model-download    # downloads and verifies the model
./launch.sh --yes start                            # leave this terminal open
```

`doctor` ends with `Result: DOCTOR_PASS`. When the model is loaded, `start` prints `READY: http://127.0.0.1:<port>`.

In a second terminal:

```bash
PORT=<port>                                  # from the READY line
curl -s http://127.0.0.1:$PORT/v1/models     # shows the model id to send
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "<id from /v1/models>",
  "messages": [{"role": "user", "content": "What is a hash table?"}],
  "max_tokens": 512
}'
```

Any OpenAI client works with the base URL `http://127.0.0.1:<port>/v1`. Ctrl-C or `./launch.sh stop` stops the server.
Run the launcher as your normal user, never with `sudo`.

The [user guide](docs/USER_GUIDE.md) explains each step, what success looks like, and what to do when a step fails. Its
section 3 installs one model of one release instead, with an install script whose SHA-256 you check first.

## Models

The name links to the model's sheet: profiles, memory, measured speed and quality, sampling defaults and known limits. The
download includes the draft model where the default profile uses one.

**On one machine**

| Model | Context (tokens) | Images | Download | Runtime id | Port |
| --- | --- | --- | --- | --- | --- |
| [LFM3-1.7B](docs/packs/lfm3-1.7b.md) | 262,144 | no | 2.5 GiB | `lfm3-1.7b-sage-rexl3-8.00` | 8966 |
| [LFM3-VL-2B](docs/packs/lfm3-vl-2b.md) | 128,000 | yes | 2.9 GiB | `lfm3-vl-2b-sage-rexl3-8.00` | 8967 |
| [Inkling-2-Mini](docs/packs/inkling-2-mini.md) | 262,144 | yes | 14.5 GiB | `inkling2-mini-sage-4.23` | 8961 |
| [MiniCPM5-15B-A2.5B](docs/packs/minicpm5-15b-a2.5b.md) | 262,144 | no | 14.8 GiB | `minicpm5-15b-a2.5b-rexl3-sage-8.00` | 8970 |
| [Qwen3.8-27B](docs/packs/qwen3.8-27b.md) | 262,144 | yes | 16.6 GiB | `qwen38-27b-dflash2-exl3-4.00` | 8889 |
| [MiniCPM-V-4.7-35B-A3B](docs/packs/minicpm-v-4.7-35b-a3b.md) | 262,144 | yes | 26.8 GiB | `minicpmv47-35b-a3b-rexl3-sage-6.08` | 8889 |
| [Nemotron-3.5-Super-VL](docs/packs/nemotron-3.5-super-vl.md) | 1,048,576 | yes | 55.8 GiB | `nemotron35-super-vl-sage-3.85` | 9100 |
| [NemoChonk-Nano-95B-A7B-Preview](docs/packs/nemochonk-nano-95b-a7b.md) | 262,144 | yes | 62.6 GiB | `nemochonk-nano-95b-a7b-sage-rexl3-5.06` | 8975 |
| [Qwen4-35B-A3B](docs/packs/qwen4-35b-a3b.md) | 262,144 | yes | 84.4 GiB | `qwen4-35b-a3b-sage-rexl3-5.89` | 8965 |
| [CYBER-FROST-3.8](docs/packs/cyber-frost-3.8.md) | 262,144 | yes | 89.3 GiB | `cyberfrost-3.8-sage-rexl3-3.35` | 8899 |
| [GLM-5.3-Flash](docs/packs/glm-5.3-flash.md) | 262,144 | yes | 91.8 GiB | `glm53-flash-sage-2.25` | 8950 |
| [Qwen3.8-Flash-Next](docs/packs/qwen3.8-flash-next.md) | 262,144 | no | 106.2 GiB | `qwen38-flash-next-sage-rexl3-3.67` | 8899 |
| [Ling-3.1-Flash-1019](docs/packs/ling-3.1-flash-1019.md) | 262,144 | no | 107.5 GiB | `ling31-flash-1019-sage-1.51` | 8889 |
| [DeepSeek-V4.1-Flash-1214](docs/packs/deepseek-v4.1-flash-1214.md) | 262,144 | no | 298.3 GiB | `dsv41-flash-1214-sage-1.55` | 8940 |
| [DeepSeek-V4.1-Flash-1214-Defused](docs/packs/deepseek-v4.1-flash-1214-defused.md) | 262,144 | no | 298.3 GiB | `dsv41-flash-1214-defused-sage-1.55` | 8940 |
| [DeepSeek-V4.1-Flash-1017](docs/packs/deepseek-v4.1-flash-1017.md) | 262,144 | no | 298.3 GiB | `dsv41-flash-1017-sage-1.55` | 8940 |

**On two machines**

| Model | Context (tokens) | Images | Download, each machine | Runtime id | Port |
| --- | --- | --- | --- | --- | --- |
| [GLM-5.3-Flash](docs/packs/glm-5.3-flash-tp2.md) | 1,048,576 | yes | 91.8 GiB | `glm53-flash-tp2-sage-2.25` | 8950 |
| [NemoChonk-Flash-422B-A24B-Preview](docs/packs/nemochonk-flash-422b-a24b.md) | 262,144, or 1,048,576 without images | yes | 143.9 GiB | `nemochonk-flash-422b-a24b-tp2-sage-rexl3-2.72` | 8976 |
| [RED-SNOW-5.3-Flash](docs/packs/red-snow-5.3-flash-tp2.md) | 524,288 | yes | 185.8 GiB | `redsnow-5.3-flash-tp2-sage-4.91` | 8952 |
| [DeepSeek-V4.1-Flash-1017](docs/packs/deepseek-v4.1-flash-1017-tp2.md) | 1,048,576 | no | 298.3 GiB | `dsv41-flash-1017-sage-rexl3-1.55` | 8940 |
| [DeepSeek-V4.1-Flash-1214](docs/packs/deepseek-v4.1-flash-1214-tp2.md) | 1,048,576 | no | 383.1 GiB | `dsv41-flash-1214-sage-2.84` | 8940 |

- **Some models have a second profile**, another way to draft or another context window. The sheet lists them; add
  `--profile <name>` to `setup` and `start`.
- **The weights have licences of their own**, named on each sheet. Some limit commercial use, for example those of LFM3 and
  NemoChonk.
- Two models can have the same port. The `READY` line and `./launch.sh print-command` show the one in use.

## What the server does

`GET /v1/models` lists what the running model supports. The [user guide](docs/USER_GUIDE.md) has examples in section 5.

| Feature | What to know |
| --- | --- |
| **Chat and completions** | `/v1/chat/completions` and `/v1/completions`, streamed or whole |
| **Thinking** | Returned apart from the answer, in `reasoning_content`. A request turns it on or off, or sets the effort, in `chat_template_kwargs` |
| **Tools and JSON** | Tool calls with `tool_choice` `auto`, `none`, `required` or a named function (Inkling-2-Mini: only the first two); strict tools; `response_format` with `json_object` or `json_schema` |
| **Images** | As base64 data in the request, not as an address on the web |
| **Sampling** | Temperature, top-p, top-k, min-p and seed; the penalties and `logit_bias` where `/v1/models` lists them |
| **Prompt cache** | On by default. `usage.prompt_tokens_details.cached_tokens` says how much of a prompt was reused; the reply is the same as without |
| **Drafts** | On by default. `usage.spec` counts the drafted and accepted tokens |
| **Several requests at once** | They share the context memory. One that does not fit yet waits its turn |
| **Operation** | `/health`, and Prometheus metrics at `/metrics`. [docs/SERVER.md](docs/SERVER.md) lists every route |

Before it loads a weight, the engine plans the memory from what is free, and refuses a configuration that does not fit.

**Not supported:** more than one reply per request (`n`), `logprobs` in chat, audio and video. Such a request is refused with
a message that names the field. The server has no TLS either: to offer it across a network, put a proxy with TLS in front.

## Stay up to date

Nothing updates by itself. One script shows, installs and switches versions; you pick a version, never a single model.

| Command, in `~/rexl3/tools` | What it does |
| --- | --- |
| `bash rexl3-update.sh check` | Shows the version in use, the latest release and the latest `main` |
| `bash rexl3-update.sh install latest` | Installs the latest release |
| `bash rexl3-update.sh install main` | Installs the latest `main`: tested fixes and new models before the next release |
| `bash rexl3-update.sh install v0.1.6` | Installs that release (v0.1.6 or later), also to go back to it |

- **`~/rexl3/current` is the version in use.** Start your model from there. Installed versions stay in
  `~/rexl3/<version>/`, so going back is instant; delete a folder you no longer want.
- **The script never stops a server.** It refuses to switch while one runs, and names it.
- **Weights are kept.** They are downloaded again only when a model's pack changes.
- **On two machines,** run the same command on both before you start: two different builds refuse to work together.

[CHANGELOG.md](CHANGELOG.md) and the [release notes](https://github.com/REXL3/REXL3/releases) say what changed. A release is
never edited; a mistake is fixed by the next one.

## Two machines

A two-node model runs as one server: one machine leads and answers requests, the other follows. You describe both in a site
file; the model's `docs/SETUP.md` has the steps.

- **It needs an API key.** The leader listens on its network address, so it does not start without one. Name a key file in
  the site file (`api_key_file` and `nodes.leader.api_key_file`); clients send `Authorization: Bearer <key>`.
- **Keep both machines on a private network.** The key and the traffic between the machines are not encrypted.
- **Both need the same build,** their own copy of the model, and the same version of `libnccl2`, 2.30.7 or later.

A model on one machine listens on `127.0.0.1` only, and can use a key too. [SECURITY.md](SECURITY.md) says what the server
protects and what it does not.

## Run your own pack

The server itself, `rexl3-serve`, also takes an EXL3 pack that is not in the table, if the engine knows its architecture.
Build it from this repository ([SOURCE_BUILD.md](SOURCE_BUILD.md)), or use the one in the `bin/` folder of any installed
model:

```bash
rexl3-serve --model <folder> [--draft <folder>] --max-model-len 262144 --allow-unvalidated-pack
```

`--allow-unvalidated-pack` is needed for a pack that we have not tested; without it the server starts only the packs it knows
by their fingerprint. [docs/SERVER.md](docs/SERVER.md) explains the options for drafts, the prompt cache, memory, thinking,
images and two machines.

To make a pack from a model on Hugging Face, download the quantizer from the
[release](https://github.com/REXL3/REXL3/releases/latest) (`rexl3-quant-….tar.gz`). It runs on the same GB10;
[Quantize a checkpoint](docs/user/quantize-to-serve.md) goes through each step.

EXL3 packs hold weights in 1 to 8 bits each, mixed as the pack's maker chose. SAGE is our own mixed-precision quantization
method for EXL3. The method is not published.

## How a model gets here

Every model in the table was tested on a GB10 at its real context window, and has to deliver all of this:

- **drafting on**, with drafted replies equal to undrafted ones, byte for byte;
- **the prompt cache on**, with cached replies equal to fresh ones;
- **images on** where the model has them, or a stated reason why not;
- **a quality run** of 200 tasks, reviewed by a maintainer.

[docs/PROMOTION.md](docs/PROMOTION.md) describes the path of a model into this repository,
[docs/RELEASING.md](docs/RELEASING.md) that of a release, and [CONTRIBUTING.md](CONTRIBUTING.md) section 11 how a tested
fix reaches `main` between releases.

## Get help and contribute

- **Something does not work:** look in the user guide's [troubleshooting](docs/USER_GUIDE.md#8-troubleshooting) and in the
  model's `KNOWN_ISSUES.md`, then in the [issues](https://github.com/REXL3/REXL3/issues). If it is not there, open a bug
  report. It asks for the version, the runtime id, the steps, and the output of `./launch.sh diagnostics`. Issues are
  public: read what you paste, and leave out prompts, keys and raw logs.
- **A security problem:** report it privately, as [SECURITY.md](SECURITY.md) describes. Never in an issue.
- **A fix or a feature:** open a pull request with code that you built and tested, on a branch `engine/<topic>`. Section 10
  of [CONTRIBUTING.md](CONTRIBUTING.md) has the steps and the contributor licence agreement;
  [docs/CONTRIBUTING_A_FAMILY.md](docs/CONTRIBUTING_A_FAMILY.md) is about new model families. Agents read
  [AGENTS.md](AGENTS.md) first.

## In this repository

| Folder | What it holds |
| --- | --- |
| `crates/`, `third_party/`, `testdata/` | The engine's source. [SOURCE_BUILD.md](SOURCE_BUILD.md) builds it, and [docs/REPRODUCIBLE_BUILDS.md](docs/REPRODUCIBLE_BUILDS.md) says when two builds are the same file |
| `runtimes/<family>/<model>/` | The recipes of the releases, one folder per version. They are sealed: a change is a new version |
| `updates/main.json` | The tested build of `main`: its files, its tests and their results |
| `tools/` | The updater, the installer, and the checks that every pull request passes |
| `docs/` | The [user guide](docs/USER_GUIDE.md), the [server's options and routes](docs/SERVER.md), the model sheets, and how releases are made |
| `releases/`, `changes/` | The release records, and the notes for the next release |

## Licence

REXL3 is licensed under the AGPL-3.0-only ([LICENSE](LICENSE), [NOTICE](NOTICE)). The source of every released program is in
this repository and attached to its release, and you can ask the maintainers for it. Notices for the parts of others are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights are not part of this repository; each has its own licence.
