# The server's own options and routes

This page is for you if you start `rexl3-serve` yourself: with a pack of your own, or on two machines without the launcher.
For the released models you do not need it. Their launcher passes tested settings, and
`./launch.sh print-command --profile <name>` prints them.

`rexl3-serve --help` is the complete list of options. This page explains the ones you are likely to need.

[Start](#1-start-the-server) · [Packs](#2-packs) · [Drafts](#3-drafts) · [Prompt cache](#4-prompt-cache) ·
[Memory](#5-memory) · [Thinking](#6-thinking) · [Images and video](#7-images-and-video) ·
[Two machines](#8-two-machines) · [Routes](#9-routes)

## 1. Start the server

Build the server from this repository ([SOURCE_BUILD](../SOURCE_BUILD.md)), or use `bin/rexl3-serve` of any installed model.

```bash
rexl3-serve --model <folder> [--draft <folder>] --host 127.0.0.1 --port 8889 \
  --max-model-len 262144 --slots 8 --served-model-name my-model
```

| Option | What it does |
| --- | --- |
| `--model`, `--draft` | The folder of the pack, and that of a separate draft model |
| `--max-model-len N` | The context window, in tokens |
| `--slots N` | How many requests run at once: 8 unless set, fewer when the memory holds fewer |
| `--served-model-name NAME` | The name requests use; `--model-alias NAME` adds another |
| `--default-max-tokens N` | The reply limit of a request that names none; 0 is the whole window |
| `--sampling-defaults FILE` | Sampling settings for requests that name none |
| `--api-key-file PATH` | Every route except the health routes asks for this key. An address other than loopback needs one |

## 2. Packs

The engine serves EXL3 packs, and only architectures it knows; it refuses others by name. A pack can hold:

- weights of 1 to 8 bits, each tensor with its own width, half steps such as 2.5 bits included;
- an EXL3 output layer, and parts kept in 16-bit or 8-bit floating point;
- lookup tables that stay on the disk and are read as they are needed (DeepSeek-V4.1, Qwen3.8-Flash-Next, CYBER-FROST,
  Qwen4).

Every start compares the pack's fingerprint with a list of tested packs, before it plans memory or loads a weight.

| Option | What it does |
| --- | --- |
| `--allow-unvalidated-pack` | Starts a pack that is not on the list. Without it such a pack is refused |
| `--verify-pack` | Checks the CRC-32 of every weight file |
| `--print-fingerprints --model <folder>` | Prints the pack's fingerprints and exits |
| `--print-crc32 --model <folder>` | Prints the CRC-32 of its files and exits |
| `--capabilities --model <folder>` | Prints what the model's family supports and exits |

`exl3-inspect <folder>`, a program of its own in `crates/exl3`, lists what a pack holds.

A profile is a JSON file that pins these options, the environment, the capabilities and the pack. To add one to this
repository, see [PROMOTION](PROMOTION.md) and [CONTRIBUTING](../CONTRIBUTING.md).

## 3. Drafts

The server drafts ahead and keeps only the tokens that the model itself would have written, so drafting changes the speed
of a reply and never its text.

| Option | What it does |
| --- | --- |
| `--spec auto` | The default: the best way the pack offers |
| `--spec mtp` | Drafts with the pack's own draft head |
| `--spec copy` | Drafts by copying from the text so far |
| `--spec none`, `--no-drafts` | Writes one token at a time |
| `--no-spec-tree` | With a separate draft model: one line of drafts instead of a tree |

`usage.spec` in a reply counts the drafted and the accepted tokens; `/metrics` has the same counters.

## 4. Prompt cache

The server keeps the state of earlier prompts, so a prompt with the same beginning reads only what is new.
`usage.prompt_tokens_details.cached_tokens` says how much was reused. The reply is the same as without the cache.

| Option | What it does |
| --- | --- |
| none of these | A cache of its own: at most half of the spare memory and at most 8 GiB. A model may run without it when little memory is spare |
| `--prefix-cache on` | The same size, but always there |
| `--prefix-cache pool` | Keeps the state in the context memory that is idle. For Qwen3.8, Qwen3.8-Flash-Next, Qwen4, GLM-5.3, Nemotron 3.5 and MiniCPM-V 4.7 |
| `--prefix-cache off` | No cache |
| `--prefix-cache-mib N` | The size of the cache in MiB; 0 turns it off |

## 5. Memory

Before it reads a weight, the server plans the memory from what the machine has free (`MemAvailable`). It refuses a
configuration that does not fit.

| Option | What it does |
| --- | --- |
| `--plan --model <folder>` | Prints the plan and exits, without loading the model |
| `REXL3_MEMORY_FLOOR_GIB` | Environment: how much memory stays free, in GiB. 8 unless set, at least 0.25 |
| `--kv-tokens N` | The size of the context memory that all requests share, in tokens |
| `--kv-headroom-tokens N` | Context memory held back for requests that are already running |
| `--kv-dtype FORMAT` | The format of the context memory, where a family has a choice |

| Family | Formats of the context memory |
| --- | --- |
| DeepSeek-V4.1 | `q4`, the default and the tested one, or `fp16` |
| Nemotron 3.5 | `fp16`, the default and the tested one, or `int8`, which is experimental |
| GLM-5.3 | `fp16` |
| Qwen3.8, Qwen3.8-Flash-Next, Qwen4, MiniCPM-V 4.7, Ling-3.1, LFM3, Inkling-2-Mini | `bf16` |
| NemoChonk | `fp8`, the model's own format |

## 6. Thinking

A model that thinks returns its thoughts in `reasoning_content` and the answer in `content`. A request turns thinking on or
off with `chat_template_kwargs.enable_thinking`, and picks an effort with `chat_template_kwargs.reasoning_effort`.
`GET /v1/models` lists what the model offers, `max_reasoning_tokens` included, which limits the length of the thoughts. Some
models also take `reasoning_effort` at the top level of the request; others, GLM-5.3 for one, refuse it there.

| Option | What it does |
| --- | --- |
| `--default-thinking off` | The default: a request that names neither field gets no thinking |
| `--default-thinking template` | Such a request gets what the model's chat template does by itself |
| `--default-reasoning-effort LEVEL` | A request that names no effort and does not turn thinking off thinks at this level |

## 7. Images and video

Images come as base64 data in an `image_url` part. Qwen3.8-27B, GLM-5.3, MiniCPM-V 4.7, Nemotron 3.5, Inkling-2-Mini,
NemoChonk and LFM3-VL read them when their pack holds the image part.

| Option | What it does |
| --- | --- |
| `--no-vision` | Leaves the image part of the model out |
| `--max-images-per-request N` | 4 unless set |
| `--max-image-tokens N` | The most tokens one image may take |
| `--image-urls on` | Also fetches images from `https` addresses. Off unless set, because the server then calls addresses that its clients choose |

The Nemotron 3.5 engine also takes a video as a list of frames (`--max-video-frames`, `--max-video-tokens`,
`--video-pruning-rate`, `--video-evs-strict`, `--no-video`). No released profile offers it. Audio is refused by every model.

## 8. Two machines

A model can be split over two machines that are connected through a network NCCL can use; it was tested over RoCE. Each
machine holds half of the weights, and the first one also holds the image part. Before a weight is read, the two compare
their build, pack and settings, and refuse to start when anything differs. More than two machines are not tested.

`rexl3-cluster`, a program of its own, starts and watches such a pair over ssh from one JSON file. It is in `bin/` of every
two-node model, and its source is `crates/cluster`:

```bash
rexl3-cluster validate --cluster pair.json      # then check, up, status, logs, down; supervise restarts it when it fails
```

The files in [examples](examples) show the format. By hand, start the server on both machines with the same options and:

| Option | What it does |
| --- | --- |
| `--tp-ranks 2` | The number of machines |
| `--tp-rank 0` or `1` | Which one this is; 0 answers the requests |
| `--tp-peer HOST:PORT` | The address where the first one waits for the second, the same on both |
| `--tp-connect-timeout`, `--tp-ready-timeout`, `--tp-peer-timeout` | How long each waits, in seconds: 900, 1800 and 15 unless set |

`REXL3_TP_RANKS`, `REXL3_TP_RANK` and `REXL3_TP_PEER` set the same from the environment. The link between the machines is not
encrypted: use a private network.

## 9. Routes

| Route | What it does |
| --- | --- |
| `GET /v1/models` | The model's name, its window, its thinking and sampling controls, and whether its pack is a tested one |
| `POST /v1/chat/completions` | Chat, whole or streamed: tools, JSON, images, thinking |
| `POST /v1/completions` | Continues a text |
| `POST /v1/chat/completions/render` | The token ids of the prompt that a chat request makes; writes nothing |
| `POST /v1/decisions` | Scores given answers to a question (a choice, a level, or yes and no) without writing text. For models with Qwen's chat format, thinking off |
| `POST /tokenize` | The token ids of a text |
| `GET /health`, `/health/ready`, `/v1/health` | 200 when the server takes requests; 503 while it loads, stops or has failed |
| `GET /health/live` | 200 as long as the process answers |
| `GET /metrics` | Prometheus text: requests, queue, tokens, drafts, prompt cache, build |

A request field the server does not support is refused with a 400 that names it. The [user guide](USER_GUIDE.md) has examples
for the main routes in section 5 and the list of refused fields in section 5.10.
