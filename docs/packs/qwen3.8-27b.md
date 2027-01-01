# Pack sheet: `qwen38-27b-dflash2-exl3-4.00`

**Release v0.1.7 ships version `v9` of this model**, on the engine of every other model. The [release notes](https://github.com/REXL3/REXL3/releases/tag/v0.1.7) list what changed; the rest of this sheet describes the version named next.

Checked against model version `v6` in release `v0.1.4` (source commit `5dc1d10c4cee`, engine release `engine-v0.1.4-5dc1d10c`, bundle asset `qwen38-27b-dflash2-exl3-4.00-v6-bundle.tar.gz`, sealed approval sha256 `79060b8902d459ed1619705d10979313c5d127c50c24795176853df5107819ab`). Version 6 serves the same packs and profile as versions 3 to 5. It adds the model card's per-mode sampling values (`--sampling-defaults`) and declares structured output (`json_schema`).

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `qwen38-27b-dflash2-exl3-4.00` | `profile.json` |
| Versions | `v3` (v0.1.0), `v4` (v0.1.1, v0.1.2), `v5` (v0.1.3), `v6` (latest, v0.1.4) | `runtimes/qwen3.8/qwen3.8-27b/LATEST` |
| Release tag | version 6 ships in `v0.1.4` (there is no per-runtime tag) | `releases/v0.1.4/manifest.json` |
| Release assets (version 6) | `qwen38-27b-dflash2-exl3-4.00-v6-approval.json`, `qwen38-27b-dflash2-exl3-4.00-v6-bundle.tar.gz`. The qualification evidence archive `qwen38-27b-dflash2-exl3-4.00-v6-evidence.tar.gz` is not a release asset: it is held on the development release, and the sealed approval pins its sha256 (`83fcf367…`) and every file in it | the release page; `approval.json` (`evidence_asset`) |
| What it serves | Qwen3.8-27B (`Qwen3_5ForConditionalGeneration`, engine family `qwen`), EXL3 4.00 bits per weight, with a DFlash2 draft pack (EXL3 4.00 bits per weight) for speculative decoding | `MODEL.json`, `model.lock.json` |
| Model repository and revision | `r0b0tlab/Qwen3.8-27B-EXL3-4.00bpw` at `3f1771b8c21f83cbb8e82169559ced9f38ca04e5` | `model.lock.json` |
| Draft or second model | `r0b0tlab/Qwen3.8-27B-DFlash2-EXL3-4.00bpw` at `265b5240592907d2d55ff0dc4d5f66569692604d` | `model.lock.json` |
| Model licence | Apache-2.0 (model card metadata of each pack repository) | `model.lock.json` |
| Download size | 14 target files, 15.40 GiB (16,533,404,065 bytes), and 3 draft files, 1.17 GiB (1,254,702,082 bytes). Free space needed: the remaining bytes plus a 1 GiB reserve | `model.lock.json` |

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen38-single-262k` (default, the only choice) | single node | 262,144 tokens | 6 | 8889 | `127.0.0.1` | at most 600 s (`readiness_timeout_s`, a ceiling) after model verification |

Source: `profile.json`. Served model name `qwen38-27b-exl3` (`GET /v1/models` lists it; send it as `model`). Arguments of the profile: `--draft` (the DFlash2 pack), `--slots 6`, `--max-model-len 262144`, `--spec auto`, `--prefix-cache on`, `--prefix-cache-mib 40960`, `--default-reasoning-effort low`, `--sampling-defaults config/sampling_defaults.json`. No environment variable is set. There is no tensor-parallel or two-node choice.

Site file: optional. `site_fields` lists `model_dir`, but the launcher refuses it for this two-pack lock: the packs must be the ones the launcher downloads (`KNOWN_ISSUES.md`, "Launching"). Port 8889 is also the default of the MiniCPM-V-4.7 and Ling-3.1 runtimes; run one at a time on a host, or set `http_port` in a site file.

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | Default when a request names no setting: **on, at effort `low`** (`--default-reasoning-effort low`; `GET /v1/models` reports `thinks: true`, `effort: low`). A request names `chat_template_kwargs.reasoning_effort` (`low`, `medium`, `high`, `xhigh`), `chat_template_kwargs.enable_thinking` (`false` turns thinking off) and/or `chat_template_kwargs.preserve_thinking`. No thinking-token budget is offered (`budget.supported: false`) |
| Tools | yes | `tool_choice` `auto` and `none` only (`required` is refused with HTTP 400); at most 64 tools (65 are refused with HTTP 413). Both recorded in the baseline runs |
| Images | yes | Inline `data:` URI only |
| Constrained JSON (`response_format`) | yes | `json_object` and `json_schema` (`GET /v1/models` lists `text`, `json_object`, `json_schema`; capability `json_schema: true`). The qualification evidence holds one strict `json_schema` request, answered with the schema's object (`{"x": "ready"}`) |
| Sampling penalties and `logit_bias` | yes | `GET /v1/models` lists `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` under `sampling`, so the server applies them |
| Prefix cache | yes | Automatic; pinned at 40,960 MiB. `GET /v1/models` reports a reach of 511,744 tokens and a shared KV pool of 262,144 tokens |
| Speculative decoding | yes | Automatic (`--spec auto` with the DFlash2 draft) |
| Video, audio | no | A video part is refused by name (the Qwen family does not encode video); audio is refused |

Source: `profile.json` `capabilities`, `KNOWN_ISSUES.md`, the receipt `single/summary.json`, and the `GET /v1/models` and request records in the qualification evidence (`single/evidence/`, `performance/runs/`). Everything not listed as supported is refused (user guide section 5.10).

## 4. Sampling and output defaults

The profile starts with `--sampling-defaults config/sampling_defaults.json`, which carries the model card's per-mode recommendations (quoted from `Qwen/Qwen3.8-27B`). `GET /v1/models` reports three sets, applied to any value a request does not set:

| Set | temperature | top_p | top_k | min_p | presence_penalty | frequency_penalty | repetition_penalty |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `thinking` | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 0.0 | 1.0 |
| `non_thinking` | 0.7 | 0.8 | 20 | 0.0 | 1.5 | 0.0 | 1.0 |
| `completions` | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 0.0 | 1.0 |

Source: the bundle's `config/sampling_defaults.json` (pinned by hash in `profile.json` `files`), the `GET /v1/models` records in the qualification evidence and `KNOWN_ISSUES.md` ("Sampling defaults and thinking"). The `frequency_penalty` column and the `completions` set are the server's, not the card's.

A request that names nothing thinks at effort `low`, and thinking counts against the output budget, so set `max_tokens` generously; the profile's own smoke request uses 2,048 for a one-word reply (`profile.json`). The quality run used effort `low`, a text budget of 32,768 tokens and 8,192 for the tool-calling suite, and no text reply was cut by its budget (`quality/q200/summary.json`).

## 5. Behaviour to expect

- A request that names no reasoning setting thinks, at effort `low`. The pack's template defaults to `xhigh`, and the engine's own default would not think at all; the profile pins `low` as the recommended setting (`KNOWN_ISSUES.md`).
- **Replies to requests that send no sampling fields differ from version 5**, which applied the pack's `generation_config.json` values to every reply: a reply with thinking off now takes the `non_thinking` set in section 4 (presence penalty 1.5). Send the fields explicitly to keep the earlier behaviour.
- The 6 slots share one 262,144-token KV pool and admission is in order. A cold prompt of 260,213 tokens took about 409 s to prefill in the speed runs (section 6); the queue and request timeouts are the server defaults (300 s and 1,800 s), so a request queued behind a cold full-window prompt can time out in the queue.
- Both packs come from the launcher's own download; an existing local copy cannot be used (section 2).
- **The sealed files predate the qualification.** `profile.json` still records `qualification.state: unverified`, and `KNOWN_ISSUES.md` describes the frozen configuration and names only versions 3 and 4 as released. The sealed approval names the profile with a receipt in which every gate passed on the v0.1.4 binary (section 6). Where they differ, the release evidence is the record of what was measured on this commit.
- **The bundle's `README.md` says `response_format` `json_object` and `json_schema` are rejected** ("only text format is implemented"). The `GET /v1/models` records of the qualification list both formats, `profile.json` declares `json_schema: true`, and the qualification's `json_schema` request was answered with the schema's object. The README line is out of date for v0.1.4.

## 6. Measured behaviour

All figures are from version 6's qualification, recorded in the evidence archive `qwen38-27b-dflash2-exl3-4.00-v6-evidence.tar.gz` (pinned by the sealed approval; not a release asset, see section 1): one GB10 node, engine `0.1.4` at commit `5dc1d10c4cee` (binary `rexl3-serve` sha256 `bdb996b35d452cac1fe5e51f90163bd67c67526389467e30e4b5c8a7a4033de2`), profile `qwen38-single-262k` (6 slots, window 262,144, DFlash2 draft on, vision on, prefix cache pinned at 40,960 MiB). The receipt is `single/summary.json`, the path named by the sealed approval. Every gate ran on the v0.1.4 binary; the receipt records no carried gate and no superseded row (`superseded: []`).

Speed: the gate's speed stage in 3 separate runs, all counted. Decode is the median of 5 streamed replies of 256 tokens at short context, speculative decoding on; prompt speed is a whole cold request at 50% of the window (131,125 tokens) and at the full window (260,213 tokens). Floors pass at 95% of the value shown.

| Quantity | Value | Recorded in |
| --- | --- | --- |
| Generation speed, one stream | 64.8 tok/s (64.7 to 64.9); floor 35 | `performance/performance-cases.json`, `performance/runs/run-0N-RESULT.json` |
| Prompt speed at 50% window fill (131,125 tokens, cold; about 157 s) | 834 tok/s (833 to 836); floor 600 | same |
| Prompt speed at full window fill (260,213 tokens, cold; about 409 s) | 636 tok/s (636 to 637); floor 470 | same |
| Draft acceptance during the speed runs | 0.300 to 0.302 | `performance/runs/run-0N-RESULT.json` (`spec.accept_rate`) |
| Lowest `MemAvailable` sampled during the speed runs | 34.62 to 34.88 GiB, no swap growth | same (`memory`) |
| Boot to ready | 5.8 s first boot, 5.8 s restart; stop 1.1 to 1.4 s | `lifecycle/lifecycle-cases.json` |

| Gate | Result | Recorded in |
| --- | --- | --- |
| Exactness | 68 of 68 cases: drafted output equal to serial output (27 cases), pinned replies (33), prefix cache (2), and chunked prefill (512- and 256-token chunks) equal to the default prefill (6 cases, at five prompt lengths from 1,492 to 261,249 tokens) | `exactness/exactness-cases.json`, `exactness/chunked/chunked.json` |
| Prefix cache | check passes (83 checks, 0 failures, 25 cache hits counted) | `exactness/prefix-cache/check_prefix_cache.log` |
| Context | 8 of 8 needle cases pass at 130,048 and 261,120 prompt tokens | `single/summary.json` |
| Vision | 3 of 3 | `single/summary.json` |
| Release gates | all PASS: doctor 9/9, lifecycle 10/10, capability 5/5, boundary 5/5, vision 3/3, context 8/8, exactness 68/68, prefix cache 1/1, performance 4/4, performance smoke 3/3, quality 5/5 | `single/summary.json` |

Quality (the Q200 suite at reasoning effort `low` with thinking on; text suites greedy, temperature 0 and top_p 1, `max_tokens` 32,768; the tool-calling suite at temperature 0.001, `max_tokens` 8,192; two client workers on the same host as the server). Q200 total 188 of 200 (94.0%). All 180 text replies finished with `stop`. These are this pack's regression baseline, not a claim of absolute quality:

| Suite | Correct | Accuracy | Floor |
| --- | --- | --- | --- |
| gsm8k | 79 of 80 | 98.75% | 70.0% |
| humaneval | 39 of 40 | 97.5% | 70.0% |
| ifeval | 35 of 40 | 87.5% | 70.0% |
| hard_reasoning | 20 of 20 (graded by an independent blind reviewer, as recorded in the evidence) | 100.0% | 70.0% |
| BFCL tool calling (20 hard cases) | 15 of 20 | 75.0% | 70.0% |

Recorded in `quality/q200/summary.json` and `quality/quality-cases.json`.

## 7. Limits of this release

- One GB10 node only; 6 slots sharing one 262,144-token window; no tensor-parallel or two-node profile.
- Video and audio are refused (section 3).
- No thinking-token budget parameter for this model.
- The queue and request timeouts are the server defaults; concurrent full-window requests were not qualified.
- The packs cannot be an existing local copy (`--site model_dir` is refused for this two-pack lock).
- The gates above are the qualification of version 6; no separate long-run (soak) result is part of them.
- The quality figures are one run on one node; a later release is held to the floors in section 6, not to a fixed target.
- Version 6 was qualified for engine commit `5dc1d10c4cee` and its release binary; a different engine build is not covered by this sheet.
- The readiness deadline is 600 s; the measured boots are in section 6.
- Host packages: `dependencies.lock.json` sets `host_policy: known-working`, with a tested floor of 580.142 and a highest qualified build of 580.178.04 for the NVIDIA driver packages `libnvidia-compute-580` and `nvidia-utils-580`. Any 580-branch build from 580.142 is accepted; a build after 580.178.04 prints `DRIVER_NOT_YET_QUALIFIED` and continues, and is not covered by this release's qualification evidence. Another driver branch, or a build below 580.142, is refused (`KNOWN_ISSUES.md`). See "Known issues" in the [v0.1.4 release notes](../../releases/v0.1.4/NOTES.md).

## 8. Where to look next

- The release's `KNOWN_ISSUES.md`: `runtimes/qwen3.8/qwen3.8-27b/v6/KNOWN_ISSUES.md` (it predates the qualification; see section 5)
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
- Reporting a problem: user guide section 11
