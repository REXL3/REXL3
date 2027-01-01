# Pack sheet: `minicpmv47-35b-a3b-rexl3-sage-6.08`

**Release v0.1.7 ships version `v6` of this model**, on the engine of every other model. The [release notes](https://github.com/REXL3/REXL3/releases/tag/v0.1.7) list what changed; the rest of this sheet describes the version named next.

Checked against model version `v3` in release `v0.1.4` (source commit `5dc1d10c4cee`, engine release `engine-v0.1.4-5dc1d10c`, bundle asset `minicpmv47-35b-a3b-rexl3-sage-6.08-v3-bundle.tar.gz`, sealed approval sha256 `42f0ce7bdc2f801fbe95b89e7c78edd6aac2d2294ff46d27cac88136a1361650`). Version 3 serves the same packs and profile as versions 1 (v0.1.1, v0.1.2) and 2 (v0.1.3). It adds the model card's sampling values for replies that do not think (`--sampling-defaults`) and declares structured output (`json_schema`).

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `minicpmv47-35b-a3b-rexl3-sage-6.08` | `profile.json` |
| Versions | `v1` (v0.1.1, v0.1.2), `v2` (v0.1.3), `v3` (latest, v0.1.4) | `runtimes/minicpm-v-4.7/minicpm-v-4.7-35b-a3b/LATEST` |
| Release tag | version 3 ships in `v0.1.4` (there is no per-runtime tag) | `releases/v0.1.4/manifest.json` |
| Release assets (version 3) | `minicpmv47-35b-a3b-rexl3-sage-6.08-v3-approval.json`, `minicpmv47-35b-a3b-rexl3-sage-6.08-v3-bundle.tar.gz`. The qualification evidence archive `minicpmv47-35b-a3b-rexl3-sage-6.08-v3-evidence.tar.gz` is not a release asset: it is held on the development release, and the sealed approval pins its sha256 and every file in it | the release page; `approval.json` (`evidence_asset`) |
| What it serves | MiniCPM-V-4.7-35B-A3B (`MiniCPMV4_7ForConditionalGeneration`, engine family `minicpmv4_7`), EXL3 6.08 bits per weight quantized with SAGE, with a DSpark draft pack (EXL3 6.00 bits per weight) for speculative decoding. SAGE is our own mixed-precision quantization method for EXL3. The method is not published. | `MODEL.json`, `model.lock.json`, `KNOWN_ISSUES.md` |
| Model repository and revision | `r0b0tlab/MiniCPM-V-4.7-35B-A3B-EXL3-6.08bpw-REXL3-SAGE` at `25b7aa3361dd8e319c7503ebc002947ceb1fd290` | `model.lock.json` |
| Draft or second model | `r0b0tlab/MiniCPM-V-4.7-35B-A3B-DSpark-EXL3-6.00bpw` at `e1ea1a3045277ea69a108b4d477983affae0f3c1` | `model.lock.json` |
| Model licence | Apache-2.0 (model card metadata of each pack repository) | `model.lock.json` |
| Download size | 13 target files, 26.41 GiB (28,355,721,292 bytes), and 3 draft files, 0.42 GiB (451,237,371 bytes). Free space needed: the remaining bytes plus a 1 GiB reserve | `model.lock.json` |

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `minicpmv47-single-262k` (default, the only choice) | single node | 262,144 tokens | 4 | 8889 | `127.0.0.1` | at most 600 s (`readiness_timeout_s`, a ceiling) after model verification |

Source: `profile.json`. Served model name `minicpm-v-4.7-35b-a3b-exl3` (`GET /v1/models` lists it; send it as `model`). Arguments of the profile: `--draft` (the DSpark pack), `--slots 4`, `--max-model-len 262144`, `--spec auto`, `--prefix-cache on`, `--prefix-cache-mib 32768`, `--sampling-defaults config/sampling_defaults.json`. No environment variable is set. Queue and request timeouts stay at the server defaults (300 s and 1,800 s, `KNOWN_ISSUES.md`). There is no tensor-parallel or two-node choice.

Site file: optional. `site_fields` lists `model_dir`, but the launcher refuses it for this two-pack lock: the packs must be the ones the launcher downloads (`KNOWN_ISSUES.md`, "Launching"). Port 8889 is also the default of the Qwen3.8-27B and Ling-3.1 runtimes; run one at a time on a host, or set `http_port` in a site file.

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | Default when a request names no setting: **off** (the server's default; `GET /v1/models` reports `thinks: false`), although the pack's chat template would think. Turn it on with `chat_template_kwargs: {"enable_thinking": true}`. The chat template has no effort variable, so effort levels are not stated for this pack. No thinking-token budget is offered (`budget.supported: false`) |
| Tools | yes | `tool_choice` `auto` and `none` only (`required` is refused with HTTP 400); at most 64 tools (65 are refused with HTTP 413). Both recorded in the baseline runs |
| Images | yes | Inline `data:` URI only (PNG or JPEG). Up to 9 slices of 448 pixels plus a thumbnail, at most 4,096 tokens an image |
| Constrained JSON (`response_format`) | yes | `json_object` and `json_schema` (`GET /v1/models` lists `text`, `json_object`, `json_schema`; capability `json_schema: true`). The qualification evidence holds one strict `json_schema` request, answered with the schema's object (`{"x": "ready"}`, `finish_reason: stop`) |
| Sampling penalties and `logit_bias` | yes | `GET /v1/models` lists `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` under `sampling`, so the server applies them |
| Prefix cache | yes | Automatic; pinned at 32,768 MiB, which holds two full-window entries. An exact repeat is served from the prompt length less 64 tokens; prompts of 128 tokens or fewer are not cached |
| Speculative decoding | yes | Automatic (`--spec auto` with the DSpark draft; the checkpoint has no MTP head) |
| Video | not a declared capability | Video containers (`data:video/mp4`) are refused; frames sent as images (at most 32 frames, 4,096 video tokens) are not covered by the qualification |
| Audio | no | Refused by the server |

Source: `profile.json` `capabilities`, `KNOWN_ISSUES.md`, the receipt `single/summary.json`, and the `GET /v1/models` and request records in the qualification evidence (`single/evidence/`, `performance/runs/`). Everything not listed as supported is refused (user guide section 5.10).

## 4. Sampling and output defaults

The profile starts with `--sampling-defaults config/sampling_defaults.json`, which carries the model card's instruct-mode values (quoted from `openbmb/MiniCPM-V-4.7-35B-A3B` at revision `98e79ba9`); the card states no thinking-mode set, so a thinking reply takes the pack's `generation_config.json` values. `GET /v1/models` reports three sets, applied to any value a request does not set:

| Set | temperature | top_p | top_k | min_p | presence_penalty | frequency_penalty | repetition_penalty |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `thinking` | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 0.0 | 1.0 |
| `non_thinking` | 0.7 | 0.95 | 56 | 0.0 | 0.0 | 0.0 | 1.03 |
| `completions` | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 0.0 | 1.0 |

Source: the bundle's `config/sampling_defaults.json` (pinned by hash in `profile.json` `files`), the `GET /v1/models` records in the qualification evidence and `KNOWN_ISSUES.md` ("Sampling defaults and thinking"). The card recommends `top_k` 100 for instruct mode; the server serves 56, the engine's cap. The `frequency_penalty` column and the `completions` set are the server's, not the card's.

A request that names nothing does not think, so it takes the `non_thinking` set. When you turn thinking on, leave room in `max_tokens` for the reasoning: the quality run used 8,192 tokens and no text reply was cut by that budget (`quality/q200/summary.json`).

## 5. Behaviour to expect

- A request that names no reasoning setting does not think; send `enable_thinking: true` in `chat_template_kwargs` for reasoning (`KNOWN_ISSUES.md`).
- **Replies to requests that send no sampling fields differ from version 2**, which applied the `generation_config.json` values to every reply: a reply that does not think now takes the `non_thinking` set in section 4. Send the fields explicitly to keep the earlier behaviour.
- **A cold server can exit under concurrent image and text load.** On a server that has just become ready, an image encoded while the drafter captures its first CUDA graph can invalidate that capture, and the engine exits (exit 70); every request in flight fails. A server that has warmed up is not affected. Send a few requests one at a time after start before opening concurrent image traffic, and run the server under the launcher or a supervisor that restarts it. See "Known issues" in the [v0.1.4 release notes](../../releases/v0.1.4/NOTES.md).
- The 4 slots share one 262,144-token KV pool and admission is in order. A request queued behind cold full-window prompts can wait: a full-window prefill took about 139 s in the speed runs (section 6), and the queue and request timeouts are the server defaults (300 s and 1,800 s). Concurrent full-window requests are not part of the qualification (`KNOWN_ISSUES.md`).
- Prefix-cache cuts never fall inside an image; a growing conversation is cached from its second turn (`KNOWN_ISSUES.md`, "Prefix cache: where the cuts are").
- Images are limited to 4,096 tokens each; video containers and audio are refused (section 3).
- **The sealed files predate the qualification.** `profile.json` still records `qualification.state: unverified`, and `KNOWN_ISSUES.md` describes the frozen configuration and names only version 1 as released. The sealed approval names the profile with a receipt in which every gate passed on the v0.1.4 binary (section 6). Where they differ, the release evidence is the record of what was measured on this commit.
- **The bundle's `README.md` says `response_format` `json_object` and `json_schema` are rejected** ("only text format is implemented"). The `GET /v1/models` records of the qualification list both formats, `profile.json` declares `json_schema: true`, and the qualification's `json_schema` request was answered with the schema's object. The README line is out of date for v0.1.4.

## 6. Measured behaviour

All figures are from version 3's qualification, recorded in the evidence archive `minicpmv47-35b-a3b-rexl3-sage-6.08-v3-evidence.tar.gz` (pinned by the sealed approval; not a release asset, see section 1): one GB10 node, engine `0.1.4` at commit `5dc1d10c4cee` (binary `rexl3-serve` sha256 `bdb996b35d452cac1fe5e51f90163bd67c67526389467e30e4b5c8a7a4033de2`), profile `minicpmv47-single-262k` (4 slots, window 262,144, DSpark draft on, vision on, prefix cache pinned at 32,768 MiB). The receipt is `single/summary.json`, the path named by the sealed approval. Every gate ran on the v0.1.4 binary; the receipt records no carried gate and no superseded row (`superseded: []`).

Speed: the gate's speed stage in 3 separate runs, all counted. Decode is the median of 5 streamed replies of 256 tokens at short context, speculative decoding on; prompt speed is a whole cold request at 50% of the window (131,097 tokens) and at the full window (260,189 tokens). Floors pass at 95% of the value shown.

| Quantity | Value | Recorded in |
| --- | --- | --- |
| Generation speed, one stream | 115.7 tok/s (114.1 to 116.1); floor 90 | `performance/performance-cases.json`, `performance/runs/run-0N-RESULT.json` |
| Prompt speed at 50% window fill (131,097 tokens, cold) | 2,712 tok/s (2,710 to 2,742); floor 2,188 | same |
| Prompt speed at full window fill (260,189 tokens, cold; about 138 to 139 s) | 1,873 tok/s (1,871 to 1,881); floor 1,512 | same |
| Draft acceptance during the speed runs | 0.656 to 0.657 | `performance/runs/run-0N-RESULT.json` (`spec.accept_rate`) |
| Lowest `MemAvailable` sampled during the speed runs | 42.27 to 42.61 GiB, no swap growth | same (`memory`) |
| Boot to ready | 13.6 s first boot, 12.3 s restart; stop 1.1 to 1.3 s | `lifecycle/lifecycle-cases.json` |

Realistic workload: during the Q200 text run (180 requests, two at a time, thinking on, greedy, `max_tokens` 8,192; client on the same host), one request generated a median of 114.8 tok/s, measured as completion tokens over the client's wall time for that request including its prompt (152,463 completion tokens in 1,389 s of request time; `quality/q200/summary.json`, `text180.e2e_throughput`).

| Gate | Result | Recorded in |
| --- | --- | --- |
| Exactness | 68 of 68 cases: drafted output equal to serial output (27 cases, greedy and sampled, over code, chat, structured, math, repeat and long prompts, plus speculation, seed and coverage checks), pinned replies (33), prefix cache (2), and chunked prefill (2,048- and 1,024-token chunks) equal to the default prefill (6 cases, at five prompt lengths from 1,498 to 261,260 tokens) | `exactness/exactness-cases.json`, `exactness/chunked/chunked.json` |
| Prefix cache | check passes (83 checks, 0 failures, 25 cache hits counted) | `exactness/prefix-cache/check_prefix_cache.log` |
| Context | 8 of 8 needle cases pass at 130,048 and 261,120 prompt tokens | `single/summary.json` |
| Vision | 3 of 3 (solid-colour images answered correctly; an image plus text request gave the correct tool call) | `single/summary.json` |
| Release gates | all PASS: doctor 9/9, lifecycle 10/10, capability 5/5, boundary 5/5, vision 3/3, context 8/8, exactness 68/68, prefix cache 1/1, performance 4/4, performance smoke 3/3, quality 5/5 | `single/summary.json` |

Quality (the Q200 suite, thinking on with `chat_template_kwargs: {"enable_thinking": true}`; text suites greedy, temperature 0 and top_p 1, `max_tokens` 8,192; the tool-calling suite at temperature 0.001, `max_tokens` 8,192; two client workers on the same host as the server). Q200 total 183 of 200 (91.5%). All 180 text replies finished with `stop`; none was cut by the token budget. These are this pack's regression baseline, not a claim of absolute quality:

| Suite | Correct | Accuracy | Floor |
| --- | --- | --- | --- |
| gsm8k | 76 of 80 | 95.0% | 92.5% |
| humaneval | 40 of 40 | 100.0% | 95.0% |
| ifeval | 34 of 40 | 85.0% | 80.0% |
| hard_reasoning | 20 of 20 (graded by an independent blind reviewer, as recorded in the evidence) | 100.0% | 90.0% |
| BFCL tool calling (20 hard cases) | 13 of 20 | 65.0% | 55.0% |

Recorded in `quality/q200/summary.json` and `quality/quality-cases.json`.

## 7. Limits of this release

- One GB10 node only; 4 slots sharing one 262,144-token window; no tensor-parallel or two-node profile.
- Images up to 4,096 tokens each; video containers and audio are refused; video as image frames is not covered by the qualification.
- Thinking is off unless a request asks for it; effort levels are not stated for this pack, and there is no thinking-token budget.
- Concurrent full-window requests were not qualified, and the queue and request timeouts are the server defaults (section 5).
- A cold server can exit under concurrent image and text load (section 5).
- The packs cannot be an existing local copy (`--site model_dir` is refused for this two-pack lock).
- The gates above are the qualification of version 3; no separate long-run (soak) result is part of them.
- The quality figures are one run on one node; a later release is held to the floors in section 6, not to a fixed target.
- Version 3 was qualified for engine commit `5dc1d10c4cee` and its release binary; a different engine build is not covered by this sheet.
- The readiness deadline is 600 s; the measured boots are in section 6.
- Host packages: `dependencies.lock.json` sets `host_policy: known-working`, with a tested floor of 580.142 and a highest qualified build of 580.178.04 for the NVIDIA driver packages `libnvidia-compute-580` and `nvidia-utils-580`. Any 580-branch build from 580.142 is accepted; a build after 580.178.04 prints `DRIVER_NOT_YET_QUALIFIED` and continues, and is not covered by this release's qualification evidence. Another driver branch, or a build below 580.142, is refused (`KNOWN_ISSUES.md`). See "Known issues" in the [v0.1.4 release notes](../../releases/v0.1.4/NOTES.md).

## 8. Where to look next

- The release's `KNOWN_ISSUES.md`: `runtimes/minicpm-v-4.7/minicpm-v-4.7-35b-a3b/v3/KNOWN_ISSUES.md` (it predates the qualification; see section 5)
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
- Reporting a problem: user guide section 11
