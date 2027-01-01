# Pack sheet: `redsnow-5.3-flash-tp2-sage-4.91`

**Release v0.1.7 ships version `v5` of this model**, on the engine of every other model. The [release notes](https://github.com/REXL3/REXL3/releases/tag/v0.1.7) list what changed; the rest of this sheet describes the version named next.

Checked against model version `v3` in release `v0.1.4` (source commit `5dc1d10c4cee`, engine release `engine-v0.1.4-5dc1d10c`, bundle asset `redsnow-5.3-flash-tp2-sage-4.91-v3-bundle.tar.gz`, sealed approval sha256 `79cae548a2255f1b688541aa62228e67551175560e93a320a2276a6870405f9a`). Version 3 serves the same pack (revision `f6b89637`) and profile as versions 1 and 2. It declares structured output (`json_schema`).

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `redsnow-5.3-flash-tp2-sage-4.91` | `profile.json` |
| Versions | `v1` (v0.1.1, v0.1.2), `v2` (v0.1.3), `v3` (latest, v0.1.4) | `runtimes/glm-5.3/red-snow-5.3-flash-tp2/LATEST` |
| Release tag | version 3 ships in `v0.1.4` (there is no per-runtime tag) | `releases/v0.1.4/manifest.json` |
| Release assets (version 3) | `redsnow-5.3-flash-tp2-sage-4.91-v3-approval.json`, `redsnow-5.3-flash-tp2-sage-4.91-v3-bundle.tar.gz`. The qualification evidence archive `redsnow-5.3-flash-tp2-sage-4.91-v3-evidence.tar.gz` is not a release asset: it is held on the development release, and the sealed approval pins its sha256 (`b807e472…`) and every file in it | the release page; `approval.json` (`evidence_asset`) |
| What it serves | RED-SNOW-5.3-Flash (`Glm5NextForConditionalGeneration`, a GLM-5.3-Flash derivative, engine family `glm`), EXL3 4.91 bits per weight quantized with SAGE, on two GB10 nodes (tensor parallel, 2 ranks). SAGE is our own mixed-precision quantization method for EXL3. The method is not published. The pack card describes the model as one for authorized offensive-security work and states its limits; read it before deployment. | `MODEL.json`, `model.lock.json`, `KNOWN_ISSUES.md` |
| Model repository and revision | `vcruz305/RED-SNOW-5.3-FLASH-EXL3-SAGE-4.91bpw` at `f6b8963784254095a54944f2963b2925fcf4b199` | `model.lock.json` |
| Draft or second model | none (speculative decoding uses the MTP layer stored in the pack) | `model.lock.json` |
| Model licence | MIT (model card metadata and `LICENSE` of the pack; its base `Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16` and that model's base `zai-org/GLM-5.3-Flash` are MIT) | `model.lock.json` |
| Download size | 43 files (36 shards plus index, tokenizer and 5 small files), 199,538,523,078 bytes (185.8 GiB); both nodes need their own copy; free space needed: the remaining bytes plus a reserve | `model.lock.json`, `docs/SETUP.md` |

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `redsnow-tp2-512k` (default, and the only profile) | two nodes, tensor parallel (2 ranks) | 524,288 tokens | 1 | 8952 | the leader's `address` from the site file (the profile's `127.0.0.1` default is not used for two nodes; `docs/SETUP.md`) | at most 900 s (`readiness_timeout_s`, a ceiling) after model verification |

Source: `profile.json`. Served model name `RED-SNOW-5.3-FLASH-EXL3-SAGE-4.91bpw`. Arguments of the profile: `--slots 1`, `--max-model-len 524288`, `--kv-tokens 524288`, `--spec auto`, `--prefix-cache pool`, `--prefill-chunk 2048`, `--max-image-tokens 4096`, with the tensor-parallel arguments (`--tp-ranks 2`, `--tp-connect-timeout 300`, `--tp-ready-timeout 900`, `--tp-peer-timeout 60`, `--shutdown-grace 5`). Environment: `REXL3_MEMORY_FLOOR_GIB=2`, `REXL3_GLM_EMBED_IN_PLACE=1`, `REXL3_GLM_RESERVE_MARGIN_GIB=4`, `NCCL_MAX_NCHANNELS=4`, and the site's fabric interface and HCAs.

The pack advertises 1,048,576 tokens; at that window rank 0 cannot also hold the vision tower above its memory floor on this engine, so the profile ships at 524,288 (`KNOWN_ISSUES.md`, "Known issues"). The profile needs two GB10s joined by a RoCE link and a site file (user guide section 4.6): the sealed `config/cluster.tp2-512k.json` carries example network values the site must replace (nodes, fabric interface, HCAs and TP port; `http_port` is also a site field). The two-node profile does not download: set `nodes.leader.model_dir` and `nodes.follower.model_dir` to each node's complete copy (`docs/SETUP.md`, "Required two-node site and pre-staged ranks"). Rank 0 serves HTTP and holds the vision tower. Each node needs huge pages off and at least 114 GiB of idle `MemAvailable` before the group starts; the launcher's pre-flight enforces it (`KNOWN_ISSUES.md`, "Memory").

**An API key is required from v0.1.4.** The leader listens on its address from the site file, and the v0.1.4 `rexl3-serve` does not start on a network address without a key. Make a key file (one line of 16 to 512 visible characters, `chmod 600`) on the controller and on the leader, and name both in the site file as `api_key_file` and `nodes.leader.api_key_file`. Clients then send `Authorization: Bearer <key>`; the health routes stay open. See the v0.1.4 release notes, "Breaking changes".

Only this two-node unit is in production; RED-SNOW-5.3-Flash has no single-node recipe in v0.1.4. The sealed `KNOWN_ISSUES.md` mentions a single-node entry of a different pack; that entry is not part of this tree.

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | Default when a request names no setting: **off** (`GET /v1/models` reports `thinks: false`). The pack's chat template opens a think block only when `chat_template_kwargs.enable_thinking` is true. The template never reads `reasoning_effort`; effort levels have no effect on this pack. No thinking-token budget is offered |
| Tools | yes | `tool_choice` `auto` and `none` only. See section 5 for tool behaviour with thinking off |
| Images | yes | Inline data URI only; up to 4 images a request, at most 4,096 image tokens each (a larger image is scaled down, not refused) |
| Constrained JSON (`response_format`) | yes | `json_object` and `json_schema` (`GET /v1/models` lists `text`, `json_object`, `json_schema`; capability `json_schema: true`). The qualification evidence holds one `json_schema` request, answered with HTTP 200 and the schema's object (`{"x": "ready"}`) |
| Sampling penalties and `logit_bias` | yes | `GET /v1/models` lists `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` under `sampling`, so the server applies them |
| Prefix cache | yes | Automatic; entries live in the KV pool's idle pages (`--prefix-cache pool`) and reach 524,288 tokens |
| Speculative decoding | yes | Automatic (`--spec auto`, the pack's MTP layer) |
| Audio, video | no | Refused by the server |

Source: `profile.json` `capabilities`, `KNOWN_ISSUES.md`, the receipt `tp2/qualification/summary.json`, and the `GET /v1/models`, tool-matrix and boundary records in the qualification evidence. Everything not listed as supported is refused (user guide section 5.10).

## 4. Sampling and output defaults

The pack's card and its `generation_config.json` give temperature 0.7 and top_p 0.95; the card states no top_k. The profile carries no sampling flag; the server reads the file, so a request that leaves them out gets 0.7 and 0.95, and `top_k` 20, the server's fallback (`KNOWN_ISSUES.md`, "Reasoning and sampling"). `GET /v1/models` reports these values under `sampling_defaults` for thinking, non-thinking and completions requests, with no penalty. A request that names nothing does not think. When you turn thinking on, leave room in `max_tokens` for the reasoning. The quality run (thinking off) used 8,192 tokens and no text row was cut by that budget (`tp2/quality/q200/summary.json`).

## 5. Behaviour to expect

- **With thinking off, the model may answer a tool request from memory instead of calling the tool.** The same cases called the right tool with thinking on; send `enable_thinking: true` for tool use (`KNOWN_ISSUES.md`, "Known issues"). Quality with thinking on is not otherwise measured (section 7).
- **Some replies after a tool call start with reasoning text that ends in a closing think tag (`</think>`).** A client that shows the reply as it arrives will show that text before the answer; strip everything up to the last `</think>` for a clean answer (`KNOWN_ISSUES.md`).
- A request that names no reasoning setting does not think; send `enable_thinking: true` in `chat_template_kwargs` for reasoning (`KNOWN_ISSUES.md`, "Reasoning and sampling").
- One slot. A cold full-window prompt takes about 515 s to prefill (section 6), and a request sent meanwhile waits behind it.
- A cache entry lives in the KV pool's idle pages: a full-window prompt that differs from the cached one evicts it before its prefill, while a follow-up turn that shares the cached prefix keeps it (`KNOWN_ISSUES.md`, "Known issues").
- The pack's chat template injects its own system prompt (about 176 tokens or more) into every prompt, so a short request may report a few cached tokens once another request has been served (`KNOWN_ISSUES.md`).
- **The image cache encodes a repeated image once.** On v0.1.4 an image the server has already encoded is served from its cache, so a request that repeats an earlier image does not encode it again.
- The pack card says the vision components are packaged but not quality-tested by the publisher; the qualification here checks colour images and an image-plus-text request only (section 6).
- Frames between the two nodes after the rank rendezvous are not encrypted or authenticated: keep the link between them private (v0.1.4 release notes, "Known issues").
- The sealed `profile.json` still records `qualification.state: unverified`, and the sealed `KNOWN_ISSUES.md` describes the frozen configuration before qualification (its reference figures are from a development build, not the receipt). The qualification of this version is the evidence archive (section 6); where the two differ, the evidence is the record of what was measured.
- The sealed `site.example.json` is a generic two-node example: its `http_port` (8940) and model directories are not this profile's values. Set `http_port` (the profile default is 8952) and each node's directories for your site.

## 6. Measured behaviour

All figures are from this version's evidence archive `redsnow-5.3-flash-tp2-sage-4.91-v3-evidence.tar.gz` (named in the sealed approval) unless stated: two GB10 nodes, tensor parallel (2 ranks), profile `redsnow-tp2-512k` (1 slot, window 524,288, MTP drafting on, vision on). Every gate ran fresh on the release binaries (engine `0.1.4`, commit `5dc1d10c4cee`, `rexl3-serve` `bdb996b3…`, `rexl3-cluster` `ea7502f7…`) in one full chain; none was carried from an earlier build.

The receipt comes from a second, clean run of the whole chain on freshly started servers. A first run on this engine failed two gates because of how it was run, not because of the engine: a quality-eval check sent requests to the leader while the context gate was measuring, and a capability gate repeated on the same running group met an image the image cache had already encoded. Both failed runs are kept; no figure from them is used here.

Realistic workload first. During the Q200 text run (180 requests, one at a time, thinking off, greedy, `max_tokens` 8,192; client on a host remote from the leader), every request finished with `stop`, and one request generated a median of 31.3 tok/s, measured as completion tokens over the client's wall time for that request including its prompt (28,915 completion tokens in 837 s of request time; `tp2/quality/q200/summary.json`, `text180.e2e_throughput`). These are different prompts and replies from the 256-token gate replies below, so the two speeds are not comparable.

Baseline gate on the release binaries (three runs, each a fresh server; each figure is the median of the three run results; `tp2/performance/performance-cases.json`, per-run detail in `tp2/performance/runs/run-0N-RESULT.json`):

| Quantity | Method | Value |
| --- | --- | --- |
| Generation speed, one stream | 5 streamed replies of 256 tokens per run, MTP drafting on, short context; per-run median of the 5 | 34.4 tok/s (34.4 to 34.5); floor 27 |
| Prompt speed at 50% window fill | one cold prompt of 262,337 tokens (a needle-in-a-haystack fill) per run, about 239 s | 1,097 tok/s (1,096 to 1,099); floor 851 |
| Prompt speed at full window fill | one cold prompt of 520,333 tokens (needle fill plus a tool call) per run, about 515 s | 1,010 tok/s (1,007 to 1,017); floor 788 |
| Lowest free memory during the baseline runs | minimum `MemAvailable` the gate sampled on the leader node (rank 0) in each run | 7.06 to 7.30 GiB, no swap |

Draft acceptance over each baseline run was 0.69 to 0.70 (accepted over drafted tokens, `spec` in the run results). The follower's memory is not sampled by the gate.

Other gates (`tp2/qualification/summary.json`, all 11 gates PASS):

| Gate | Result | Recorded in |
| --- | --- | --- |
| Doctor | 9 of 9 | `tp2/doctor/doctor-cases.json` |
| Lifecycle | 10 of 10 (boot, serve, stop and leak checks on both ranks, then a restart in new processes with the same reply; boot to ready took 22.3 s and 21.6 s, stop 5.4 s and 5.5 s) | `tp2/lifecycle/lifecycle-cases.json` |
| Capability, boundary | 5 of 5 each (boundary includes the `json_schema` request answered above) | `tp2/qualification/summary.json` |
| Vision | 3 of 3 | `tp2/qualification/summary.json` |
| Context | 12 of 12 (needles at 10%, 50%, 90% and 33/66/90% depth in windows of 131,072, 262,144 and 524,288 tokens) | `tp2/qualification/summary.json` |
| Exactness | 68 of 68 cases (27 drafted equals serial; 6 chunked prefill equals whole prefill at chunk sizes 512 and 256 and the default, the longest a 522,912-token prompt; 33 reply captures byte-identical to the pinned baseline; 2 prefix cache) | `tp2/exactness/exactness-cases.json` |
| Prefix cache | gate passes; a shared prefix is served from the cache and the reply is identical (86 checks, 0 failures, 53 hits) | `tp2/exactness/prefix-cache/check_prefix_cache.log` |
| Performance, performance smoke | 4 of 4, 3 of 3 | `tp2/performance/performance-cases.json` |
| Quality | 5 of 5 suites at or above their floors | `tp2/quality/quality-cases.json` |

The baseline runs also answered solid red, green and blue images correctly and made the right tool call for an image-plus-text request (`tp2/performance/runs/run-0N-RESULT.json`, "Vision"). A separate check outside the sealed receipt, on the same binaries and servers at the full window of 524,288 tokens, found drafted output equal to serial output and cached output equal to cold output. Its record is not part of the evidence archive.

Quality: the Q200 suite, thinking off (`chat_template_kwargs: {"enable_thinking": false}`), two GB10s, one slot, one client worker on a host remote from the leader. Text suites greedy (temperature 0, top_p 1) with `max_tokens` 8,192; the tool-calling suite at temperature 0.001 with `max_tokens` 8,192. Q200 total 159 of 200 (79.5%). Recorded in `tp2/quality/q200/summary.json` and `tp2/quality/quality-cases.json`. These are this pack's own regression baseline, not a claim of absolute quality:

| Suite | Correct | Accuracy | Floor |
| --- | --- | --- | --- |
| gsm8k | 69 of 80 | 86.25% | 83.75% |
| humaneval | 39 of 40 | 97.5% | 92.5% |
| ifeval | 30 of 40 | 75.0% | 70% |
| hard_reasoning | 13 of 20 (graded by an independent manual review: a fresh reviewer given only the review packet, blind to the run) | 65.0% | 60% |
| BFCL tool calling (20 hard cases) | 8 of 20 | 40.0% | 30% |

All 180 text rows finished with `stop`; none was cut by the token budget. The tool-calling suite ran with thinking off only, where the model may answer a tool request from memory (section 5); its score with thinking on is not measured.

## 7. Limits of this release

- Two GB10 nodes only, tensor parallel; no single-node profile in this tree.
- Window 524,288 tokens, not the 1,048,576 the pack advertises (section 2).
- Images up to 4,096 tokens each (larger images are scaled down; the quality effect on fine detail is not measured); video and audio are refused (section 3).
- Thinking is off unless a request asks for it; with thinking off tool requests may be answered from memory (section 5).
- Q200 was run with thinking off only; quality with thinking on is not measured.
- One slot; concurrent requests queue.
- The gates in section 6 are the qualification of this version; no 24-hour soak is part of them. The follower node's memory is not sampled by the gate.
- The quality figures are one run on one cluster; a later version is held to them with a stated noise allowance, not to a fixed target.
- The engine was qualified for this exact commit and binaries; a different engine build is not covered by this sheet.
- NVIDIA driver: version 3 accepts any 580-branch build from 580.142. A build after 580.178.04 (the highest this release was qualified on) prints the warning `DRIVER_NOT_YET_QUALIFIED` and continues, and is not covered by the qualification evidence. Both driver packages must be the same build on every node. NCCL: `libnccl2` 2.30.7 or later on major version 2, the same version on both nodes (`dependencies.lock.json`). See section 4.5 of the [user guide](../USER_GUIDE.md). Version 1 pins one exact driver build; see "Known issues" in the [v0.1.1 release notes](../../releases/v0.1.1/NOTES.md).

## 8. Where to look next

- This version's `KNOWN_ISSUES.md`: `runtimes/glm-5.3/red-snow-5.3-flash-tp2/v3/KNOWN_ISSUES.md`
- The v0.1.4 release notes, "Known issues" and "Breaking changes"
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
- Reporting a problem: user guide section 11
