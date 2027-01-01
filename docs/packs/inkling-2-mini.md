# Pack sheet: `inkling2-mini-sage-4.23`

**Release v0.1.7 ships version `v3` of this model**, on the engine of every other model. The [release notes](https://github.com/REXL3/REXL3/releases/tag/v0.1.7) list what changed; the rest of this sheet describes the version named next.

Checked against model version `v1` in release `v0.1.4` (source commit `5dc1d10c4cee`, engine release `engine-v0.1.4-5dc1d10c`, bundle asset `inkling2-mini-sage-4.23-v1-bundle.tar.gz`, sealed approval sha256 `1ccc320825bcd4ae2c6b1bb7943bab8a6115a18589bbdf3241abae12e55223e5`). Version 1 is the first version of this runtime and is new in `v0.1.4`. One choice is approved and part of the release: the default, `inkling2-mini-single-262k`.

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `inkling2-mini-sage-4.23` | `profile.json` |
| Versions | `v1` (latest, v0.1.4) | `runtimes/inkling-2/inkling-2-mini/LATEST` |
| Release tag | version 1 ships in `v0.1.4` (there is no per-runtime tag) | `releases/v0.1.4/manifest.json` |
| Release assets (version 1) | `inkling2-mini-sage-4.23-v1-approval.json`, `inkling2-mini-sage-4.23-v1-bundle.tar.gz`. The qualification evidence archive `inkling2-mini-sage-4.23-v1-evidence.tar.gz` is not a release asset: it is held on the development release, and the sealed approval pins its sha256 (`eb980583…4b74`) and every file in it | the release page; `approval.json` (`evidence_asset`) |
| What it serves | Inkling-2-Mini (engine family `inkling2_loop`), EXL3 4.23 bits per weight, SAGE quantization of `thinkingmachines/Inkling-2-Mini` at revision `ed40e7da625f594fc9c4990f5f66be24873c22d7`, with the source model's BF16 vision tower; it speculates with the pack's own DSpark drafter (`mtp.safetensors` in the pack) | `model.lock.json`, `KNOWN_ISSUES.md` ("The model copy") |
| Model repository and revision | `REXL3/Inkling-2-Mini-EXL3-4.23bpw-SAGE-REXL3` at `852fd50d1a8449fa89554f1dde4c2d0583234493` | `model.lock.json` |
| Draft or second model | none for the approved choice (its drafter is inside the pack). The lock also pins `r0b0tlab/Inkling-2-Mini-DFlash2-EXL3-4.00bpw-SAGE-REXL3` at `cb45a3285a600bd37f0642ce13a00bb1ec9d0b69` for a choice that is not part of v0.1.4 (section 2); the launcher downloads the draft only for a choice whose arguments name `--draft`, so the default choice does not download it | `model.lock.json`, `profile.json`, the bundle's `scripts/runtime.py` |
| Model licence | Apache-2.0 (the pack's `LICENSE` and `NOTICE`; the base model is Apache-2.0) | `model.lock.json` |
| Download size | 43 target files, 14.47 GiB (15,538,124,547 bytes); free space needed: the remaining bytes plus a 1 GiB reserve. The bundle's `README.md` gives a locked total of 14.87 GiB (15,961,536,021 bytes) because it also counts the 0.39 GiB draft pack that the approved choice does not use | `model.lock.json`, the bundle's `README.md` |

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `inkling2-mini-single-262k` (default) | single node | 262,144 tokens | 1 | 8961 | `127.0.0.1` | at most 900 s (`readiness_timeout_s`, a ceiling) after model verification |

Source: `profile.json`; the approved choice is the one profile named in the sealed `approval.json`. Served model name `Inkling-2-Mini-EXL3-4.23bpw` (`GET /v1/models` lists it; send it as `model`). Arguments of the profile: `--max-model-len 262144`, `--slots 1`, `--spec auto` (with this pack, the pack's own DSpark drafter), `--prefix-cache on`, `--served-model-name Inkling-2-Mini-EXL3-4.23bpw`. The profile sets no environment variable, no reasoning default, no sampling-defaults file and no `--queue-timeout`. A site file is optional; the profile's site fields are `http_host`, `http_port`, `model_dir` (an existing local copy of the pack, verified read-only) and `binary_dir`. There is no tensor-parallel or two-node profile.

The sealed `profile.json` also lists two choices for a 24 GiB discrete card, `inkling2-mini-sm86-single-64k` and `inkling2-mini-sm86-dflash-single-64k` (65,536 tokens, ports 8962 and 8963). They are **not part of v0.1.4**: the approval does not name them and neither has a qualification receipt; they are planned for a later release. Use the default choice.

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | Default when a request names no setting: **on**, at the chat template's level `high` (`GET /v1/models` reports `thinks: true`, `level: high`, source `template`). A request names `reasoning_effort` (top level) or `chat_template_kwargs.reasoning_effort`: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. `GET /v1/models` reports every level, `none` included, as `thinks: true`, and lists `enable_thinking` and `preserve_thinking` as accepted but without effect (`accepted_inert`), so thinking cannot be switched off. No thinking-token budget: the model declares none and a budget is refused |
| Tools | yes | `tool_choice` `auto` and `none` only; at most 64 tools |
| Images | **partial** | Inline data URI only. Served through the pack's BF16 vision tower, but the image ingress differs from the reference processor (it resizes where the reference pads, and drops transparency where the reference composites it), and the tower's output has not been compared with the reference. The vision gate's functional probes pass (section 6). Treat image answers as unqualified (`KNOWN_ISSUES.md`, "Images are partial") |
| Constrained JSON (`response_format`) | yes | `json_object` and `json_schema` (`GET /v1/models` lists `text`, `json_object`, `json_schema`; capability `json_schema: true`). The qualification evidence holds one `json_schema` request, answered with HTTP 200 |
| Sampling penalties and `logit_bias` | yes | `GET /v1/models` lists `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` under `sampling`; `KNOWN_ISSUES.md` states the penalties are applied exactly on this runtime. No request in the qualification evidence sends a penalty or `logit_bias` |
| Prefix cache | yes | Automatic, unpinned: the engine carves two window-sized snapshots from the memory left after boot (`KNOWN_ISSUES.md`). `GET /v1/models` reports no reach (`prefix_cache_reach_tokens: null`) |
| Speculative decoding | yes | The pack's DSpark drafter (`--spec auto`), automatic |
| Video, audio | no | Refused by the server |

Source: `profile.json` `capabilities` and `description`, `KNOWN_ISSUES.md`, the receipt `qualification_clean/summary.json`, and the `GET /v1/models` records in the qualification evidence (`qualification_clean/evidence/`). Everything not listed as supported is refused (user guide section 5.10).

## 4. Sampling and output defaults

The profile names no model-card sampling defaults (no `--sampling-defaults`). `GET /v1/models` reports the same values for the `thinking`, `non_thinking` and `completions` sets: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence and frequency penalties 0.0, repetition penalty 1.0, with no source named (`source: null`). Whether these come from the pack's `generation_config.json` (pinned by hash in `model.lock.json`) or from the server's fallback (user guide section 5.4): not stated. Model-card sampling recommendations for this pack: not stated.

A request that names no reasoning setting thinks at level `high`, and thinking counts against the output budget, so set `max_tokens` generously; the profile's own smoke request uses 2,048 with `reasoning_effort` `low` for a one-word reply (`profile.json`). `KNOWN_ISSUES.md` asks for at least that budget on image turns. The quality runs used effort `high`, a text budget of 32,768 tokens and 8,192 for the tool-calling suite, at temperature 0 (top_p 1) for the text suites and 0.001 for the tool-calling suite (`q200/summary.json`).

## 5. Behaviour to expect

- **Greedy reasoning can loop on constraint-heavy prompts.** At temperature 0 the model can stay inside `reasoning_content`, repeating, until `max_tokens`, with no answer (`KNOWN_ISSUES.md`, "Greedy reasoning loops on constraint-heavy prompts"). In the quality run (greedy, effort `high`, 32,768-token text budget) 8 of the 180 text replies ran to the budget and were counted incorrect: seven IFEval prompts and one hard-reasoning prompt (`q200/summary.json`, `budget_cut_rows`). The server applies repetition, presence and frequency penalties, and the profile sets none; a client that wants one sends it.
- A request that names no reasoning setting thinks, at level `high`; `enable_thinking: false` does not turn it off (section 3). Reasoning is returned separately in `reasoning_content`. A small `max_tokens` can be spent entirely inside the reasoning, leaving no answer (`finish_reason: length`; the bundle's `docs/TROUBLESHOOTING.md`).
- Images are partial (section 3). `KNOWN_ISSUES.md` reports a reviewer's probes on one GB10 that named the dominant colour and a shape correctly, and a count of three squares that had no answer within 2,048 tokens (still reasoning).
- One slot: requests are served one at a time and the rest wait in the queue (user guide section 5.8). How long a request may wait before it is failed: not stated (the profile sets no `--queue-timeout`). A cold prompt of 261,796 tokens took about 170 s end to end (192 output tokens) in the full-window exactness check (`exactness/full-window.json`).
- The pack advertises 1,048,576 tokens; one GB10 holds 262,144 beside the weights and the two prefix snapshots (`KNOWN_ISSUES.md`, "Why the window is 262,144").
- The two 24 GiB-card choices in `profile.json` are not part of v0.1.4 (section 2). The sealed `KNOWN_ISSUES.md` describes "two choices" and does not mention that neither is released.
- **The sealed files predate the qualification.** `profile.json` still records `qualification.state: unverified`. `KNOWN_ISSUES.md` is titled "frozen configuration, not qualification", says "Not released", and states that the GB10 build and baseline gates, the Q200 runs, the nine-gate qualification and the clean-host dependency re-resolution are "NOT RUN" and that the speed floors are unset. The sealed approval names the default choice with a receipt in which every gate passed on the v0.1.4 binary, with speed floors set (section 6). Its measured speed and quality figures are from a 24 GiB discrete card or development builds, not from this qualification. Where they differ, the release evidence is the record of what was measured on this commit.
- **The bundle's `README.md` says `response_format` `json_object` and `json_schema` are rejected** ("only text format is implemented"). The `GET /v1/models` records list both formats, `profile.json` declares `json_schema: true`, and the qualification's `json_schema` request was served. The README line is out of date for v0.1.4.
- `KNOWN_ISSUES.md` names 580.178.04 as the highest driver build "this runtime was qualified on". This runtime's qualification ran on 580.142 (`doctor/doctor-cases.json`); 580.178.04 is the highest build in the shared dependency lock (section 7).

## 6. Measured behaviour

All figures are from version 1's qualification, recorded in the evidence archive `inkling2-mini-sage-4.23-v1-evidence.tar.gz` (pinned by the sealed approval; not a release asset, see section 1): one GB10 node, engine `0.1.4` at commit `5dc1d10c4cee` (binary `rexl3-serve` sha256 `bdb996b35d452cac1fe5e51f90163bd67c67526389467e30e4b5c8a7a4033de2`), 1 slot, window 262,144, vision on, prefix cache on, NVIDIA driver packages at build 580.142 (`doctor/doctor-cases.json`). The receipt is `qualification_clean/summary.json` (the path named by the sealed approval). Every gate ran on the v0.1.4 binary; the receipt records no carried gate and no superseded row (`superseded: []`).

Speed: the gate's speed stage, repeated in separate runs. Decode is the median of 5 streamed replies of 256 tokens at short context; prompt speed is a whole cold request at 50% of the window (131,106 tokens) and at the full window (260,025 tokens). Floors pass at 95% of the value shown.

| Quantity | Value | Recorded in |
| --- | --- | --- |
| Generation speed, one stream | 57.5 tok/s (56.4 to 58.6), median of the 3 runs the gate counts (runs 2 to 4; run 1, 57.0 tok/s, is in the archive and not counted); floor 43 | `performance/performance-cases.json`, `gb10/runN/RESULT.json` |
| Prompt speed at 50% window fill (131,106 tokens, cold) | 1,579 tok/s (1,567 to 1,596); floor 1,294 | same |
| Prompt speed at full window fill (260,025 tokens, cold) | 1,505 tok/s (1,496 to 1,522); floor 1,254 | same |
| Draft acceptance during the speed runs (DSpark) | 0.42 (0.422 to 0.425) | `gb10/runN/RESULT.json` (`spec.accept_rate`) |
| Lowest `MemAvailable` sampled during the speed runs | 61.08 to 61.15 GiB, no swap growth | `gb10/runN/RESULT.json` (`memory`) |
| Boot to ready | 5.0 s first boot, 7.0 s restart; stop 0.8 s | `lifecycle/lifecycle-cases.json` |
| Exactness | 69 of 69 cases pass: drafted output equal to serial output (24 seeded cases, greedy and sampled, over code, chat, structured, math, repeat and long prompts, plus speculation, seed and coverage checks, and the full window: 261,796 prompt tokens, 192 output tokens, drafted equal to serial and cached equal to cold), pinned replies (33), prefix cache (3), and chunked prefill (512-token chunks) equal to the default prefill at four prompt lengths from 1,500 to 60,022 tokens | `exactness/exactness-cases.json`, `exactness/full-window.json`, `exactness/chunked.json` |
| Prefix cache | check passes (86 checks, 0 failures, 35 cache hits counted); on a 12-turn tool loop `cached_tokens` is above 0 from turn 2 | `exactness/prefix-cache.log`, `gb10/runN/RESULT.json` |
| Images | vision gate 3 of 3; in the speed runs solid red, green and blue images were named correctly and an image-driven tool call was correct. Functional probes only (section 3) | `qualification_clean/summary.json`, `gb10/runN/RESULT.json` |
| Context | 8 of 8 needle cases pass at 131,072 and 262,144 tokens | `qualification_clean/summary.json` |
| Release gates | all PASS: doctor 9/9, lifecycle 10/10, capability 5/5, boundary 5/5, vision 3/3, context 8/8, exactness 69/69, prefix cache 1/1, performance 4/4, performance smoke 3/3, quality 5/5 | `qualification_clean/summary.json` |

Quality (the Q200 suite at reasoning effort `high`, text budget 32,768 tokens, tool-calling budget 8,192; temperature 0, and 0.001 for tool calling; one client on the same host as the server). The total is 180 of 200 (90.0%). These are this pack's regression baseline, not a claim of absolute quality:

| Suite | Correct | Accuracy | Floor |
| --- | --- | --- | --- |
| gsm8k | 79 of 80 | 98.75% | 90.0% |
| humaneval | 40 of 40 | 100.0% | 90.0% |
| ifeval | 33 of 40 (seven prompts ran to the token budget and count as incorrect) | 82.5% | 75.0% |
| hard_reasoning | 19 of 20 (graded by an independent reviewer, as recorded in the evidence; one prompt ran to the token budget and counts as incorrect) | 95.0% | 85.0% |
| BFCL tool calling (20 hard cases) | 9 of 20 | 45.0% | 35.0% |

Recorded in `q200/summary.json` and `quality/quality-cases.json`. Notes on this qualification:

- This is the runtime's first version, so its quality floors are those of the receipt's quality gate (`min_accuracy_pct`); how they were set: not stated.
- The Q200 summary records `quarantined_infra_rows_total: 11` while all 180 text rows are present and no infrastructure-failed row is listed (`infra_failed_row_ids: []`); what the 11 rows were: not stated.

## 7. Limits of this release

- One GB10 node only; one slot and a 262,144-token window (the pack advertises 1,048,576).
- One approved choice. `inkling2-mini-sm86-single-64k` and `inkling2-mini-sm86-dflash-single-64k` are listed in `profile.json` but are not part of v0.1.4 and have no qualification receipt.
- Images are partial: the ingress is not the reference's and the tower has not been compared with the reference (section 3).
- Audio and video are refused (section 3).
- Thinking cannot be switched off and has no token-budget parameter for this model.
- Greedy decoding (temperature 0) can loop inside the reasoning until `max_tokens` on constraint-heavy prompts (sections 4 and 5).
- The sampling penalties and `logit_bias` are listed by `GET /v1/models` but no request in the qualification evidence exercises them.
- Chunked prefill was compared with whole prefill up to 60,022 tokens; the full window (261,796 tokens) was checked for drafted equal to serial and cached equal to cold, not for chunked equal to whole.
- The gates above are the qualification of version 1; no separate long-run (soak) result is part of them.
- The quality figures are one run on one node; a later release is held to the floors in section 6, not to a fixed target. The tool-calling suite scored 45%.
- Version 1 was qualified for engine commit `5dc1d10c4cee` and its release binary; a different engine build is not covered by this sheet.
- The readiness deadline is 900 s; the measured boots are in section 6.
- Host packages: `dependencies.lock.json` sets `host_policy: known-working`. For the NVIDIA driver packages `libnvidia-compute-580` and `nvidia-utils-580` it records a tested floor of 580.142 (`min_driver`) and a highest qualified build of 580.178.04 (`max_driver`); this runtime's own qualification ran on 580.142. Any 580-branch build from 580.142 is accepted; a build after 580.178.04 prints `DRIVER_NOT_YET_QUALIFIED` and continues, and is not covered by this release's qualification evidence. Another driver branch, or a build below 580.142, is refused (the bundle's `docs/SETUP.md`). See "Known issues" in the [v0.1.4 release notes](../../releases/v0.1.4/NOTES.md).

## 8. Where to look next

- The release's `KNOWN_ISSUES.md`: `runtimes/inkling-2/inkling-2-mini/v1/KNOWN_ISSUES.md` (it predates the qualification and does not say that the two 24 GiB-card choices are not released; see section 5)
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
- Reporting a problem: user guide section 11
