# Pack sheet: `qwen4-35b-a3b-sage-rexl3-5.89`

**Release v0.1.7 ships version `v3` of this model**, on the engine of every other model. It reads images, keeps the prompt cache in the shared context memory, reads prompts exactly, and serves `tool_choice` `required` and named functions. The [release notes](https://github.com/REXL3/REXL3/releases/tag/v0.1.7) list what changed; the rest of this sheet describes the version named next.

Checked against model version `v1` in release `v0.1.4` (source commit `5dc1d10c4cee`, engine release `engine-v0.1.4-5dc1d10c`, bundle asset `qwen4-35b-a3b-sage-rexl3-5.89-v1-bundle.tar.gz`, sealed approval sha256 `071e0454ce06ce2dcc53894ae2ad78eceaf402f470047c045eaf184e2c79b4c9`). Version 1 is the first version of this runtime and is new in `v0.1.4`. Two choices are approved and part of the release: the default, `qwen4-35b-a3b-single-262k-mtp` (the pack's own MTP head), and `qwen4-35b-a3b-single-262k` (the DFlash2 draft).

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `qwen4-35b-a3b-sage-rexl3-5.89` (the entry and its DFlash2 choice); the MTP choice carries its own runtime id, `qwen4-35b-a3b-mtp-sage-rexl3-5.89` | `profile.json`; `approval.json` (`profiles`) |
| Versions | `v1` (latest, v0.1.4) | `runtimes/qwen4/qwen4-35b-a3b/LATEST` |
| Release tag | version 1 ships in `v0.1.4` (there is no per-runtime tag) | `releases/v0.1.4/manifest.json` |
| Release assets (version 1) | `qwen4-35b-a3b-sage-rexl3-5.89-v1-approval.json`, `qwen4-35b-a3b-sage-rexl3-5.89-v1-bundle.tar.gz`. The qualification evidence archive `qwen4-35b-a3b-sage-rexl3-5.89-v1-evidence.tar.gz` is not a release asset: it is held on the development release, and the sealed approval pins its sha256 (`88337dec…cf8b`) and every file in it | the release page; `approval.json` (`evidence_asset`) |
| What it serves | Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, engine family `qwen4_moe`), EXL3 5.89 bits per weight, SAGE quantization of `Qwen/Qwen4-35B-A3B` at revision `c06f0c19`. The default choice speculates with the pack's own MTP head; the other choice drafts with a separate DFlash2 draft pack | `model.lock.json`, `KNOWN_ISSUES.md` |
| Model repository and revision | `r0b0tlab/Qwen4-35B-A3B-EXL3-5.89bpw-SAGE-REXL3` at `45369ceca7638c7ebb7e40c6642cb63e6ad2ad7d` | `model.lock.json` |
| Draft or second model | none for the default (MTP) choice. The DFlash2 choice uses the lock's `draft` role, `r0b0tlab/Qwen4-35B-A3B-DFlash2-EXL3-4.00bpw` at `fad58cd4ad9a9d36df83f04cf2077ca9fad99bab` (a 4.00 bpw EXL3 quantization of `RadixArk/Qwen4-35B-A3B-Dflash2`). The launcher downloads the draft only for a choice whose arguments name `--draft` | `model.lock.json`, `profile.json`, the bundle's `scripts/runtime.py` |
| Model licence | Apache-2.0 for the target pack (model card metadata of the pack repository; the `LICENSE` file is locked) and for the draft pack (its `LICENSE` and model card; the source draft is Apache-2.0) | `model.lock.json` |
| Download size | MTP choice (default): 19 target files, 84.43 GiB (90,654,610,581 bytes). DFlash2 choice: the same plus 6 draft files, 0.38 GiB (405,463,449 bytes), 84.81 GiB in all (91,060,074,030 bytes). Free space needed: the remaining bytes plus a 1 GiB reserve. The bundle's `README.md` gives the 84.81 GiB total because it counts both roles. Of the target's bytes, 38.15 GiB is the exact n-gram rows file and 19.37 GiB the smaller coded n-gram table; the lock lists both and the launcher refuses a folder without either | `model.lock.json`, the bundle's `README.md`, `KNOWN_ISSUES.md` ("The n-gram table: two forms") |

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen4-35b-a3b-single-262k-mtp` (default) | single node | 262,144 tokens | 16 | 8965 | `127.0.0.1` | at most 600 s (`readiness_timeout_s`, a ceiling) after model verification |
| `qwen4-35b-a3b-single-262k` | single node | 262,144 tokens | 16 | 8965 | `127.0.0.1` | at most 600 s after model verification |

Source: `profile.json`; both choices are named in the sealed `approval.json`, each with its own receipt. Served model name `default` (`GET /v1/models` lists it; send it as `model`).

Arguments of the default choice: `--max-model-len 262144`, `--spec mtp`, `--prefix-cache on`, `--no-vision`, `--default-reasoning-effort high`, `--served-model-name default`, `--slots 16`, `--queue-timeout 1500`, `--sampling-defaults config/sampling_defaults.json`. The DFlash2 choice is the same line with `--draft` (the lock's draft role) and `--spec auto` in place of `--spec mtp`. Neither choice sets an environment variable; the n-gram table warms in the background after readiness (section 5). The prefix cache is sized by the engine (no `--prefix-cache-mib`).

Site file: optional. The MTP choice's site fields are `http_host`, `http_port` and `model_dir` (an existing local copy of the pack, verified read-only); the DFlash2 choice takes only `http_host` and `http_port`, because it is served from the packs the launcher downloads (`KNOWN_ISSUES.md`). There is no tensor-parallel or two-node profile.

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | Default when a request names no setting: **on**, at effort `high` (`--default-reasoning-effort high`; `GET /v1/models` reports `thinks: true`, `effort: high`, source `--default-reasoning-effort`). A request names `chat_template_kwargs.reasoning_effort` (`xhigh`, `high`, `low`, `off`), `chat_template_kwargs.enable_thinking` and/or `chat_template_kwargs.preserve_thinking`. `GET /v1/models` also lists a top-level `reasoning_effort` and a top-level `max_reasoning_tokens` (a thinking-token budget, `budget.supported: true`); no request in the qualification evidence sends `max_reasoning_tokens` |
| Tools | yes | `tool_choice` `auto` and `none` only; at most 64 tools (65 tools are refused with HTTP 413 in the baseline runs) |
| Images | **no** | Refused with HTTP 400. Both choices run `--no-vision`, so images are off in this profile, and image input on this model is not qualified. The v0.1.5 engine builds this family's vision tower, and the pack carries the source model's vision tensors, but neither choice uses them. Vision is declared off (receipt `vision_exception`). The sealed `KNOWN_ISSUES.md` ("Vision") says the tower is not built; that text predates the v0.1.5 engine |
| Constrained JSON (`response_format`) | yes | `json_object` and `json_schema` (`GET /v1/models` lists `text`, `json_object`, `json_schema`; capability `json_schema: true`). The qualification evidence of each choice holds one `json_schema` request, answered with HTTP 200 |
| Sampling penalties and `logit_bias` | yes | `GET /v1/models` lists `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` under `sampling`, so the server applies them. No request in the qualification evidence sends a penalty or `logit_bias` |
| Prefix cache | yes | Automatic; sized by the engine. `GET /v1/models` reports a reach of 786,432 tokens and a shared KV pool of 262,144 tokens |
| Speculative decoding | yes | Automatic. Default choice: the pack's MTP head (`--spec mtp`). Other choice: the DFlash2 draft (`--spec auto` with `--draft`); with a draft the MTP head is not loaded |
| Video, audio | no | Refused by the server |

Source: `profile.json` `capabilities`, `KNOWN_ISSUES.md`, the receipts `mtp/qualification/summary.json` and `plain/qualification/summary.json`, and the `GET /v1/models` records in the qualification evidence (`mtp/qualification/evidence/`, `plain/qualification/evidence/`). Everything not listed as supported is refused (user guide section 5.10).

## 4. Sampling and output defaults

Both choices start with `--sampling-defaults config/sampling_defaults.json`, which carries the model card's per-mode recommendations (quoted from `Qwen/Qwen4-35B-A3B` at revision `c06f0c19`). `GET /v1/models` reports three sets, applied to any value a request does not set:

| Set | temperature | top_p | top_k | min_p | presence_penalty | frequency_penalty | repetition_penalty |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `thinking` | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 0.0 | 1.0 |
| `non_thinking` | 0.7 | 0.8 | 20 | 0.0 | 1.5 | 0.0 | 1.0 |
| `completions` | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 0.0 | 1.0 |

Source: the bundle's `config/sampling_defaults.json` (pinned by hash in `profile.json` `files`) and the `GET /v1/models` records in the qualification evidence. The `frequency_penalty` column and the `completions` set are the server's, not the card's.

A request that names no reasoning setting thinks at effort `high`, and thinking counts against the output budget, so set `max_tokens` generously; the profile's own smoke request uses 2,048 for a one-word reply (`profile.json`). The quality runs used effort `high`, a text budget of 65,536 tokens and 8,192 for the tool-calling suite, at temperature 0 (top_p 1) for the text suites and 0.001 for the tool-calling suite (`mtp/q200/summary.json`, `plain/q200/summary.json`).

## 5. Behaviour to expect

- A request that names no reasoning setting thinks, at effort `high`. Reasoning is returned separately in `reasoning_content`. A small `max_tokens` can be spent entirely inside the reasoning, leaving no answer (`finish_reason: length`; the bundle's `docs/TROUBLESHOOTING.md`).
- **Long greedy generations can run to the budget.** In the quality run (greedy, effort `high`, 65,536-token text budget) one IFEval prompt (`ifeval-037`) ran to the budget with no usable answer and was counted incorrect, on both choices (`mtp/q200/summary.json`, `plain/q200/summary.json`, `budget_cut_rows`). The sealed `KNOWN_ISSUES.md` does not list this point.
- **Decode is about 20% slower during the first ~50 s after ready** on text whose n-gram rows are not yet resident: the server becomes ready before the 38.15 GiB exact rows file has been read into the page cache. Replies are not affected; the warm ends by itself (`KNOWN_ISSUES.md`, "Release status and current known issues").
- A prefix-cache hit at a cut inside a KV page does not restore the MTP head's one-ahead row. Replies are not affected (drafts only decide how many tokens a verify step carries); `KNOWN_ISSUES.md` records identical outputs on 8 cached prompts of 391 to 4,188 tokens, with 7 more drafted tokens out of 1,566 on the cached runs.
- Both choices give the same tokens as serial decoding: the exactness gate found drafted equal to serial on both, including at the full window (section 6).
- The 16 slots share one 262,144-token KV pool; the flags do not give 262,144 tokens per slot. Requests are admitted in order; a request that does not fit waits and is failed with HTTP 503 after 1,500 s in the queue (`--queue-timeout 1500`; `KNOWN_ISSUES.md`, "Serving contract"). A cold prompt of 261,819 tokens took about 150 s end to end (192 output tokens) in the full-window exactness check (`mtp/exactness/full-window.json`, `plain/exactness/full-window.json`).
- Image input is refused; see section 3.
- The K=8 coded n-gram table is a documented smaller option, not a profile choice: the launcher verifies the folder against the lock and refuses a folder without the 38.15 GiB rows file (`KNOWN_ISSUES.md`, "The n-gram table: two forms").
- **The sealed files predate the qualification.** `profile.json` still records `qualification.state: unverified`; `KNOWN_ISSUES.md` is titled "frozen configuration, not qualification", says "Not released yet", and lists the gate run, the nine gates on the release binary and the seal as open gaps. The sealed approval names both choices, each with a receipt in which every gate passed on the v0.1.4 binary (section 6). Where they differ, the release evidence is the record of what was measured on this commit.
- **The bundle's `README.md` says `response_format` `json_object` and `json_schema` are rejected** ("only text format is implemented"). The `GET /v1/models` records of the qualification list both formats, `profile.json` declares `json_schema: true`, and the qualification evidence of both choices holds a `json_schema` request that was served. The README line is out of date for v0.1.4.
- `KNOWN_ISSUES.md` gives earlier, pre-gate figures (decode 96.3 tok/s with the draft and 84-87 tok/s with MTP on a code prompt, cold prefill 2,054 to 2,798 tok/s at 2K to 72K tokens, boot 7-8.5 s, a first quality baseline of 178 of 200 at an 8,192-token budget). The file says they are not gate results; section 6 holds the gate results.

## 6. Measured behaviour

All figures are from version 1's qualification, recorded in the evidence archive `qwen4-35b-a3b-sage-rexl3-5.89-v1-evidence.tar.gz` (pinned by the sealed approval; not a release asset, see section 1): one GB10 node, engine `0.1.4` at commit `5dc1d10c4cee` (binary `rexl3-serve` sha256 `bdb996b35d452cac1fe5e51f90163bd67c67526389467e30e4b5c8a7a4033de2`), 16 slots, window 262,144, vision off, prefix cache on, NVIDIA driver packages at build 580.178.04 (`mtp/doctor/doctor-cases.json`, `plain/doctor/doctor-cases.json`). The receipts are `mtp/qualification/summary.json` (default choice) and `plain/qualification/summary.json` (DFlash2 choice), the paths named by the sealed approval. Every gate of both receipts ran on the v0.1.4 binary; neither receipt records a carried gate or a superseded row (`superseded: []`).

Speed: the gate's speed stage on each choice, repeated in separate runs. Decode is the median of 5 streamed replies of 256 tokens at short context; prompt speed is a whole cold request at 50% of the window (131,107 tokens) and at the full window (260,085 tokens). Floors pass at 95% of the value shown.

| Quantity | MTP choice (default) | DFlash2 choice | Recorded in |
| --- | --- | --- | --- |
| Generation speed, one stream | 87.3 tok/s (87.2 to 87.4), median of the 3 runs the gate counts (runs 2 to 4; run 1, 87.0 tok/s, is in the archive and not counted); floor 73 | 95.4 tok/s (95.0 to 96.0), median of 4 runs; floor 89 | `<choice>/performance/performance-cases.json`, `<choice>/gb10/runN/RESULT.json` |
| Prompt speed at 50% window fill (131,107 tokens, cold) | 1,863 tok/s (1,859 to 1,872); floor 1,657 | 1,874 tok/s (1,869 to 1,901); floor 1,633 | same |
| Prompt speed at full window fill (260,085 tokens, cold) | 1,736 tok/s (1,723 to 1,743); floor 1,556 | 1,745 tok/s (1,740 to 1,770); floor 1,544 | same |
| Draft acceptance during the speed runs | 0.714 (0.7137 to 0.7143) | 0.584 to 0.587 | `<choice>/gb10/runN/RESULT.json` (`spec.accept_rate`) |
| Lowest `MemAvailable` sampled during the speed runs | 56.80 to 57.09 GiB, no swap growth | 58.88 to 59.04 GiB, swap growth at most 0.0011 GiB | `<choice>/gb10/runN/RESULT.json` (`memory`) |
| Boot to ready | 5.6 s first boot, 7.6 s restart; stop 0.8 s | 5.6 s first boot, 7.8 s restart; stop 0.8 s | `mtp/lifecycle/lifecycle-cases.json`, `plain/lc/lifecycle/lifecycle-cases.json` |

`<choice>` is `mtp` for the default choice and `plain` for the DFlash2 choice.

| Gate result (both choices) | Value | Recorded in |
| --- | --- | --- |
| Exactness | 69 of 69 cases pass on each choice: drafted output equal to serial output (24 seeded cases, greedy and sampled, over code, chat, structured, math, repeat and long prompts, plus speculation, seed and coverage checks, and the full window: 261,819 prompt tokens, 192 output tokens, drafted equal to serial and cached equal to cold), pinned replies (33), prefix cache (3), and chunked prefill (512-token chunks) equal to the default prefill at four prompt lengths from 1,495 to 60,022 tokens | `<choice>/exactness/exactness-cases.json`, `full-window.json`, `chunked.json` |
| Prefix cache | check passes on each choice (83 checks, 0 failures, 28 cache hits counted); on a 12-turn tool loop `cached_tokens` is above 0 from turn 2 | `<choice>/exactness/prefix-cache.log`, `<choice>/gb10/runN/RESULT.json` |
| Context | 8 of 8 needle cases pass at 131,072 and 262,144 tokens on each choice | `<choice>/qualification/summary.json` |
| Release gates | all PASS on each choice: doctor 9/9, lifecycle 10/10, capability 5/5, boundary 5/5, vision 2/2 (the refusal, under the declared-off exception), context 8/8, exactness 69/69, prefix cache 1/1, performance 4/4, performance smoke 3/3, quality 5/5 | `mtp/qualification/summary.json`, `plain/qualification/summary.json` |

Quality (the Q200 suite at reasoning effort `high`, text budget 65,536 tokens, tool-calling budget 8,192; temperature 0, and 0.001 for tool calling; two client workers on the same host as the server). Both choices gave the same scores; the total is 179 of 200 (89.5%) on each. These are this pack's regression baseline, not a claim of absolute quality:

| Suite | Correct (each choice) | Accuracy | Floor |
| --- | --- | --- | --- |
| gsm8k | 78 of 80 | 97.5% | 95.0% |
| humaneval | 40 of 40 | 100.0% | 95.0% |
| ifeval | 28 of 40 (one prompt ran to the token budget and counts as incorrect) | 70.0% | 70.0% |
| hard_reasoning | 20 of 20 (graded by an independent reviewer, as recorded in the evidence) | 100.0% | 85.0% |
| BFCL tool calling (20 hard cases) | 13 of 20 | 65.0% | 45.0% |

Recorded in `mtp/q200/summary.json`, `plain/q200/summary.json` and `<choice>/quality/quality-cases.json`. Notes on this qualification:

- The floors are two cases below the first baseline at effort `high` recorded in `KNOWN_ISSUES.md` (78, 40, 30, 19 and 11 cases). IFEval scored exactly at its floor on both choices.
- The doctor gate of the MTP choice reports the bundle's runtime id (`qwen4-35b-a3b-sage-rexl3-5.89`) beside the choice's own (`qwen4-35b-a3b-mtp-sage-rexl3-5.89`); both are recorded and the gate passes.

## 7. Limits of this release

- One GB10 node only; 16 slots sharing one 262,144-token window.
- No image input: both choices run with vision off, and image input is not qualified. The v0.1.5 engine builds this family's vision tower; the sealed files that say it is not built predate it. When the exception that allows shipping without images ends: not stated.
- Audio and video are refused (section 3).
- The thinking-token budget (`max_reasoning_tokens`), the sampling penalties and `logit_bias` are listed by `GET /v1/models` but no request in the qualification evidence exercises them.
- Chunked prefill was compared with whole prefill up to 60,022 tokens; the full window (261,819 tokens) was checked for drafted equal to serial and cached equal to cold, not for chunked equal to whole.
- The DFlash2 choice cannot use an existing local copy of the packs (`--site model_dir`); only the MTP choice can.
- The gates above are the qualification of version 1; no separate long-run (soak) result is part of them.
- The quality figures are one run per choice on one node; a later release is held to the floors in section 6, not to a fixed target. IFEval scored at its floor.
- Version 1 was qualified for engine commit `5dc1d10c4cee` and its release binary; a different engine build is not covered by this sheet.
- The readiness deadline is 600 s; the measured boots are in section 6.
- Host packages: `dependencies.lock.json` sets `host_policy: known-working`. For the NVIDIA driver packages `libnvidia-compute-580` and `nvidia-utils-580` it records a tested floor of 580.142 (`min_driver`) and a highest qualified build of 580.178.04 (`max_driver`); this runtime's qualification ran on 580.178.04. Any 580-branch build from 580.142 is accepted; a build after 580.178.04 prints `DRIVER_NOT_YET_QUALIFIED` and continues, and is not covered by this release's qualification evidence. Another driver branch, or a build below 580.142, is refused (the bundle's `docs/SETUP.md`). See "Known issues" in the [v0.1.4 release notes](../../releases/v0.1.4/NOTES.md).

## 8. Where to look next

- The release's `KNOWN_ISSUES.md`: `runtimes/qwen4/qwen4-35b-a3b/v1/KNOWN_ISSUES.md` (it predates the qualification and does not list the budget-cut IFEval row; see section 5)
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
- Reporting a problem: user guide section 11
