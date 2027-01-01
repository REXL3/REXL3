# Pack sheet: `qwen38-flash-next-sage-rexl3-3.67`

**Release v0.1.7 ships version `v8` of this model**, on the engine of every other model. It thinks by default, at effort `xhigh`. The [release notes](https://github.com/REXL3/REXL3/releases/tag/v0.1.7) list what changed; the rest of this sheet describes the version named next.

Checked against model version `v5` in release `v0.1.4` (source commit `5dc1d10c4cee`, engine release `engine-v0.1.4-5dc1d10c`, bundle asset `qwen38-flash-next-sage-rexl3-3.67-v5-bundle.tar.gz`, sealed approval sha256 `c063152035071cb4f5b1292256aecc10ee60f77af53c03672e74fe8fd443366c`). Version 5 serves a new pack: the 3.67 bpw SAGE-REXL3 quantization replaces the 3.05 bpw pack (`turboderp/Qwen3.8-Flash-Next-exl3`, runtime id `qwen38-flash-next-exl3-3.05`) that versions 2 to 4 serve. Those versions stay in the tree unchanged. Two choices are approved and part of the release: the default, `qwen38-flash-next-single-262k` (the DFlash2 draft, 16 slots), and `qwen38-flash-next-single-262k-mtp` (the pack's own MTP head, 2 slots).

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `qwen38-flash-next-sage-rexl3-3.67` (the entry and its default DFlash2 choice); the MTP choice carries its own runtime id, `qwen38-flash-next-mtp-sage-rexl3-3.67` | `profile.json`; `approval.json` (`profiles`) |
| Versions | `v2` (v0.1.0), `v3` (v0.1.1, v0.1.2), `v4` (v0.1.3), all on the 3.05 bpw pack; `v5` (latest, v0.1.4) on the 3.67 bpw pack | `runtimes/qwen3.8/qwen3.8-flash-next/LATEST`, `MODEL.json` |
| Release tag | version 5 ships in `v0.1.4` (there is no per-runtime tag) | `releases/v0.1.4/manifest.json` |
| Release assets (version 5) | `qwen38-flash-next-sage-rexl3-3.67-v5-approval.json`, `qwen38-flash-next-sage-rexl3-3.67-v5-bundle.tar.gz`. The qualification evidence archive `qwen38-flash-next-sage-rexl3-3.67-v5-evidence.tar.gz` is not a release asset: it is held on the development release, and the sealed approval pins its sha256 (`9b9fd78e…4d2a`) and every file in it | the release page; `approval.json` (`evidence_asset`) |
| What it serves | Qwen3.8-Flash-Next (`Qwen4ExpForConditionalGeneration`, engine family `qwen_flash_next`), EXL3 3.67 bits per weight, SAGE quantization of `Qwen/Qwen3.8-Flash-Next` at revision `812d96e1`. The default choice drafts with a separate DFlash2 draft pack; the other choice speculates with the pack's own MTP head | `MODEL.json`, `model.lock.json`, `KNOWN_ISSUES.md` |
| Model repository and revision | `r0b0tlab/Qwen3.8-Flash-Next-EXL3-3.67bpw-SAGE-REXL3` at `8bb1b4d966de862ef52c783e42b35a97c74b51eb` | `model.lock.json` |
| Draft or second model | the default choice uses the lock's `draft` role, `r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw` at `846786415744bf40a70f6c274d1ff3a7c1fe64ee` (a 4.00 bpw EXL3 quantization of `incoai/Qwen3.8-Flash-Next-DFlash2`). The MTP choice uses no draft; the launcher downloads the draft only for a choice whose arguments name `--draft` | `model.lock.json`, `profile.json`, `KNOWN_ISSUES.md` |
| Model licence | Qwen Community License 1.0 for the target pack (the source model's `LICENSE`, carried in the pack); Apache-2.0 for the draft pack (model card metadata of the pack repository) | `model.lock.json` |
| Download size | Default (DFlash2) choice: 20 target files and 3 draft files, 106.21 GiB in all (114,037,164,628 bytes). MTP choice: the 20 target files only, 105.72 GiB (113,518,563,225 bytes). Free space needed: the remaining bytes plus a 1 GiB reserve. Of the target's bytes, 48.28 GiB is the pack's 8-bit n-gram table | `model.lock.json`, the bundle's `README.md`, `KNOWN_ISSUES.md` |

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen38-flash-next-single-262k` (default) | single node | 262,144 tokens | 16 | 8899 | `127.0.0.1` | at most 600 s (`readiness_timeout_s`, a ceiling) after model verification |
| `qwen38-flash-next-single-262k-mtp` | single node | 262,144 tokens | 2 | 8899 | `127.0.0.1` | at most 600 s after model verification |

Source: `profile.json`; both choices are named in the sealed `approval.json`, each with its own receipt. Served model name `default` (`GET /v1/models` lists it; send it as `model`).

Arguments of the default choice: `--draft` (the lock's draft role), `--max-model-len 262144`, `--spec auto`, `--prefix-cache on`, `--no-vision`, `--served-model-name default`, `--slots 16`, `--queue-timeout 1500`, `--sampling-defaults config/sampling_defaults.json`. The MTP choice is the same line without `--draft`, with `--spec mtp` and `--slots 2`. Both set `REXL3_NGRAM_WARM=0`, so the 48.28 GiB n-gram table stays cold (file cache, not resident) and the memory goes to the KV pool and the prefix cache (`KNOWN_ISSUES.md`, "Why the runtime variables are set"). The prefix cache is sized by the engine (no `--prefix-cache-mib`).

Site file: optional. The default choice's site fields are `http_host` and `http_port` only, because it is served from the packs the launcher downloads; the MTP choice also takes `model_dir` (an existing local copy of the pack, verified read-only). There is no tensor-parallel or two-node profile.

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | Default when a request names no setting: **off** (the server's default; `GET /v1/models` reports `thinks: false`), although the pack's chat template would think. A request names `chat_template_kwargs.enable_thinking`, `chat_template_kwargs.reasoning_effort` (`low`, `medium`, `high`, `xhigh`) and/or `chat_template_kwargs.preserve_thinking`. No thinking-token budget is offered for this model (`budget.supported: false`) |
| Tools | yes | `tool_choice` `auto` and `none` only; at most 64 tools (65 tools are refused with HTTP 413 in the baseline runs) |
| Images | **no** | Refused with HTTP 400. Both choices run `--no-vision` and declare vision off, so images are off in this profile, and image input on this model is not qualified. The v0.1.5 engine builds this model's vision tower, but this pack carries no vision tensors, so there is no tower for it to load. Vision is declared off (receipt `vision_exception`). The sealed `KNOWN_ISSUES.md` ("Vision") says the tower is not built; that text predates the v0.1.5 engine |
| Constrained JSON (`response_format`) | yes | `json_object` and `json_schema` (`GET /v1/models` lists `text`, `json_object`, `json_schema`; capability `json_schema: true`). The qualification evidence of each choice holds one `json_schema` request |
| Sampling penalties and `logit_bias` | yes | `GET /v1/models` lists `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` under `sampling`, so the server applies them |
| Prefix cache | yes | Automatic; sized by the engine. `GET /v1/models` reports a shared KV pool of 262,144 tokens and a prefix-cache reach of 786,432 tokens on the default choice and 327,680 tokens on the MTP choice |
| Speculative decoding | yes | Automatic. Default choice: the DFlash2 draft (`--spec auto` with `--draft`); with a draft the MTP head is not loaded. Other choice: the pack's MTP head (`--spec mtp`) |
| Video, audio | no | Refused by the server |

Source: `profile.json` `capabilities`, `KNOWN_ISSUES.md`, the receipts `plain/qualification/summary.json` and `mtp/qualification/summary.json`, and the `GET /v1/models` records in the qualification evidence (`plain/qualification/evidence/`, `mtp/qualification/evidence/`). Everything not listed as supported is refused (user guide section 5.10).

## 4. Sampling and output defaults

Both choices start with `--sampling-defaults config/sampling_defaults.json`, which carries the model card's per-mode recommendations (quoted from `Qwen/Qwen3.8-Flash-Next` at revision `812d96e1`). `GET /v1/models` reports three sets, applied to any value a request does not set:

| Set | temperature | top_p | top_k | min_p | presence_penalty | frequency_penalty | repetition_penalty |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `thinking` | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 0.0 | 1.0 |
| `non_thinking` | 0.7 | 0.8 | 20 | 0.0 | 1.5 | 0.0 | 1.0 |
| `completions` | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 0.0 | 1.0 |

Source: the bundle's `config/sampling_defaults.json` (pinned by hash in `profile.json` `files`) and the `GET /v1/models` records in the qualification evidence. The `frequency_penalty` column and the `completions` set are the server's, not the card's.

Thinking counts against the output budget, so set `max_tokens` generously when you turn it on; the profile's own smoke request uses 2,048 for a one-word reply (`profile.json`). The quality runs sent `enable_thinking: true` with effort `xhigh`, a text budget of 65,536 tokens and 8,192 for the tool-calling suite, at temperature 0 (top_p 1) for the text suites and 0.001 for the tool-calling suite (`plain/q200/summary.json`, `mtp/q200/summary.json`).

## 5. Behaviour to expect

- A request that names no reasoning setting does not think. This differs from the model card, which says the model thinks by default. To think, send `{"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "xhigh"}}` (the setting the qualification used).
- **Long greedy generations can run to the budget.** In the quality run (greedy, effort `xhigh`, 65,536-token text budget) three prompts (`humaneval-039`, `ifeval-000`, `ifeval-007`) ran to the budget without a usable answer and were counted incorrect, on both choices (`plain/q200/summary.json`, `mtp/q200/summary.json`, `budget_cut_rows`).
- **The MTP choice runs 2 slots, not 16.** For concurrent serving use the default DFlash2 choice at 16 slots. The sealed `KNOWN_ISSUES.md` says the MTP head drafts only while one sequence is decoding; that predates the engine build: on the v0.1.4 binary every request of a three-request concurrent check on the MTP choice reported drafted and accepted tokens (`mtp/gb10/runN/RESULT.json`, `spec.concurrency`), and the v0.1.4 release notes list batched MTP drafting for Flash-Next as an improvement.
- After a prefix-cache hit that ends inside a 256-token page (continuing an earlier chat turn is one such hit), the MTP choice can accept fewer drafted tokens, so decoding can be slower; the size has not been measured. Replies are not affected, and the default DFlash2 choice is not affected. To avoid it for one request, send `{"prefix_cache": false}` (`KNOWN_ISSUES.md`; issue #177).
- Both choices give the same tokens as serial decoding: the exactness gate found drafted equal to serial on both, including at the full window (section 6).
- The slots share one 262,144-token KV pool; the flags do not give 262,144 tokens per slot. Requests are admitted in order; a request that does not fit waits for the one ahead and is failed with HTTP 503 after 1,500 s in the queue (`--queue-timeout 1500`; `KNOWN_ISSUES.md`, "Shared KV pool, FIFO admission and the queue timeout"). A cold prompt of 260,189 tokens took 244 to 260 s to prefill in the speed runs (section 6).
- When the prefix cache is full, a further full-length entry evicts the least recently used one, and a follow-up on an evicted document is prefilled again in full. Output is identical, only latency changes (`KNOWN_ISSUES.md`, "Prefix pool capacity and eviction").
- On a few prompts that ask for parallel tool calls the model's two best choices are nearly tied, so a numeric change in prefill can turn two calls into one (`KNOWN_ISSUES.md`, "One deterministic near-tie behavior difference").
- Image input is refused; see section 3.
- **The sealed files predate the qualification.** `profile.json` still records `qualification.state: unverified`, and `KNOWN_ISSUES.md` is titled "frozen configuration, not qualification", says the entry "is not released yet", lists the gate run on this pack and the seal as open gaps, and gives earlier figures measured on the 3.05 bpw pack. The sealed approval names both choices, each with a receipt in which every gate passed on the v0.1.4 binary (section 6). Where they differ, the release evidence is the record of what was measured on this commit. `profile.json` `source.path` also still names the example file of the 3.05 bpw pack.
- **The bundle's `README.md` says `response_format` `json_object` and `json_schema` are rejected** ("only text format is implemented"). The `GET /v1/models` records of the qualification list both formats and `profile.json` declares `json_schema: true`. The README line is out of date for v0.1.4.

## 6. Measured behaviour

All figures are from version 5's qualification, recorded in the evidence archive `qwen38-flash-next-sage-rexl3-3.67-v5-evidence.tar.gz` (pinned by the sealed approval; not a release asset, see section 1): one GB10 node, engine `0.1.4` at commit `5dc1d10c4cee` (binary `rexl3-serve` sha256 `bdb996b35d452cac1fe5e51f90163bd67c67526389467e30e4b5c8a7a4033de2`), window 262,144, vision off, prefix cache on, NVIDIA driver packages at build 580.178.04 (`plain/doctor/doctor-cases.json`, `mtp/doctor/doctor-cases.json`). The receipts are `plain/qualification/summary.json` (default choice) and `mtp/qualification/summary.json` (MTP choice), the paths named by the sealed approval. Every gate of both receipts ran on the v0.1.4 binary; neither receipt records a carried gate or a superseded row (`superseded: []`).

Speed: the gate's speed stage on each choice, in 4 separate runs; the gate counts runs 2 to 4 (run 1 is in the archive and not counted). Decode is the median of 5 streamed replies of 256 tokens at short context; prompt speed is a whole cold request at 50% of the window (131,097 tokens) and at the full window (260,189 tokens). Floors pass at 95% of the value shown.

| Quantity | DFlash2 choice (default, 16 slots) | MTP choice (2 slots) | Recorded in |
| --- | --- | --- | --- |
| Generation speed, one stream | 59.8 tok/s (59.0 to 60.3); floor 55 | 60.2 tok/s (60.1 to 60.4); floor 55 | `<choice>/performance/performance-cases.json`, `<choice>/gb10/runN/RESULT.json` |
| Prompt speed at 50% window fill (131,097 tokens, cold) | 1,053 tok/s (1,052 to 1,124); floor 860 | 1,046 tok/s (1,043 to 1,049); floor 860 | same |
| Prompt speed at full window fill (260,189 tokens, cold) | 1,007 tok/s (1,007 to 1,065); floor 860 | 1,000 tok/s (997 to 1,002); floor 860 | same |
| Draft acceptance during the speed runs | 0.722 to 0.723 | 0.689 to 0.692 | `<choice>/gb10/runN/RESULT.json` (`spec.accept_rate`) |
| Lowest `MemAvailable` sampled during the speed runs | 15.31 to 15.90 GiB, no swap growth | 36.13 to 36.17 GiB, no swap growth | `<choice>/gb10/runN/RESULT.json` (`memory`) |
| Boot to ready | 15.2 s first boot, 14.6 s restart; stop 1.3 s | 13.6 s first boot, 14.4 s restart; stop 1.0 to 1.1 s | `<choice>/lifecycle/lifecycle-cases.json` |

`<choice>` is `plain` for the default DFlash2 choice and `mtp` for the MTP choice.

| Gate result (both choices) | Value | Recorded in |
| --- | --- | --- |
| Exactness | 69 of 69 cases pass on each choice: drafted output equal to serial output (28 cases, including the full window: 261,808 prompt tokens, 155 output tokens, drafted equal to serial and cached equal to cold), pinned replies (33), prefix cache (3), and chunked prefill (512-token chunks) equal to the default prefill (5 cases, at prompt lengths from 1,498 to 60,024 tokens) | `<choice>/exactness/exactness-cases.json`, `full-window.json`, `chunked.json` |
| Prefix cache | check passes on each choice (default: 83 checks, MTP: 84 checks; 0 failures, 25 cache hits counted on each) | `<choice>/exactness/prefix-cache.log` |
| Context | 8 of 8 needle cases pass at 130,048 and 261,120 prompt tokens on each choice | `<choice>/qualification/summary.json` |
| Release gates | all PASS on each choice: doctor 9/9, lifecycle 10/10, capability 5/5, boundary 5/5, vision 2/2 (the refusal, under the declared-off exception), context 8/8, exactness 69/69, prefix cache 1/1, performance 4/4, performance smoke 3/3, quality 5/5 | `plain/qualification/summary.json`, `mtp/qualification/summary.json` |

Quality (the Q200 suite at reasoning effort `xhigh`, text budget 65,536 tokens, tool-calling budget 8,192; temperature 0, and 0.001 for tool calling; two client workers on the same host as the server). Both choices gave the same scores; the total is 181 of 200 (90.5%) on each. These are this pack's regression baseline, not a claim of absolute quality:

| Suite | Correct (each choice) | Accuracy | Floor |
| --- | --- | --- | --- |
| gsm8k | 75 of 80 | 93.75% | 93.75% |
| humaneval | 39 of 40 (one prompt ran to the token budget and counts as incorrect) | 97.5% | 92.5% |
| ifeval | 37 of 40 (two prompts ran to the token budget and count as incorrect) | 92.5% | 80.0% |
| hard_reasoning | 20 of 20 (graded by an independent reviewer, as recorded in the evidence) | 100.0% | 85.0% |
| BFCL tool calling (20 hard cases) | 10 of 20 | 50.0% | 35.0% |

Recorded in `plain/q200/summary.json`, `mtp/q200/summary.json` and `<choice>/quality/quality-cases.json`. GSM8K scored exactly at its floor on both choices.

## 7. Limits of this release

- One GB10 node only; 16 slots (default) or 2 slots (MTP) sharing one 262,144-token window.
- No image input: both choices run with vision off, and image input is not qualified. The v0.1.5 engine builds this model's vision tower, but this pack carries no vision tensors. Serving images needs a pack that carries them and a qualification whose vision stage passes; neither is part of this release. The sealed `KNOWN_ISSUES.md` ("Vision") that says the tower is not built predates the v0.1.5 engine.
- Audio and video are refused (section 3).
- No thinking-token budget parameter for this model.
- Chunked prefill was compared with whole prefill up to 60,024 tokens; the full window (261,808 tokens) was checked for drafted equal to serial and cached equal to cold, not for chunked equal to whole.
- The default DFlash2 choice cannot use an existing local copy of the packs (`--site model_dir`); only the MTP choice can.
- The gates above are the qualification of version 5; no separate long-run (soak) result is part of them.
- The quality figures are one run per choice on one node; a later release is held to the floors in section 6, not to a fixed target. GSM8K scored at its floor.
- Version 5 was qualified for engine commit `5dc1d10c4cee` and its release binary; a different engine build is not covered by this sheet.
- The readiness deadline is 600 s; the measured boots are in section 6.
- Host packages: `dependencies.lock.json` sets `host_policy: known-working`, with a tested floor of 580.142 and a highest qualified build of 580.178.04 for the NVIDIA driver packages `libnvidia-compute-580` and `nvidia-utils-580`; this runtime's qualification ran on 580.178.04. Any 580-branch build from 580.142 is accepted; a build after 580.178.04 prints `DRIVER_NOT_YET_QUALIFIED` and continues, and is not covered by this release's qualification evidence. Another driver branch, or a build below 580.142, is refused (`KNOWN_ISSUES.md`). See "Known issues" in the [v0.1.4 release notes](../../releases/v0.1.4/NOTES.md).

## 8. Where to look next

- The release's `KNOWN_ISSUES.md`: `runtimes/qwen3.8/qwen3.8-flash-next/v5/KNOWN_ISSUES.md` (it predates the qualification; see section 5)
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
- Reporting a problem: user guide section 11
