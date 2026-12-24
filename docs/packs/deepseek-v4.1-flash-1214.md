# Pack sheet: `dsv41-flash-1214-sage-1.55`

Checked against model version `v1` in release `v0.1.6` (source commit `9e66862c5ddf`, engine release `engine-v0.1.6-9e66862c`, bundle `dsv41-flash-1214-sage-1.55-v1-bundle.tar.gz` inside the unified release archive `rexl3-runtimes-v0.1.6.tar.gz`, sealed approval sha256 `c41a455c749de8243f61497e324901f70dec36a4c8f4cd9438ad06daf3a0fd0f`).

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `dsv41-flash-1214-sage-1.55` | `profile.json` |
| Versions | `v1` (latest, v0.1.6) | `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1214/LATEST` |
| Release tag | version 1 ships in `v0.1.6` (there is no per-runtime tag) | `releases/v0.1.6/manifest.json` |
| Release assets (version 1) | One archive for every runtime of the release, `rexl3-runtimes-v0.1.6.tar.gz`; version 1's sealed approval and its bundle `dsv41-flash-1214-sage-1.55-v1-bundle.tar.gz` are members of it. The qualification evidence archive `dsv41-flash-1214-sage-1.55-v1-evidence.tar.gz` is held on the development release (`engine-v0.1.6-9e66862c`), and the sealed approval pins its sha256 (`9fd47542…`) and every file in it | `releases/v0.1.6/manifest.json`, `approval.json` |
| What it serves | DeepSeek-V4.1-Flash-1214 (`DeepseekV41ForCausalLM`, engine family `deepseek_v41`), EXL3 1.55 bits per weight quantized with SAGE (single node). SAGE is our own mixed-precision quantization method for EXL3. The method is not published. | `MODEL.json`, `model.lock.json` |
| Model repository and revision | `vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw` at `943a30c66b391db14b70bf01efdeffde23d45a90` | `model.lock.json` |
| Draft or second model | none (speculative decoding uses the pack's own MTP layer) | `model.lock.json` |
| Model licence | see the upstream model card and the LICENSE in the pack | `model.lock.json` |
| Download size | 24 files, 320,273,886,694 bytes (298.3 GiB) | `model.lock.json` |

Single-node profile; for the two-node 1,048,576-token pack see [deepseek-v4.1-flash-1214-tp2](deepseek-v4.1-flash-1214-tp2.md).

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Ready within |
| --- | --- | --- | --- | --- | --- |
| `dsv41-1214-single-262k` (default) | single node | 262,144 tokens | 1 | 8940 | at most 900 s after model verification |

Source: `profile.json`. Served model name `DeepSeek-V4.1-Flash-1214`. Profile arguments: . Environment: `REXL3_DSV41_KV=q4`, `REXL3_DSV41_MOE_TOPP=1.0`, `REXL3_DSV41_SPEC_LEARN=1`.

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | Default off (`reasoning_effort`: `none`/`off` disables; `minimal`/`low`/`medium`/`high`/`max`/`xhigh` enables) |
| Tools | yes | `tool_choice` `auto` and `none`; up to 64 tools |
| Images | no | Refused cleanly (`--no-vision` declared in profile and recipe; see `KNOWN_ISSUES.md`) |
| Constrained JSON (`response_format`) | yes | `json_object` and `json_schema` |
| Sampling penalties and `logit_bias` | yes | `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias` |
| Prefix cache | yes | Automatic disk-backed prefix snapshots (`REXL3_DSV41_PREFIX_DISK_GIB=32`) |
| Speculative decoding | yes | Automatic MTP (`--spec auto`) |
| Video, audio | no | Refused by the server |

Source: `profile.json` and `KNOWN_ISSUES.md`.

## 4. Sampling and output defaults

Requests that omit `temperature`, `top_p`, or `top_k` receive the pack's `generation_config.json` defaults (`temperature` 1.0, `top_p` 0.95) and server fallback `top_k` 20, as reported by `GET /v1/models` under `sampling_defaults`.

## 5. Behaviour to expect

- Model files are SHA-256 verified against `model.lock.json` on start, and the model directory is read-only (`KNOWN_ISSUES.md`).
- Disk-backed prefix snapshots reserve up to 32 GiB on disk (`REXL3_DSV41_PREFIX_DISK_GIB=32`).
- Greedy decoding (`temperature: 0`) can occasionally loop until `max_tokens` on open-ended reasoning prompts; use default sampling for long reasoning.
- Image, video, and audio inputs are refused cleanly in this release.

## 6. Measured behaviour

Measured on NVIDIA DGX Spark (GB10) with canonical `v0.1.6` engine build `9e66862c5ddf` (`cublas 13.1.1`, `sm_121`), recorded in `dsv41-flash-1214-sage-1.55-v1-evidence.tar.gz` (`qualification/summary.json`, all 10 gates `PASS`):

| Quantity | Value |
| --- | --- |
| Baseline decode speed | 34.68 tok/s |
| Prompt speed at 50% window fill | 1,965.8 tok/s |
| Prompt speed at 100% window fill | 1,810.8 tok/s |
| Minimum observed `MemAvailable` | 919.2 MiB (0 mem_guard trips) |
| Exactness gate | 68 of 68 PASS (`gates.py exact` 24/24 drafted==serial; full-window exactness 4/4 bit-identical; chunked prefill 4/4; replies bit-identical) |
| Prefix cache gate | PASS (84 checks, 0 failures, 28 hits) |
| Doctor / Lifecycle / Capability / Boundary / Context / Vision | all PASS |

Quality: Carried unchanged-pack Q200 rows verified on this exact pack (`943a30c6`): gsm8k 100.0% (80/80), humaneval 97.5% (39/40), ifeval 82.5% (33/40), hard_reasoning 95.0% (19/20), BFCL hard20 65.0% (13/20).

## 7. Limits of this release

- Single slot (`--slots 1`); image, video, and audio inputs are refused.
- Q200 quality was measured with reasoning effort off only.
- Qualified for engine commit `9e66862c5ddf` and `libcublas` 13.1.1 (`sm_121`); other builds are not covered by this sheet.

## 8. Where to look next

- `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1214/v1/KNOWN_ISSUES.md`
- [v0.1.6 release notes](../../releases/v0.1.6/NOTES.md)
- [USER_GUIDE](../USER_GUIDE.md)
