# Pack sheet: `dsv41-flash-1214-sage-2.84`

Checked against model version `v1` in release `v0.1.6` (source commit `9e66862c5ddf`, engine release `engine-v0.1.6-9e66862c`, bundle `dsv41-flash-1214-sage-2.84-v1-bundle.tar.gz` inside the unified release archive `rexl3-runtimes-v0.1.6.tar.gz`, sealed approval sha256 `d5d53ea5980df28b7cd9940c7dd50522eff1014f01254d565ed2b8180d499b96`).

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `dsv41-flash-1214-sage-2.84` | `profile.json` |
| Versions | `v1` (latest, v0.1.6) | `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1214-tp2/LATEST` |
| Release tag | version 1 ships in `v0.1.6` (there is no per-runtime tag) | `releases/v0.1.6/manifest.json` |
| Release assets (version 1) | One archive for every runtime of the release, `rexl3-runtimes-v0.1.6.tar.gz`; version 1's sealed approval and its bundle `dsv41-flash-1214-sage-2.84-v1-bundle.tar.gz` are members of it. The qualification evidence archive `dsv41-flash-1214-sage-2.84-v1-evidence.tar.gz` is held on the development release (`engine-v0.1.6-9e66862c`), and the sealed approval pins its sha256 (`a25eda14…`) and every file in it | `releases/v0.1.6/manifest.json`, `approval.json` |
| What it serves | DeepSeek-V4.1-Flash-1214-TP2 (`DeepseekV41ForCausalLM`, engine family `deepseek_v41`), EXL3 2.84 bits per weight quantized with SAGE (two nodes, tensor parallel (2 ranks)). SAGE is our own mixed-precision quantization method for EXL3. The method is not published. | `MODEL.json`, `model.lock.json` |
| Model repository and revision | `vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-2.84bpw` at `a75f74da3903ce55c50e5c3a22592492a5dc86b2` | `model.lock.json` |
| Draft or second model | none (speculative decoding uses the pack's own MTP layer) | `model.lock.json` |
| Model licence | see the upstream model card and the LICENSE in the pack | `model.lock.json` |
| Download size | 34 files, 411,328,707,558 bytes (383.1 GiB) | `model.lock.json` |

Requires two GB10 nodes connected by RoCE, pre-staged locked packs on both ranks, and an API key file on the leader.

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Ready within |
| --- | --- | --- | --- | --- | --- |
| `dsv41-1214-2.84-tp2-1m` (default) | two nodes, tensor parallel (2 ranks) | 1,048,576 tokens | 1 | 8940 | at most 900 s after model verification |

Source: `profile.json`. Served model name `DeepSeek-V4.1-Flash-1214-TP2`. Profile arguments: . Environment: `NCCL_IB_HCA==@HCA@`, `NCCL_MAX_NCHANNELS=4`, `NCCL_SOCKET_IFNAME=@FABRIC_INTERFACE@`, `REXL3_DSV41_KV=q4`, `REXL3_DSV41_MOE_TOPP=1.0`, `REXL3_DSV41_PREFIX_DISK_GIB=32`, `REXL3_DSV41_SPEC_LEARN=1`.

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

Measured on NVIDIA DGX Spark (GB10) with canonical `v0.1.6` engine build `9e66862c5ddf` (`cublas 13.1.1`, `sm_121`), recorded in `dsv41-flash-1214-sage-2.84-v1-evidence.tar.gz` (`qualification/summary.json`, all 10 gates `PASS`):

| Quantity | Value |
| --- | --- |
| Baseline decode speed | 43.75 tok/s |
| Prompt speed at 50% window fill | 2,680.8 tok/s |
| Prompt speed at 100% window fill | 2,339.4 tok/s |
| Minimum observed `MemAvailable` | 5,555 MiB rank 1 / 5,915 MiB rank 0 (0 mem_guard trips) |
| Exactness gate | 68 of 68 PASS (`gates.py exact` 24/24 drafted==serial; full-window exactness 4/4 bit-identical; chunked prefill 4/4; replies bit-identical) |
| Prefix cache gate | PASS (83 checks, 0 failures) |
| Doctor / Lifecycle / Capability / Boundary / Context / Vision | all PASS |

Quality: Carried unchanged-pack Q200 rows verified on this exact pack (`a75f74da`): quality receipt PASS 5/5 (min accuracy floor 80.0%, BFCL hard20 floor 50.0%).

## 7. Limits of this release

- Single slot (`--slots 1`); image, video, and audio inputs are refused.
- Q200 quality was measured with reasoning effort off only.
- Qualified for engine commit `9e66862c5ddf` and `libcublas` 13.1.1 (`sm_121`); other builds are not covered by this sheet.

## 8. Where to look next

- `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1214-tp2/v1/KNOWN_ISSUES.md`
- [v0.1.6 release notes](../../releases/v0.1.6/NOTES.md)
- [USER_GUIDE](../USER_GUIDE.md)
