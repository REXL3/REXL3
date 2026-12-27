# Pack sheet: `lfm3-vl-2b-sage-rexl3-8.00`

Checked against version `v1` in the build of `main` that [`updates/main.json`](../../updates/main.json) names (engine commit `83d41aa9f8ba`). It is in no release yet; `rexl3-update.sh install main` installs it.

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `lfm3-vl-2b-sage-rexl3-8.00` | `profile.json` |
| Versions | `v1` (build of `main`) | `updates/main.json` |
| What it serves | LFM3-VL-2B (engine family `lfm3`), EXL3 8.00 bits per weight, quantized from `LiquidAI/LFM3-VL-2B` | `model.lock.json`, `KNOWN_ISSUES.md` |
| Model repository and revision | `vcruz305/LFM3-VL-2B-SAGE-REXL3-8.00bpw` at `1c528f74795d94f059126e7396e22c4416e495c8` | `model.lock.json` |
| Draft or second model | `vcruz305/LFM3-VL-2B-DFlash2-EXL3-6bpw-h4-bidir` at `0ba10c5c806737c0c30fe610e2160749e93000fa` | `model.lock.json` |
| Model licence | **LFM Open License v1.0**, for the model and for both packs. It licenses commercial use only to a legal entity whose annual revenue is below 10 million USD. Read `LICENSE` in the pack before you use the model for work | `model.lock.json`, `KNOWN_ISSUES.md` |
| Download size | 8 files, 2,652,916,401 bytes (2.47 GiB), and the draft's 4 files, 481,682,876 bytes (0.45 GiB) | `model.lock.json` |

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `lfm3-vl-2b-single-128k` (default) | single node | 128,000 tokens | 4 | 8967 | `127.0.0.1` | at most 300 s after model verification |

Source: `profile.json`. Site file: optional (`http_host`, `http_port`). An existing local copy of the packs cannot be used: the launcher downloads both.

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | On when a request names no setting; `chat_template_kwargs.enable_thinking: false` turns it off |
| Tools | yes | `tool_choice` `auto` and `none` only; at most 64 tools |
| Images | yes | Up to four a request, at most 4,096 tokens each |
| Constrained JSON (`response_format`) | yes | `json_schema` |
| Prefix cache | yes | Automatic; it holds two prompts |
| Speculative decoding | yes | Automatic, with the draft pack |
| Video, audio | no | Refused by the server |

Source: `profile.json` `capabilities`, `KNOWN_ISSUES.md`.

## 4. Sampling and output defaults

`temperature` 0.1, `top_k` 50, `top_p` 1.0 and `repetition_penalty` 1.1, from the model card. `repetition_penalty` 1 in a request turns the penalty off.

## 5. Behaviour to expect

- Send `max_tokens`, with room for the reasoning: a reply that names none can run to the end of the window.
- A third conversation pushes the oldest out of the prefix cache. It is then read from the start again; its reply is the same.
- The model takes video, but this server refuses it. Send frames as images.

## 6. Measured behaviour

One GB10, engine commit `83d41aa9f8ba`, every default on.

| Quantity | Value |
| --- | --- |
| Generation speed, one stream (median of 5 replies of 256 tokens) | 446 tok/s |
| Prompt speed at 50 % and at 100 % of the window (whole cold request) | 9,149 and 7,880 tok/s |
| Lowest free memory during the full gate | 99.2 GiB |
| Full gate, exact output and prefix cache at the whole window | PASS |
| Quality suite, 200 text tasks, thinking on, temperature 0 | 161 right: math 72 of 80, code 35 of 40, instruction following 35 of 40, hard reasoning 11 of 20 (an independent review without the model's name), tool use 8 of 20 |

## 7. Limits

- The quality suite is text only; no image benchmark has been run.
- Quality with thinking off has not been measured.

## 8. Where to look next

- `KNOWN_ISSUES.md` in the installed folder, `~/rexl3/current/lfm3-vl-2b-sage-rexl3-8.00/`
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
