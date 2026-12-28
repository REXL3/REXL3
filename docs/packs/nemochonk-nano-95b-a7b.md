# Pack sheet: `nemochonk-nano-95b-a7b-sage-rexl3-5.06`

Checked against version `v1` in the build of `main` that [`updates/main.json`](../../updates/main.json) names (engine commit `83d41aa9f8ba`). It is in no release yet; `rexl3-update.sh install main` installs it.

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `nemochonk-nano-95b-a7b-sage-rexl3-5.06` | `profile.json` |
| Versions | `v1` (build of `main`) | `updates/main.json` |
| What it serves | NemoChonk-Nano-95B-A7B-Preview (engine family `nemochonk`), EXL3 5.06 bits per weight, quantized from `mistralai/NemoChonk-Nano-95B-A7B-Preview` | `model.lock.json`, `KNOWN_ISSUES.md` |
| Model repository and revision | `r0b0tlab/NemoChonk-Nano-95B-A7B-Preview-EXL3-5.06bpw-SAGE-REXL3` at `2d3d9a01dd697c5f75c14dea0ce492c852cd5aa4` | `model.lock.json` |
| Draft or second model | none; it drafts with the pack's own MTP head | `profile.json` |
| Model licence | **Mistral 5 Ecosystem Open-Weight License**, unchanged in the pack. A business that offers the model as a service to others, or whose group revenue is above 1 billion USD in any 12 months, needs a commercial licence from Mistral. Read it before you serve the model to anyone else | `model.lock.json`, `KNOWN_ISSUES.md` |
| Download size | 16 files, 67,218,666,311 bytes (62.6 GiB) | `model.lock.json` |

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `nemochonk-nano-single-262k` (default) | single node | 262,144 tokens | 8 | 8975 | `127.0.0.1` | at most 600 s after model verification |

Source: `profile.json`. Site file: optional (`http_host`, `http_port`, `model_dir`).

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | On at effort `high` when a request names none; `low`, `high` or `max` |
| Tools | yes | `tool_choice` `auto` and `none` only; at most 64 tools |
| Images | yes | PNG and JPEG as `data:` URIs, up to four a request, also in tool results. One takes up to 3,080 tokens (1,540 x 1,540 pixels); a larger one is scaled down |
| Constrained JSON (`response_format`) | yes | `json_schema` |
| Prefix cache | yes | Automatic |
| Speculative decoding | yes | Automatic |
| Video, audio | no | Refused by the server |

Source: `profile.json` `capabilities`, `KNOWN_ISSUES.md`.

## 4. Sampling and output defaults

`temperature` 1.0, `top_p` 1.0, `min_p` 0.005 and no `top_k`, from the pack's `generation_config.json`. Without a `top_k` the server chooses among 56 candidates unless the request sends `"uncapped_top_k": true`.

## 5. Behaviour to expect

- In tasks with many tool calls the model often asks before it acts, for example before an order or a booking. A system message that allows it to act helps a little.
- Send pictures of 256 pixels or more on a side: a smaller one is only a handful of tokens.
- A follow-up about a picture reads the picture again until at least 32 tokens followed it in an earlier prompt. The reply is the same.
- While the server reads a large picture, a running reply pauses for up to 0.5 s at a time.
- It is a preview model. A final version from Mistral would be a new pack.

## 6. Measured behaviour

One GB10, engine commit `83d41aa9f8ba`, every default on.

| Quantity | Value |
| --- | --- |
| Generation speed, one stream (median of 5 replies of 256 tokens) | 55.6 tok/s |
| Prompt speed at 50 % and at 100 % of the window (whole cold request) | 1,787 and 1,694 tok/s |
| Lowest free memory during the full gate | 33.1 GiB |
| Full gate, exact output and prefix cache at the whole window | PASS |
| Quality suite, 200 tasks, effort `high`, temperature 0 | 185 right: math 78 of 80, code 40 of 40, instruction following 39 of 40, hard reasoning 20 of 20 (an independent review without the model's name), tool use 8 of 20 |

## 7. Limits

- The model reads up to 1,048,576 tokens; this version serves 262,144.
- No image benchmark has been run.

## 8. Where to look next

- `KNOWN_ISSUES.md` in the installed folder, `~/rexl3/current/nemochonk-nano-95b-a7b-sage-rexl3-5.06/`
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
