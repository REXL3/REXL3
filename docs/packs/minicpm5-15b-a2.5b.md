# Pack sheet: `minicpm5-15b-a2.5b-rexl3-sage-8.00`

Checked against version `v1` in the build of `main` that [`updates/main.json`](../../updates/main.json) names (engine commit `ca66b43810b2`). It is in no release yet; `rexl3-update.sh install main` installs it.

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `minicpm5-15b-a2.5b-rexl3-sage-8.00` | `profile.json` |
| Versions | `v1` (build of `main`) | `updates/main.json` |
| What it serves | MiniCPM5-15B-A2.5B (engine family `minicpm5_moe`), EXL3 8.00 bits per weight, quantized from `openbmb/MiniCPM5-15B-A2.5B` | `model.lock.json`, `KNOWN_ISSUES.md` |
| Model repository and revision | `r0b0tlab/MiniCPM5-15B-A2.5B-EXL3-8.00bpw-SAGE-REXL3` at `4aba1d130fc27b1b044cf7a5023226bb83f17fb3` | `model.lock.json` |
| Draft or second model | `r0b0tlab/MiniCPM5-15B-A2.5B-DSpark-EXL3-8.00bpw-SAGE-REXL3` at `b879f9de082941d0edca1d3ae52fbd5b2d9993cc` | `model.lock.json` |
| Model licence | Apache License 2.0, for the model, its draft and both packs | `model.lock.json`, `KNOWN_ISSUES.md` |
| Download size | 10 files, 15,368,114,184 bytes (14.3 GiB), and the draft's 4 files, 496,042,195 bytes (0.46 GiB) | `model.lock.json` |

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `minicpm5-single-262k` (default) | single node | 262,144 tokens | 4 | 8970 | `127.0.0.1` | at most 600 s after model verification |

Source: `profile.json`. Site file: optional (`http_host`, `http_port`). An existing local copy of the packs cannot be used: the launcher downloads both.

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | On when a request names no setting; `chat_template_kwargs.enable_thinking: false` turns it off |
| Tools | yes | `tool_choice` `auto`, `none`, `required` and a function by name; at most 64 tools |
| Images | no | The model has no vision; refused by the server |
| Constrained JSON (`response_format`) | yes | `json_object` and `json_schema` |
| Prefix cache | yes | Automatic, in the memory no running request uses: up to 256 prompts, 1,048,576 tokens in all |
| Speculative decoding | yes | Automatic, with the draft pack |
| Video, audio | no | Refused by the server |

Source: `profile.json` `capabilities`, `KNOWN_ISSUES.md`.

## 4. Sampling and output defaults

From the model card. Thinking on: `temperature` 1.0, `top_p` 0.95, `top_k` 56 (the card names none, so the widest the server applies is set). Thinking off: `temperature` 0.7, `top_p` 0.8, `top_k` 20 and `presence_penalty` 1.5. For code or structured text that must repeat itself, send `presence_penalty` 0.

## 5. Behaviour to expect

- In tasks of many tool calls the model often takes a wrong step. Check what an agent did with it.
- Turn thinking off for a plain look-up in a long text: with it on, the model may go through the text entry by entry.
- Do not send `temperature` 0 with thinking on: long thinking can run in circles.
- A first prompt that fills the window takes minutes to read: 216 s for 257,698 tokens. The next turn starts from the cache after 0.2 s. Give the client a timeout above 10 minutes, or stream the reply.
- Drafts help most in short conversations. From about 130,000 tokens on they make no difference.

## 6. Measured behaviour

One GB10, engine commit `ca66b43810b2`, every default on.

| Quantity | Value |
| --- | --- |
| Generation speed, one stream (median of 5 replies of 256 tokens) | 108 tok/s |
| Prompt speed at 50 % and at 100 % of the window (whole cold request) | 1,627 and 1,035 tok/s |
| Lowest free memory during the full gate | 63.7 GiB |
| Full gate, exact output and prefix cache at the whole window | PASS |
| Quality suite, 200 tasks, thinking on, temperature 0 | 178 right: math 78 of 80, code 38 of 40, instruction following 33 of 40, hard reasoning 20 of 20 (an independent review without the model's name), tool use 9 of 20 |

The timings in section 5 are from `KNOWN_ISSUES.md`, measured on an earlier build with the same model and kernel code.

## 7. Limits

- Text only.
- The model reads up to 524,288 tokens; this version serves 262,144.

## 8. Where to look next

- `KNOWN_ISSUES.md` in the installed folder, `~/rexl3/current/minicpm5-15b-a2.5b-rexl3-sage-8.00/`
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
