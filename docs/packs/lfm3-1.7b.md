# Pack sheet: `lfm3-1.7b-sage-rexl3-8.00`

Checked against version `v1` in the build of `main` that [`updates/main.json`](../../updates/main.json) names (engine commit `83d41aa9f8ba`). It is in no release yet; `rexl3-update.sh install main` installs it.

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `lfm3-1.7b-sage-rexl3-8.00` | `profile.json` |
| Versions | `v1` (build of `main`) | `updates/main.json` |
| What it serves | LFM3-1.7B (engine family `lfm3`), EXL3 8.00 bits per weight, quantized from `LiquidAI/LFM3-1.7B` | `model.lock.json`, `KNOWN_ISSUES.md` |
| Model repository and revision | `vcruz305/LFM3-1.7B-SAGE-REXL3-8.00bpw` at `b8d527ce572bf227e8c1bb42e53ab8646a10d231` | `model.lock.json` |
| Draft or second model | `vcruz305/LFM3-1.7B-DFlash2-EXL3-4bpw-h3-bidir` at `c066c1e6ddfb7258aefaa5fac450c18d2186bb01` | `model.lock.json` |
| Model licence | **LFM Open License v1.0**, for the model and for both packs. It licenses commercial use only to a legal entity whose annual revenue is below 10 million USD. Read `LICENSE` in the pack before you use the model for work | `model.lock.json`, `KNOWN_ISSUES.md` |
| Download size | 8 files, 2,274,124,778 bytes (2.12 GiB), and the draft's 4 files, 383,378,811 bytes (0.36 GiB) | `model.lock.json` |

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `lfm3-1.7b-single-262k` (default) | single node | 262,144 tokens | 4 | 8966 | `127.0.0.1` | at most 300 s after model verification |

Source: `profile.json`. Site file: optional (`http_host`, `http_port`). An existing local copy of the packs cannot be used: the launcher downloads both.

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | On when a request names no setting; `chat_template_kwargs.enable_thinking: false` turns it off |
| Tools | yes | `tool_choice` `auto` and `none` only; at most 64 tools |
| Images | no | The model has no vision; refused by the server |
| Constrained JSON (`response_format`) | yes | `json_schema` |
| Prefix cache | yes | Automatic; it holds two prompts |
| Speculative decoding | yes | Automatic, with the draft pack |
| Video, audio | no | Refused by the server |

Source: `profile.json` `capabilities`, `KNOWN_ISSUES.md`.

## 4. Sampling and output defaults

`temperature` 0.1, `top_k` 50, `top_p` 0.95 and `repetition_penalty` 1.1, from the model card. `repetition_penalty` 1 in a request turns the penalty off.

## 5. Behaviour to expect

- A long text that repeats one passage thousands of times can trap the model: it goes on copying it and gives no answer. Take repeated passages out of a long prompt.
- Look-ups in a long text need thinking on and `max_tokens` 4,096 or more.
- Send `max_tokens`, with room for the reasoning: a reply that names none can run to the end of the window.
- A third conversation pushes the oldest out of the prefix cache. It is then read from the start again; its reply is the same.
- With thinking off, a reply can hold a stray `</think>`.

## 6. Measured behaviour

One GB10, engine commit `83d41aa9f8ba`, every default on.

| Quantity | Value |
| --- | --- |
| Generation speed, one stream (median of 5 replies of 256 tokens) | 428 tok/s |
| Prompt speed at 50 % and at 100 % of the window (whole cold request) | 5,049 and 4,204 tok/s |
| Lowest free memory during the full gate | 90.4 GiB |
| Full gate, exact output and prefix cache at the whole window | PASS |
| Quality suite, 200 tasks, thinking on, temperature 0 | 187 right: math 76 of 80, code 40 of 40, instruction following 39 of 40, hard reasoning 17 of 20 (an independent review without the model's name), tool use 15 of 20 |

## 7. Limits

- Text only.
- Quality with thinking off has not been measured.

## 8. Where to look next

- `KNOWN_ISSUES.md` in the installed folder, `~/rexl3/current/lfm3-1.7b-sage-rexl3-8.00/`
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
