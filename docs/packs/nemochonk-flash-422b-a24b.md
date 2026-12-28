# Pack sheet: `nemochonk-flash-422b-a24b-tp2-sage-rexl3-2.72`

Checked against version `v1` in the build of `main` that [`updates/main.json`](../../updates/main.json) names (engine commit `83d41aa9f8ba`). It is in no release yet; `rexl3-update.sh install main` installs it.

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `nemochonk-flash-422b-a24b-tp2-sage-rexl3-2.72` | `profile.json` |
| Versions | `v1` (build of `main`) | `updates/main.json` |
| What it serves | NemoChonk-Flash-422B-A24B-Preview (engine family `nemochonk`) on two GB10s, EXL3 2.72 bits per weight, quantized from `mistralai/NemoChonk-Flash-422B-A24B-Preview` | `model.lock.json`, `KNOWN_ISSUES.md` |
| Model repository and revision | `r0b0tlab/NemoChonk-Flash-422B-A24B-Preview-EXL3-2.72bpw-SAGE-REXL3` at `2b8d64b10c12ebd4ee12f74a7cd5973d947bc365` | `model.lock.json` |
| Draft or second model | none; it drafts with the pack's own MTP block | `profile.json` |
| Model licence | **Mistral 5 Ecosystem Open-Weight License**, unchanged in the pack. A business that offers the model as a service to others, or whose group revenue is above 1 billion USD in any 12 months, needs a commercial licence from Mistral. Read it before you serve the model to anyone else | `model.lock.json`, `KNOWN_ISSUES.md` |
| Download size | 26 files, 154,512,323,723 bytes (143.9 GiB), the whole pack on each node | `model.lock.json` |

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `nemochonk-flash-tp2-262k` (default) | two nodes | 262,144 tokens | 4 | 8976 | the leader's address | at most 900 s after model verification |
| `nemochonk-flash-tp2-1m` | two nodes | 1,048,576 tokens | 2 | 8976 | the leader's address | at most 900 s after model verification |

Source: `profile.json`. Both need two GB10s joined by a RoCE link, a copy of the pack on each, an API key file on the leader and a site file (user guide section 4.6).

The launcher does not download a two-node model. Run this on both nodes, and name the folder as `model_dir` in the site file:

```bash
hf download r0b0tlab/NemoChonk-Flash-422B-A24B-Preview-EXL3-2.72bpw-SAGE-REXL3 \
  --revision 2b8d64b10c12ebd4ee12f74a7cd5973d947bc365 --local-dir ~/models/nemochonk-flash
```

The `--revision` matters: the launcher checks every file against that revision, the model card included, and refuses another one.

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | On at effort `high` when a request names none; `low`, `high` or `max` |
| Tools | yes | `tool_choice` `auto` and `none` only; at most 64 tools |
| Images | 262K: yes; 1M: no | PNG and JPEG as `data:` URIs, up to four a request, also in tool results. One takes up to 3,080 tokens (1,540 x 1,540 pixels); a larger one is scaled down |
| Constrained JSON (`response_format`) | yes | `json_schema` |
| Prefix cache | yes | Automatic, in the pages of the KV pool that no request is using |
| Speculative decoding | yes | Automatic |
| Video, audio | no | Refused by the server |

Source: `profile.json` `capabilities`, `KNOWN_ISSUES.md`.

## 4. Sampling and output defaults

`temperature` 1.0, `top_p` 1.0, `min_p` 0.005 and no `top_k`, from the pack's `generation_config.json`. Without a `top_k` the server chooses among 56 candidates unless the request sends `"uncapped_top_k": true`.

## 5. Behaviour to expect

- The 1M choice reads a first prompt of a million tokens in about 22 minutes, and two at once in about 45. The next turn of either conversation starts to answer in under a second.
- Send pictures of 256 pixels or more on a side. A plain square of 32 pixels was often called white.
- Exact look-ups in very long lists of near-identical lines go wrong often: about one in four at 253,000 tokens. Check such numbers another way.
- In tasks with many tool calls the model often asks before it acts.
- It is a preview model. A final version from Mistral would be a new pack.

## 6. Measured behaviour

Two GB10s over a RoCE link, engine commit `83d41aa9f8ba`, every default on.

| Quantity | 262K | 1M |
| --- | --- | --- |
| Generation speed, one stream (median of 5 replies of 256 tokens) | 34.7 tok/s | 34.7 tok/s |
| Prompt speed at 50 % and at 100 % of the window (whole cold request) | 970 and 938 tok/s | 877 and 778 tok/s |
| Lowest free memory during the full gate | 19.6 GiB | 16.3 GiB |
| Full gate, exact output and prefix cache at the whole window | PASS | PASS |
| Quality suite, 200 tasks, effort `high`, temperature 0 | 187 right: math 79 of 80, code 40 of 40, instruction following 39 of 40, hard reasoning 20 of 20 (an independent review without the model's name), tool use 9 of 20 | 187 right, the same per group |

## 7. Limits

- Two nodes only: the model does not fit in one.
- The 1M choice serves two conversations at a time and refuses images.
- No image benchmark has been run.

## 8. Where to look next

- `KNOWN_ISSUES.md` in the installed folder, `~/rexl3/current/nemochonk-flash-422b-a24b-tp2-sage-rexl3-2.72/`
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
