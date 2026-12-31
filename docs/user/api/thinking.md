# Thinking and effort

Models that reason return their thinking separately from the answer:

- `message.reasoning_content` holds the thinking (also as `message.reasoning`);
- `message.content` holds the answer;
- in a stream, `delta.reasoning_content` and `delta.content`.

Thinking tokens count against `max_tokens` and against the window. `usage.completion_tokens_details.reasoning_tokens`
says how many completion tokens went to thinking.

## Controls

Each model's chat template decides which thinking controls exist. The server checks the template at start-up and offers
only the controls it reads. Two are common:

```json
{"chat_template_kwargs": {"enable_thinking": false}}
{"chat_template_kwargs": {"reasoning_effort": "low"}}
```

- `enable_thinking` (boolean) turns thinking on or off.
- `reasoning_effort` (a level name) sets how much the model thinks. Level names differ per model. A number is refused.

Some models also take `reasoning_effort` (and `max_reasoning_tokens`, a thinking budget) as top-level fields. A model
that does not offer a top-level field refuses it by name and lists what it takes:

```text
reasoning_effort is not supported by this server; this model takes: <fields>
```

Setting the effort inside `chat_template_kwargs` works on every model that has an effort control, so prefer it.

Other refusals, quoted:

| Request | Message |
| --- | --- |
| A `chat_template_kwargs` key the template does not read | `unsupported chat_template_kwargs.<key>; this model's template takes: <names>` |
| A level name the model does not have | `<field> must be one of <levels>` |
| Two aliases with different values | `<field> is <value> but <other field> is <value>; give one` |

## What GET /v1/models says

`data[0].reasoning` describes the running model:

| Field | Meaning |
| --- | --- |
| `reasons` | Whether the model thinks at all |
| `controls` | The `chat_template_kwargs` controls, with their types. The switch has `"role": "switch"` and `closes_block`: whether turning it off really stops thinking |
| `levels` | The effort levels, each with `thinks` (whether that level thinks) and the template variables it sets |
| `default` | What a request that names no thinking setting gets: `template_thinks` (the template's own default), `server` (the server's policy: `off`, `template` or `effort`), `thinks` (the result), and `effort` when the profile sets a default level |
| `budget` | Whether a thinking budget is supported |
| `request_fields` | Every field a request may use for thinking |

Read `default.thinks` to know whether a plain request thinks on your server.

## Default per model

What a request that names neither `enable_thinking` nor an effort gets, per released profile. The profile flags are read
from each runtime's `profile.json`; the behaviour is from each runtime's `KNOWN_ISSUES.md`. `/v1/models` on your server
is the authority.

| Model | Profile flags | A request that names nothing | Effort levels |
| --- | --- | --- | --- |
| Qwen3.8-27B | `--default-reasoning-effort low` | Thinks, at effort `low`. `enable_thinking: true` alone also gets `low` | From `/v1/models` |
| Qwen3.8-Flash-Next | `--default-reasoning-effort xhigh` | Thinks, at effort `xhigh`. To turn thinking off, send `{"enable_thinking": false}` in `chat_template_kwargs`. Before v0.1.7 it did not think | `low`, `medium`, `xhigh`, in `chat_template_kwargs` only |
| Qwen4-35B-A3B | `--default-reasoning-effort high` | Thinks, at effort `high`. To turn thinking off, send effort `off`, or `{"enable_thinking": false}` in `chat_template_kwargs` | `low`, `high`, `xhigh`; `off` turns thinking off. Top-level or in `chat_template_kwargs` |
| CYBER-FROST-3.8 | `--default-thinking template --default-reasoning-effort low` | Thinks (the template's default), at effort `low` | From `/v1/models` |
| GLM-5.3-Flash (one and two nodes) | none | Always thinks. `enable_thinking: false` has no effect, and the reply says so in `X-Rexl3-Note`. Lower the thinking with `chat_template_kwargs: {"reasoning_effort": "low"}`. The top-level `reasoning_effort` field is refused | `low`, `medium`, `high`, `xhigh`, in `chat_template_kwargs` only. The template has Low, High and Max: `medium` and `xhigh` give Max, and so does naming none |
| RED-SNOW-5.3-Flash (one and two nodes) | none | Does not think. On two nodes, send `enable_thinking: true` for tool use (see the known issues) | none. `reasoning_effort` is accepted in `chat_template_kwargs` and has no effect; the reply says so in `X-Rexl3-Note` |
| Nemotron-3.5-Super-VL | `--default-reasoning-effort xhigh` | Thinks, at effort `xhigh`. To turn thinking off, send effort `none`, or `{"enable_thinking": false}` in `chat_template_kwargs`. Before v0.1.7 it did not think | `none`, `low`, `medium`, `high`, `xhigh`. Also takes top-level `reasoning_effort` and `max_reasoning_tokens` |
| MiniCPM-V-4.7 | none | Does not think. To think, send `{"enable_thinking": true}` in `chat_template_kwargs`. Its template has no effort level | none |
| MiniCPM5-15B-A2.5B | `--default-thinking template` | Thinks (the template's default). To turn thinking off, send effort `off`, or `{"enable_thinking": false}` in `chat_template_kwargs` | `on`, `off`. Also takes `max_reasoning_tokens` |
| Ling-3.1-Flash-1019 | `--default-reasoning-effort on` | Thinks. With thinking turned off, this model writes reasoning text and a stray `</think>` into the answer (a known issue), so leave it on | From `/v1/models` |
| NemoChonk-Nano and NemoChonk-Flash | `--default-reasoning-effort high` | Always thinks, at effort `high`. There is no switch to turn thinking off | `low`, `high`, `max`. Top-level or in `chat_template_kwargs` |
| Inkling-2-Mini | none | Always thinks, at effort `high` (the template's default). Its lowest effort, `none`, can still think, and `enable_thinking: false` has no effect | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. Top-level or in `chat_template_kwargs` |
| LFM3-1.7B and LFM3-VL-2B | `--default-reasoning-effort on` | Thinks. To turn thinking off, send effort `off`, or `{"enable_thinking": false}` in `chat_template_kwargs` | `on`, `off`. Also takes `max_reasoning_tokens` |
| DeepSeek-V4.1-Flash (1017, 1214 and 1214-DEFUSED, one and two nodes) | none | Does not think. With thinking on and no effort, the effort is upstream's `high` | `none` and `off` turn thinking off; `minimal`, `low`, `medium`, `high`, `max`, `xhigh` turn it on. Top-level or in `chat_template_kwargs` |

"From `/v1/models`" means the level names were not established for this page from the code; read them from
`data[0].reasoning.levels` on your server.

## Turning thinking off when the template cannot

Some templates always open a thinking block. For those, `enable_thinking: false` is accepted, has no effect, and the
reply carries the header:

```text
X-Rexl3-Note: enable_thinking=false has no effect for this model: its chat template always opens a reasoning block
```

## Tips

- Always set `max_tokens`. A long thought plus a long answer must fit both `max_tokens` and the window.
- If `content` is empty and `finish_reason` is `length`, the model spent the budget thinking: raise `max_tokens` or
  lower the effort.
- When you send the conversation back for the next turn, keep the assistant's earlier messages as they were, including
  their tool calls. The template decides what to do with earlier thinking.
