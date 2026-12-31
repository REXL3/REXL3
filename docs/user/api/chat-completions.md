# Chat completions

`POST /v1/chat/completions` answers a conversation. This page lists every field the server reads, what it refuses, and
what the reply holds. Thinking, tools, images and the prefix cache have their own pages.

## A first request

```bash
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "<id from /v1/models>",
  "messages": [{"role": "user", "content": "In two sentences, what is a hash table?"}],
  "max_tokens": 512
}'
```

## Request fields

Unknown fields are refused with `400` and `unsupported request field: <name>`. A field sent as `null` counts as absent.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `model` | string | the served model | Must equal `id` from `/v1/models` (or a configured alias). Otherwise `404` `model_not_found` |
| `messages` | list | required | 1 to 10,000 messages. Roles `system`, `user`, `assistant`, `tool`. `content` is a string or a list of parts (`text`, and `image_url` on profiles that take images). An assistant message may have `content` null and `tool_calls` |
| `max_completion_tokens`, `max_tokens` | positive integer | 16,384, or what is left of the window if less | Both are checked; `max_completion_tokens` wins when both are sent. A value larger than the room left in the window is cut to that room |
| `temperature`, `top_p`, `min_p`, `top_k` | number | see "Sampling" | |
| `uncapped_top_k` | boolean | `false` | No `top_k` cutoff, exactly. See "Sampling" |
| `seed` | non-negative integer | none | See "Seeds and repeatable output" |
| `stop` | string or list of strings | none | At most 16 strings, each at most 1,024 bytes. Empty strings are dropped |
| `stream` | boolean | `false` | Server-sent events |
| `stream_options` | object | none | Only `include_usage` (boolean) |
| `tools`, `tool_choice`, `parallel_tool_calls` | | | See the tools page |
| `chat_template_kwargs` | object | `{}` | Passed to the model's chat template. The thinking controls go here; see the thinking page |
| `reasoning_effort` and other top-level reasoning fields | | | Only those the model offers; see the thinking page |
| `prefix_cache` | boolean | `true` | `false` skips the prefix cache for this request: nothing is looked up or stored |
| `draft` | boolean | `true` | `false` turns speculative decoding off for this request. The reply is the same; only speed changes |
| `skip_special_tokens` | boolean | `true` | |
| `return_token_ids` | boolean | `false` | Adds the generated token ids to the reply (`choices[0].token_ids`, or per stream chunk) |
| `response_format` | object | text | `{"type": "text"}`, `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {...}}`; see "Structured output" |
| `n` | integer | 1 | Only 1 |
| `presence_penalty`, `frequency_penalty` | number | 0 | -2 to 2, as in vLLM; counts generated tokens (thinking included). See "Sampling penalties" |
| `repetition_penalty` | number | 1 | Above 0, up to 2, as in vLLM; counts prompt and generated tokens |
| `logit_bias` | object | none | Token id strings to numbers from -100 to 100 |
| `logprobs`, `top_logprobs`, `prompt_logprobs` | | | `logprobs` accepts only `false`; `top_logprobs` and `prompt_logprobs` accept only `0` (`false` is refused with `<field> must be an integer from 0 to 20`); see "Refused fields" |
| `user`, `service_tier` | string | | Accepted and ignored |
| `metadata` | object | | Accepted and ignored |
| `store` | boolean | | Accepted and ignored |

Boolean fields must be JSON booleans: a string or a number is refused with `<field> must be a boolean`.

## Refused fields

These are refused with `400`. Most name the field in `error.param`; the refusals of `n`, of a penalty by a runtime that cannot apply it, of a `logit_bias` id outside the vocabulary, and audio or video parts set no `param`. The message is quoted.

| Field | Message |
| --- | --- |
| `n` above 1 | `n > 1 is not supported by this server` |
| `n` not 1 otherwise | `n must be 1 (this server answers one choice per request)` |
| a penalty out of range | `<field> must be from -2 to 2` (`repetition_penalty`: `must be above 0 and at most 2`; `logit_bias`: `must be from -100 to 100`) |
| a non-neutral penalty on a runtime without the full-row readback | `<field> is not supported by this runtime yet: ...` |
| `response_format` of another type, or a schema that cannot be compiled | `response_format type "..." is not supported; use text, json_object or json_schema`, or the schema's own problem |
| `tool_choice` `"required"` or a function, from Inkling-2 | `tool_choice required or a named function is not supported for this model's tool-call syntax` |
| `logprobs`, `top_logprobs`, `prompt_logprobs` above 0 | `logprobs/prompt_logprobs are served by /v1/completions (a teacher-forced prompt readout), not by chat completions` |
| `functions`, `function_call`, `echo`, `suffix`, `best_of`, `verbosity`, `audio`, `modalities`, `prediction`, `grammar`, `guided_json`, `guided_regex` | `<field> is not supported by this server` |
| `prompt` | `prompt is not supported by the chat endpoint; use messages` |
| An empty `messages` list | `messages must contain at least one message` |
| Audio or video content parts | ``messages[i].content[j]: `<type>` input is not supported by this server; send text and images only`` |

## Structured output

`response_format` `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {"name", "schema", "description"?,
"strict"?}}` makes the reply's content a JSON value the schema accepts. Every schema is enforced in full whatever
`strict` says, token by token in the engine, and every value is the model's own: each token is the one it picks among all
the tokens the schema allows. Speculative decoding and the prefix cache stay on, and the reply is the same with
`"draft": false` or `"prefix_cache": false`. A reply that starts in a reasoning block is free until the reasoning closes,
then constrained.

The server also tells the model about your schema, so you need not repeat it in your messages. It adds a line to the end
of the conversation: `Reply only with JSON that fits this schema: ` and the schema (with its `description`, when you send
one). The line counts as prompt tokens. NemoChonk gets the schema in its own prompt format instead. `json_object` adds
nothing, so say in your message which fields you want.

`max_tokens` can still cut the value short (`finish_reason` `length`). Structured output together with `tools` is refused
unless `tool_choice` is `"none"`. `GET /v1/models` lists the served types in `response_format`. Full rules:
`docs/REQUEST_CONTRACT.md`, "Strict fields".

## Sampling

If a request leaves a sampling field out, the server fills it in this order:

1. The profile's defaults for the reply's mode, from the model card (thinking on, or thinking off), where the profile has
   them. A Qwen4 or Qwen3.8 profile, for example, serves a thinking-off reply with `temperature` 0.7, `top_p` 0.80 and
   `presence_penalty` 1.5, as their cards recommend.
2. The model's `generation_config.json`.
3. The built-in values: `temperature` 1.0, `top_p` 0.95, `top_k` 20, `min_p` 0, and no penalty.

A value you send always wins, 0 included. Plain completions (`/v1/completions`) take no mode defaults. `GET /v1/models`
shows what applies in `sampling_defaults` (`thinking`, `non_thinking`, `completions`, and the card it comes from).

`top_k` must be `-1`, `0` or a positive integer. `0` and `-1` mean "no cutoff", which the server serves as 56
candidates; any value above 56 is served as 56. Other negative values are refused with 400 and `param` `top_k`. `top_p`
and `min_p` apply within those candidates. The cap exists because the engine samples each token from its 64 most likely
candidates; an exact larger cutoff would need the whole vocabulary row on every step.

`"uncapped_top_k": true` asks for no `top_k` cutoff, exactly: each token is sampled as if the whole vocabulary were the
candidates. Send it with `top_k` left out, `0` or `-1` (a positive `top_k` beside it is refused with 400 and `param`
`uncapped_top_k`). With `min_p` set, most tokens come from the 64 candidates and only rows whose `min_p` floor admits more
than 64 tokens read the whole row; with neither `min_p` nor `top_p`, every token reads the whole row, which is slower (see
`docs/REQUEST_CONTRACT.md`, "No top_k cutoff", for the measured cost). `top_p` is applied to the whole vocabulary only on
rows that read it; on the others it applies within the 56 candidates as without the field, and with `top_p` but no `min_p`
the field changes nothing. At `temperature` 0 it changes nothing. With `response_format` it is ignored for now. A runtime
that cannot read a whole row back refuses it; `/v1/models` lists `uncapped_top_k` in `sampling` where it is served.

For greedy, repeatable output send `"temperature": 0`.

### Sampling penalties

`presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` work as in vLLM. Presence and frequency
count the tokens of the reply, its thinking included (not a prefilled assistant message, which is part of the prompt);
the repetition penalty also counts the prompt. Negative presence or frequency, a repetition penalty below 1 and positive
biases (which raise tokens) are accepted; they read the model's whole logits row for every token, so they cost a little
speed. They also work together with `response_format`. Use the model card's values. `GET /v1/models` lists the penalty
fields in `sampling` when the runtime applies them. The reply is exactly the one a sampler over
the whole vocabulary would give, with or without speculative decoding. A runtime that cannot yet apply them exactly
refuses them with `400`, naming the field; values of 0, 0 and 1 are always accepted. Full rules:
`docs/REQUEST_CONTRACT.md`, "Sampling penalties".

## Seeds and repeatable output

Identical requests give identical replies, even at a non-zero temperature, unless they carry different seeds. With no
`seed`, the server derives the seed from the prompt (the conversation as rendered into tokens), so the same conversation
returns the same text every time. A `seed` you send is used as given (its low 63 bits). To get varied replies, send a
different integer `seed` with each request. To reproduce a reply, send its seed again.

Speculative decoding, the prefix cache and other requests running at the same time do not change a reply.

## The reply

```json
{
  "id": "...", "object": "chat.completion", "created": 1764460800, "model": "<id>",
  "system_fingerprint": "...",
  "choices": [{"index": 0, "finish_reason": "stop",
               "message": {"role": "assistant", "content": "...", "reasoning_content": "..."}}],
  "usage": {"prompt_tokens": 20, "completion_tokens": 85, "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 60},
            "spec": {"drafted": 120, "accepted": 70, "rounds": 30}},
  "prompt_tokens_count": 20
}
```

The numbers above are an illustration of the shape, not a measurement.

| Field | Meaning |
| --- | --- |
| `choices[0].message.content` | The answer. `null` when the reply is only tool calls |
| `choices[0].message.reasoning_content` | The thinking, when the model thought. The same text is also in `reasoning` |
| `choices[0].message.tool_calls` | The tool calls, if any. See the tools page |
| `choices[0].finish_reason` | `stop`: the model finished or hit a `stop` string. `length`: cut off by the token limit or the window, so the answer is incomplete. `tool_calls`: the reply ended after calling tools |
| `usage.prompt_tokens_details.cached_tokens` | Prompt tokens served from the prefix cache |
| `usage.completion_tokens_details.reasoning_tokens` | Completion tokens spent thinking |
| `usage.spec` | Speculative decoding counters: tokens drafted, drafted tokens accepted, and verify rounds. Zero when no drafting ran |
| `system_fingerprint` | The server build |

A thinking model can spend its whole budget thinking. If `content` is empty and `finish_reason` is `length`, raise
`max_tokens` or lower the reasoning effort.

### Response headers

| Header | When |
| --- | --- |
| `X-Request-Id` | On every response except a `401` or `403` from the API key or host check. Your own id, or one the server made |
| `X-Rexl3-Note` | When the server did something the request did not ask for and you should know, for example `enable_thinking: false` sent to a model that cannot turn thinking off |

`X-Rexl3-Backend` is not sent by `rexl3-serve`. It is set by the separate request router, which is not part of a
release bundle.

## Streaming

With `"stream": true` the reply is server-sent events. Each `data:` line holds one JSON chunk with `"object":
"chat.completion.chunk"`:

1. A first chunk with `delta: {"role": "assistant", "content": ""}`.
2. Chunks with `delta.reasoning_content` (also as `delta.reasoning`) for the thinking, `delta.content` for the answer,
   and `delta.tool_calls` for each complete tool call.
3. A chunk with an empty `delta` and the `finish_reason`.
4. With `stream_options.include_usage`, a chunk with empty `choices` and the `usage` object.
5. `data: [DONE]`.

While it has nothing to send, the server sends an SSE comment (`: keep-alive`) every 15 seconds.

A stream that fails part way ends with one error event, in the error shape below, and closes without `[DONE]`. Treat a
stream that ends without `[DONE]` as incomplete.

A streaming client that reads nothing for 30 seconds (the server's `--write-stall`) is cut off and its request is
cancelled.

## Errors

Errors use the shape and status codes on the errors and limits page. The ones a chat request meets most often:

| Status | When |
| --- | --- |
| `400` `context_length_exceeded` | The prompt does not fit the window. The message begins `This model's maximum context length is <N> tokens.` The request is not truncated |
| `400` | A refused or malformed field (above) |
| `429` | The queue is full. Retry after `Retry-After` |
| `503` | The server is loading, shutting down, or the request waited too long for a slot |
| `504` | The request passed its end-to-end deadline |
