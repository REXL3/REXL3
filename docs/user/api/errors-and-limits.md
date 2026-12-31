# Errors and limits

## Error shape

Every error is JSON in the OpenAI shape:

```json
{"error": {"message": "...", "type": "invalid_request_error", "code": 400, "param": "messages"}}
```

| Field | Meaning |
| --- | --- |
| `message` | What was wrong, in words. It names the field and, for a limit, the limit |
| `type` | The class of error (table below) |
| `code` | A machine-readable code where one is defined (`context_length_exceeded`, `invalid_api_key`, `model_not_found`, `request_timeout`, `request_deadline_too_short`); otherwise the HTTP status as a number |
| `param` | The request field the error is about, when there is one |

## Status codes

| Status | `type` | When | What to do |
| --- | --- | --- | --- |
| `400` | `invalid_request_error` | A refused or malformed field, or a prompt that does not fit (`code` `context_length_exceeded`) | Read `message`; remove the field or shorten the request |
| `401` | `invalid_request_error` | API key missing or wrong (`code` `invalid_api_key`) | Send `Authorization: Bearer <key>` |
| `403` | `invalid_request_error` | The request was addressed to a host name the server does not answer to | Use the server's address or `localhost` |
| `404` | `invalid_request_error` | Unknown route, or unknown model (`code` `model_not_found`) | Use a route on the API reference page and the id from `/v1/models` |
| `405` | `invalid_request_error` | Wrong method for a known route | Use the method in the `Allow` header |
| `408` | `request_timeout` | The request body stalled or arrived too slowly | Send the body at once, or ask the operator for a longer `--body-read-timeout` |
| `413` | `invalid_request_error` | A size limit: body, tools, messages, images, rendered prompt | Send less |
| `413` | `payload_too_large` | The images of one request need more memory than `--image-retained-bytes` allows | Send fewer or smaller images, or ask the operator for a higher limit |
| `415` | `invalid_request_error` | A `POST` without `Content-Type: application/json` | Add the header |
| `429` | `server_overloaded` | The request queue is full, or the tokenizer's memory is busy | Retry after the `Retry-After` header (seconds) |
| `500` | `server_error` | The engine failed this request | Retry once; if it repeats, report it with the server log |
| `503` | `service_unavailable` | The server is still loading (`Retry-After: 5`) or the engine has stopped | Wait for `/health/ready` to return 200 |
| `503` | `server_shutting_down` | The server is draining for a stop | Retry against the restarted server |
| `503` | `server_error` | `/v1/decisions` or the prompt log-probability readout, when the scoring engine has stopped | Wait for `/health/ready`; report a repeat with the server log |
| `503` | `server_overloaded` | The request waited too long for a slot (`Retry-After: 5`), or a stream could not keep up | Retry later, or send fewer requests at once |
| `504` | `request_timeout` | The request passed its end-to-end deadline | Shorten the request or ask for fewer tokens |

## Context length

The prompt, the thinking and the answer must together fit `max_model_len` from `/v1/models`. A prompt that cannot fit is
refused, not truncated:

```text
This model's maximum context length is <N> tokens. However, you requested <M> tokens in total.
```

When the memory plan holds fewer tokens than the configured window, the message adds that the KV cache the server
planned holds `<N>` tokens. A `max_tokens` larger than the room left is cut to that room; the reply then ends with
`finish_reason` `length` if it reaches it.

A request that can never fit the memory one sequence may use is refused with:

```text
this request needs <size> of KV cache and sequence state, but the server can give a single sequence at most <size>: shorten the prompt or lower max_tokens (the context window is <N> tokens)
```

## Request limits

Defaults of `rexl3-serve`. A profile may set other values; `./launch.sh print-command` shows the flags a profile runs
with.

| Limit | Default | Refusal |
| --- | --- | --- |
| Request body | 64 MiB (`--max-body-mib`) | `413` `the request body is too large (the limit is 64 MiB)` |
| JSON values in a body | 300,000 (`--max-json-nodes`) | `413` |
| JSON nesting depth | 128 (`--max-json-depth`) | `413` |
| Rendered prompt | 16 bytes per token of the window, at least 1 MiB (`--max-rendered-prompt-mib`) | `413` before tokenizing |
| Messages | 10,000 | `413` `messages is limited to 10000 entries` |
| Tools | 64, 1 MiB serialized | `413` |
| Stop strings | 16, each at most 1,024 bytes | `400` |
| Images | see the images page | |
| Field names | 256 bytes | `400` `request field name exceeds 256 bytes` |

## Queue and concurrency

A profile runs a fixed number of slots: requests processed at the same time. Further requests wait in a queue, first
come first served.

| Setting | Default | When it is reached |
| --- | --- | --- |
| Queue length | 64 (`--queue-depth`) | `429` `the request queue is full (<n> waiting); retry shortly`, `Retry-After: 2` |
| Wait for a slot | 300 s (`--queue-timeout`) | `503` `server_overloaded`, `Retry-After: 5` |

More slots do not make one reply faster: the GPU is shared, so each stream slows down as more run.

## Timeouts

Defaults of `rexl3-serve`, in seconds. A profile may set others.

| Timeout | Default | What it bounds |
| --- | --- | --- |
| `--request-timeout` | 1800 | One request from arrival to its last token. Past it: `504` `request_timeout`, or an error event at the end of a stream |
| `--queue-timeout` | 300 | Waiting for a slot |
| `--body-read-timeout` | 30 | Silence while the body arrives; after this long the body must also average at least 256 KiB/s. Past it: `408` |
| `--header-read-timeout` | 30 | The request line and headers on a new connection, and an idle keep-alive connection |
| `--write-stall` | 30 | A streaming client that reads nothing: its stream is cancelled |

A long prompt that cannot be prefilled within the time its deadline leaves is refused up front with `400`, `code`
`request_deadline_too_short`, and a message that gives the time needed and the time left.

With a window above 524,288 tokens, the request, queue and prefill timeouts left at their defaults become 14,400 s.
