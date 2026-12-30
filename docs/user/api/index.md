# API reference

The server, `rexl3-serve`, speaks an OpenAI-compatible HTTP API. Point an OpenAI client at the base URL below and use
the model id from `GET /v1/models`.

## Base URL

| Profile | Base URL |
| --- | --- |
| Single node | `http://127.0.0.1:<port>/v1`. The server listens on loopback only |
| Two nodes | `http://<leader address>:<port>/v1`, the leader's address from your site file |

Take `<port>` from the launcher's `READY` line or from `./launch.sh print-command`. Each profile pins its own port.

There is no TLS. To reach a single-node server from another machine, use an SSH tunnel or your own reverse proxy.

## Routes

| Method | Path | Purpose | Page |
| --- | --- | --- | --- |
| `POST` | `/v1/chat/completions` | Chat replies, streamed or not, with thinking, tools and images | Chat completions |
| `POST` | `/v1/completions` | Plain text completion of a prompt, and prompt log-probabilities | Other endpoints |
| `POST` | `/v1/chat/completions/render` | The token ids a chat request renders to; generates nothing | Other endpoints |
| `POST` | `/tokenize` | The token ids of a text | Other endpoints |
| `POST` | `/v1/decisions` | Scores closed-answer labels; generates nothing. Some model families only | Other endpoints |
| `GET` | `/v1/models` | The model id, its windows and its reasoning controls | This page |
| `GET` | `/metrics` | Prometheus metrics | Other endpoints |
| `GET` | `/health/ready`, `/health`, `/v1/health` | Readiness: 200 when ready, 503 otherwise | Other endpoints |
| `GET` | `/health/live` | Liveness: 200 while the process is up | Other endpoints |

Any other path is `404` with the message `no such route: <METHOD> <path>`. A known path with the wrong method is `405`
with an `Allow` header. Every `POST` needs the header `Content-Type: application/json`; without it the answer is `415` with the message
``the request needs the header `Content-Type: application/json` ``.

Every response carries an `X-Request-Id` header, except a `401` or `403` from the API key or host check, which runs first. Send your own (1 to 64 letters, digits, `.`, `_` or `-`) to have it
echoed; otherwise the server makes one. The server's log line for the request carries the same id.

### The request log

The server writes one line to its log for every request, when the headers of the answer go out:
`rexl3 event=http ts=… method=POST route=/v1/chat/completions status=200 headers_ms=… id=…`.

Started with `--log-requests`, it also writes one line when a generation ends, whichever way it ends:

```text
rexl3 event=request ts=1798500000 id=job-7 end=stop prompt_tokens=1200 cached_tokens=1024 images=0 completion_tokens=96 reasoning_tokens=40 drafted=60 accepted=51 ttft_ms=310.0 total_ms=2500.4
```

| Field | Meaning |
| --- | --- |
| `id` | The request's `X-Request-Id` |
| `end` | The reply's `finish_reason` (`stop`, `length`, `tool_calls`), `client_left`, or the failure: `request_timeout`, `queue_timeout`, `backpressure`, `engine_error`, `engine_down`, `shutdown` |
| `prompt_tokens`, `cached_tokens` | The prompt's tokens, and how many of them the prefix cache supplied |
| `images` | Image spans in the prompt: one for each picture, and one for each group of frames of a video |
| `completion_tokens`, `reasoning_tokens` | The reply's tokens, and how many of them were reasoning |
| `drafted`, `accepted` | Tokens proposed by drafting, and how many of them were kept |
| `ttft_ms`, `total_ms` | From the request's arrival to its first tokens (`none` if there were none), and to its end |

Neither line holds any text of a request or a reply. A request refused before it reaches the engine has only its
`event=http` line. For a reply that did not end by itself (`client_left` or a timeout), `cached_tokens`, `drafted` and
`accepted` are 0: the engine reports them at the end. The option is off by default.

## Authentication

By default the server asks for no key. A single-node profile listens on loopback only.

With an API key configured (the site file's `api_key_file`, which the launcher passes to the server as
`--api-key-file`), every route except the health routes (`/health/live`, `/health`, `/health/ready`, `/v1/health`) needs:

```text
Authorization: Bearer <key>
```

OpenAI clients send this header when you give them the key. A request without the key, with a wrong key, with another
scheme, or with two `Authorization` headers is answered before its body is read:

```text
HTTP/1.1 401 Unauthorized
WWW-Authenticate: Bearer

{"error": {"message": "this server requires an API key: send `Authorization: Bearer <key>` with the key the server was started with",
           "type": "invalid_request_error", "code": "invalid_api_key"}}
```

`/metrics` and `/v1/models` need the key too. The key travels in clear text: it keeps other clients out, it does not
protect the traffic. The single-node and two-node setup pages say how to create the key file.

A server that listens on an address other than loopback refuses to start without a key, unless it was started with
`--allow-keyless-network-bind`.

## Host check

A server on loopback answers only to requests addressed to an IP address, `localhost`, the machine's own host name
(with or without `.local`), or a name given with `--allowed-host`. A request with no `Host` header is served. Any other
host is answered `403`, before the body is read:

```text
this server does not answer to the host `<host>`: use the server's address or `localhost`, or start the server with --allowed-host NAME for the name you use
```

This stops a web page in a browser on the same machine from reaching the server through a name it controls. A server on
another address applies the check only when `--allowed-host` was given.

## GET /v1/models

```bash
curl -s http://127.0.0.1:$PORT/v1/models
```

The list has one model. Its fields:

| Field | Meaning |
| --- | --- |
| `id` | The model id to send as `model` in requests |
| `max_model_len` | The window a request must fit in: prompt, thinking and answer together. The smaller of the configured window and what the memory plan holds for one request |
| `configured_max_model_len` | The window the profile asked for |
| `kv_pool_tokens` | The KV cache the server planned, in tokens |
| `prefix_cache_reach_tokens` | The longest prompt prefix the prefix cache can serve, or `null` when the family does not report it |
| `pack_validated`, `draft_validated`, `pack_warning` | How the model pack (and the draft pack, if any) was checked at start-up |
| `reasoning` | The model's thinking controls, effort levels and default. See the thinking page |

A request may leave `model` out; the server then uses its own model. Any other name than `id` (or an alias the operator
configured) is `404` with `"code": "model_not_found"` and the message `The requested model does not exist`.

## OpenAI compatibility

Compatible:

- `POST /v1/chat/completions` and `POST /v1/completions` request and response shapes, streaming as server-sent events
  ending in `data: [DONE]`, `stream_options.include_usage`, and the `usage` object with `prompt_tokens_details.cached_tokens`
  and `completion_tokens_details.reasoning_tokens`.
- `tools` with `tool_choice` `"auto"`, `"none"`, `"required"` or a named function (Inkling-2: the first two),
  `parallel_tool_calls`, and `tool_calls` in replies.
- Image input as base64 `data:` URIs in `image_url` content parts, on profiles that accept images.
- The error shape `{"error": {"message", "type", "code", "param"}}`, with `context_length_exceeded` and `invalid_api_key`
  codes.
- Bookkeeping fields `user`, `metadata`, `store` and `service_tier` are accepted and ignored.

Not compatible, and refused by name with `400` rather than ignored:

- `n` other than 1. Any non-neutral sampling penalty on a runtime that cannot apply it exactly yet (`GET /v1/models`
  lists the penalties in `sampling` where they are applied).
- Log-probabilities of generated tokens. `logprobs` on `/v1/completions` returns prompt log-probabilities instead.
- Legacy `functions` and `function_call`, `echo`, `suffix`, `best_of`, `verbosity`, `audio`, `modalities`,
  `prediction`, `grammar`, `guided_json`, `guided_regex`.
- Audio and video input. Remote image URLs are refused unless the operator turned them on.
- Any field the chat or completions endpoint does not know: `unsupported request field: <name>`. `/v1/decisions` answers `unknown field "<name>"`, and `/tokenize` ignores unknown fields.

There is one model per server, no fine-tuning, files, embeddings, batch or assistants endpoints, and no TLS.
