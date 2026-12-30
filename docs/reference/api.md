# OpenAPI document

[openapi.json](openapi.json) describes the HTTP API of `rexl3-serve` as an OpenAPI 3.1 document. It is written for
programs: client generators, request validators, API explorers and test tools. The API reference pages explain the same
API in words; read those to learn the API, and use this file to give it to a tool.

The file describes the server built from the same commit. Its `info.version` is `same-commit` for that reason.

## What it covers

| Part | In the document |
| --- | --- |
| Routes | All 11 routes the server serves: 5 `POST`, 6 `GET` |
| Request bodies | Every field each `POST` route reads, with type, default, limits and allowed values |
| Replies | The JSON replies, and the server-sent event stream of chat and plain completions (`text/event-stream`) |
| Errors | The error object, and the status codes each route can answer |
| Headers | `X-Request-Id` (not on the `401` and `403` of the key and host checks), `Retry-After`, `WWW-Authenticate`, `Allow` and `X-Rexl3-Note` |
| Security | The bearer API key, and the health routes that never need it |

Routes:

```text
POST /v1/chat/completions
POST /v1/chat/completions/render
POST /v1/completions
POST /v1/decisions
POST /tokenize
GET /v1/models
GET /metrics
GET /health/live
GET /health/ready
GET /health
GET /v1/health
```

Print the same list from the file:

```bash
python3 -c 'import json; d = json.load(open("docs/reference/openapi.json"))
for p, item in d["paths"].items():
    for m in item: print(m.upper(), p)'
```

## How to read it

- **The API key.** The document names a bearer key on every route except the health routes. The server asks for it
  only when it was started with `--api-key-file`. Without a key file, send no `Authorization` header.
- **Unknown fields.** The chat and plain completion bodies have `"additionalProperties": false`: the server refuses
  any field it does not know, with `400` and `unsupported request field: <name>`. `/v1/decisions` refuses them too.
  `/tokenize` ignores them.
- **Null.** A field sent as `null` counts as absent.
- **One model.** `model` may be left out. `GET /v1/models` lists the one id the server answers to.
- **Model-dependent fields.** Thinking controls, image parts and `/v1/decisions` depend on the model and the profile.
  The document lists every field the server reads; `GET /v1/models` says which thinking fields your model takes.
- **Streams.** OpenAPI 3.1 has no schema for single events. Each `text/event-stream` reply has an
  `x-rexl3-events` entry that names the JSON shape of one `data:` event.

## Extensions

| Key | Where | Meaning |
| --- | --- | --- |
| `x-rexl3-refused-fields` | Chat and plain completion request bodies | Fields the server refuses by name, with `400` and `<field> is not supported ...` |
| `x-rexl3-events` | `text/event-stream` replies | The JSON shapes one event can have: a chunk, the error object, or the text `[DONE]` |

## Check the file

The file is valid JSON:

```bash
python3 -m json.tool docs/reference/openapi.json > /dev/null && echo JSON_OK
```

```text
JSON_OK
```

A check in the repository's tools compares the document with the server's code: every route, and every request field
by the name a client sends, in both directions. A change to the server's routes or request fields that leaves this file
behind fails that check.
