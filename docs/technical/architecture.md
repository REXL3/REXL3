# Architecture

REXL3 is one Rust workspace that builds a server, a cluster launcher, a router and a quantizer. This page follows a
request through the server, then lists the crates and the seam that lets one engine serve many model families.

## A request's path

```text
client
  |  HTTP/1.1, JSON (OpenAI-compatible routes under /v1)
  v
rexl3-serve: HTTP surface ----- access checks (Host, optional API key), field policy, limits
  |                              chat template render, tokenizer, image preprocessing
  v
engine thread (one per process, owns the GPU context)
  |  FIFO queue -> admission (slots and memory, fail closed)
  |  prefix cache lookup: restore the longest saved state that matches the prompt
  |  prefill: the rest of the prompt, in chunks
  |  decode: each step verifies a window of drafted tokens; accepted tokens are emitted
  |  prefix cache save: snapshot states at cut points for later requests
  v
token stream -> reasoning split, tool-call parsing -> JSON reply or server-sent events
```

1. **Ingress.** The server listens on one address and port (`--host`, `--port`; loopback by default). Before any route,
   it checks the request's `Host` header and, when the server was started with `--api-key-file`, the
   `Authorization: Bearer` header. Health routes are exempt from the key.
2. **Parsing and policy.** Each request body is read as JSON and checked field by field. A field that would change the
   output and is not implemented is refused by name with HTTP 400, rather than ignored. Request size, tool count and
   timeouts are bounded.
3. **Render.** The model's own chat template renders the messages, tools and thinking controls into a prompt, which the
   model's tokenizer turns into tokens. `/v1/chat/completions/render` returns this prompt without generating.
4. **Images.** For a model with an image input, each image is decoded and preprocessed on the CPU, then encoded by the
   model's vision tower into features that take the place of the image's placeholder tokens.
5. **Queue and admission.** One engine thread owns the GPU. Requests wait in a first-in, first-out queue inside that
   thread and are admitted in arrival order when a slot and the memory for the whole request are free. Admission fails
   closed: a request that cannot fit is refused, never started and cut short. See the memory planning page.
6. **Prefix cache.** If an earlier prompt shares the beginning of this one, the engine restores the saved model state
   at the longest matching cut point and skips that part of the prefill. Hybrid models keep recurrent state that cannot
   be sliced per token, so a cache entry is a state snapshot plus references to cache pages.
7. **Prefill.** The rest of the prompt runs through the model in chunks (`--prefill-chunk`, default 4,096 tokens).
8. **Decode with speculation.** Each step feeds the last token and a window of drafted tokens. Every row is sampled with
   the keyed sampler at its absolute position, and drafts are accepted while they equal those samples, so the output is
   the same as decoding one token at a time. See the speculation and exactness page.
9. **Prefix save.** At cut points the engine snapshots the state so a later request can resume from it.
10. **Reply.** Generated text is split into `reasoning_content` and `content` at the model's thinking markers, and the
    model's tool-call syntax is parsed into OpenAI `tool_calls`. The reply is sent as one JSON object or as
    server-sent events.

The server's routes:

| Route | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | Chat completions, streaming or not |
| `POST /v1/completions` | Plain text completions |
| `POST /v1/chat/completions/render` | The exact prompt tokens a chat request would use |
| `POST /v1/decisions` | Scores a fixed set of choices |
| `POST /tokenize` | Tokenizes text with the model's tokenizer |
| `GET /v1/models` | The served model, its windows and its reasoning controls |
| `GET /health`, `/health/ready`, `/v1/health`, `/health/live` | Readiness and liveness |
| `GET /metrics` | Prometheus text metrics |

The API reference pages describe each route's fields.

## Binaries

| Binary | Crate | What it does |
| --- | --- | --- |
| `rexl3-serve` | `server` | Serves one model on one GPU, or one rank of a two-node group |
| `rexl3-cluster` | `cluster` | Reads one cluster file and starts, checks, supervises and stops the ranks of a tensor-parallel group |
| `rexl3-router` | `router` | A reverse proxy in front of several `rexl3-serve` backends: least outstanding requests, with prefix affinity |
| `rexl3-quant` | `quant` | Turns a checkpoint into an EXL3 pack; see the quantizer page |
| `exl3-inspect` | `exl3` | Reads an EXL3 pack's metadata |

The runtime launcher (`launch.sh` in each bundle) runs `rexl3-serve` or `rexl3-cluster` with a sealed profile; it is
not part of the Rust workspace.

## Crates

| Crate | Role |
| --- | --- |
| `server` | HTTP surface, request policy, chat templates, tokenizer, reasoning split, tool calls, the engine thread, metrics |
| `engine` | The step loop over a `Backend` trait, the exactness harness, the engine side of the prefix cache, boot phases, a CPU mock backend |
| `sched` | Memory admission (fail closed), paged cache blocks, the prefix index, the verify-row budget shared by all streams |
| `spec` | Speculation without a GPU: the acceptance rule, drafters' CPU parts, the arbiter that picks how far to draft |
| `sampling` | The keyed sampler: a token depends only on the seed, its absolute position and the candidate logits |
| `model` | The model families: configuration, pack loading, memory models, forward passes, drafters, vision encoders |
| `cuda` | CUDA runtime access and the engine's kernels |
| `exl3` | The EXL3 format: metadata scan, a bit-exact CPU decoder, a reference layer |
| `vision` | CPU image preprocessing for the vision towers |
| `cluster` | The cluster file, rank launch, supervision and operator tools |
| `router` | The multi-backend reverse proxy |
| `quant` | The quantizer |

`cuda` compiles its kernels with `nvcc` when it is present and builds a stub otherwise, so the CPU tests and the mock
backend run on machines without a GPU.

## The model-family seam

The engine core (`engine`, `sched`, `sampling`, `spec` and the server) never names a model family. A family is one
implementation of the `ModelFamily` trait in `crates/model/src/families/`, listed once in the registry in
`crates/model/src/families/mod.rs`. A family:

- names the architectures it accepts (the checkpoint's `architectures[0]`, or its `model_type`);
- probes a pack: parses and validates the configuration, and returns its plan: the layer recipe, the memory model, the
  vision component if any, the chat format, the drafters it offers and the components it requires;
- builds the engine for that plan;
- says whether it can snapshot and restore prompt state for the prefix cache (off unless the family says so).

A layer is described as a mixer (for example grouped-query attention, a linear-attention recurrence, latent attention
with a sparse indexer, or a state-space block), a feed-forward part (dense or mixture-of-experts) and a residual kind.
The memory model of each family answers the same questions for the planner: bytes per token in the paged cache, bytes
of recurrent state per sequence, per-row history for a speculative window, scratch and reserves. A zero where a family
needs a value is a startup error.

An architecture that no family accepts is refused with a report of the closest family and the components it lacks.
`rexl3-serve --capabilities` prints, without loading a model, what each registered family can serve.

Adding a family is one module, one registry line and its own fixtures and tests; nothing in the scheduler, admission,
sampler, speculation logic or server changes. The model families page describes each family that ships.
