# Other endpoints

## POST /v1/completions

Plain text completion: the prompt is used as it is, with no chat template.

```bash
curl -s http://127.0.0.1:$PORT/v1/completions -H 'content-type: application/json' \
  -d '{"model": "<id>", "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}'
```

- `prompt` is a string, or a non-empty list of token ids (integers from 0 to 4294967295; a list holding one such list is
  also accepted). Anything else: `prompt must be a string or a token-id list`.
- The sampling, `stop`, `stream`, `seed`, `max_tokens` and `prefix_cache` fields work as on chat completions.
- Refused here, by name: `messages`, `tools`, `tool_choice`, `parallel_tool_calls` and `chat_template_kwargs`
  (`<field> is not supported by the plain completions endpoint`), `return_token_ids` (`return_token_ids is supported
  only by chat completions`), and every top-level reasoning field.
- The reply has `"object": "text_completion"` and the text in `choices[0].text`.

### Prompt log-probabilities

`"prompt_logprobs": k` (0 to 20) runs one pass over the prompt and returns, for each prompt token, its log-probability
and the `k` most likely tokens at that position. `top_logprobs: k` and `logprobs: k` ask for the same; `logprobs: true`
means 1. Nothing is generated, and the prefix cache is not used.

The values are the model's raw distribution, before any sampling setting. Position 0 has no earlier token, so its
entries are `null`. The result is in `prompt_logprobs` (one entry per position: `position`, `token_id`, `logprob`,
`top_ids`, `top_logprobs`) and in `choices[0].logprobs`.

Log-probabilities of generated tokens are not served. Not every model family serves the prompt readout; one that does
not answers `400`:

```text
prompt_logprobs (and logprobs/top_logprobs, which request it) is not supported by this model family
```

## POST /v1/chat/completions/render

Renders a chat request through the model's template and tokenizer, exactly as `/v1/chat/completions` would, and returns
the token ids. Nothing is generated.

```json
{"token_ids": [151644, 872, ...], "count": 25}
```

Use it to see how long a conversation is in tokens, or to check that two requests share a prefix.

## POST /tokenize

```bash
curl -s http://127.0.0.1:$PORT/tokenize -H 'content-type: application/json' -d '{"text": "hello world"}'
```

```json
{"tokens": [14990, 1879], "count": 2, "model": "<id>"}
```

The text is encoded as a prompt would be: special-token text is encoded as special tokens, and no beginning-of-text
token is added. `prompt` is accepted in place of `text`. `add_bos` is accepted and has no effect. The token ids above
are an illustration.

## POST /v1/decisions

Scores closed-answer labels (a choice among options, a score on a scale, yes or no) at the position after a prompt,
without generating text. Only some model families support it; the others answer `400` with `decisions scoring is not
supported by this model family` or `this model family does not support decisions scoring`. The request takes `input`,
`questions` and optional `temperature`, `chat_template_kwargs`, `prompt_format_version`, `return_prompt_token_ids` and
`model`; unknown fields are refused. The whole request is bounded by `--decision-timeout` (1800 s by default).

## GET /metrics

Prometheus text format. Names start with `rexl3_`. They cover requests and their outcomes (`rexl3_requests_total`,
`rexl3_http_requests_total`), the queue (`rexl3_queue_depth`), timing (`rexl3_request_ttft_seconds`,
`rexl3_request_e2e_seconds`, `rexl3_token_batch_itl_seconds`), tokens (`rexl3_prompt_tokens_total`,
`rexl3_completion_tokens_total`), the prefix cache (`rexl3_prefix_cache_*`), speculative decoding (`rexl3_spec_*`), the
KV pool, images, the boot, and on two nodes the tensor-parallel group (`rexl3_tp_*`). Each metric's `# HELP` line says
what it counts.

KV use: `rexl3_kv_cache_pages_total` and `rexl3_kv_cache_pages_free` count the declared KV pool in pages of 256 tokens,
and `rexl3_kv_cache_usage_ratio` (0 to 1) is the share of it that admitted requests reserve. They are the admission
view, not measured GPU memory, and are absent while no pool is declared. `rexl3_admission_kv_wait_total` counts the
admission passes that held the next queued request back for lack of KV memory; a request that waits through N passes
adds N. The [metrics reference](../../reference/metrics.md) lists every metric.

With an API key configured, `/metrics` needs the key.

## Health

| Route | Answer |
| --- | --- |
| `GET /health/live` | `200` `{"status": "ok"}` while the process is up |
| `GET /health/ready`, `GET /health`, `GET /v1/health` | `200` while the engine is up and ready. `503` with `status` `loading` while it starts, the engine state while it drains or after it failed, `wedged` when the engine stopped making progress, and `group_lost` when a two-node server lost its second node |

On a two-node server the leader's answer also has a `tensor_parallel` object with the state of the group. The health
routes never need the API key.
