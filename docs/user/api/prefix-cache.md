# Prefix cache

The server keeps the state of earlier prompts and reuses it when a new prompt begins with the same tokens. A follow-up
turn that repeats the earlier conversation skips the work for the shared part, so its first token comes sooner. The
cache is on in every released profile.

A reply is the same with or without the cache. Only speed changes.

## Seeing it work

`usage.prompt_tokens_details.cached_tokens` is the number of prompt tokens the cache supplied for this request. `0` means
no hit.

`GET /v1/models` reports `prefix_cache_reach_tokens`: the longest prefix the cache can serve, or `null` when the model
family does not report it.

## Getting hits

- Keep the start of the conversation byte-identical between turns: the same system message, the same earlier messages,
  the same tools in the same order, the same `chat_template_kwargs`.
- Send earlier assistant messages back as the server returned them.
- A cache entry is saved at points inside the prompt, not at its very end, so a repeat is served from slightly before the
  end. Very short prompts (128 tokens or fewer on the families that state it) are never cached.
- A change of thinking setting can change the rendered prompt, and then the turns do not share an entry.
- A JSON schema (`response_format`) stands at the end of the prompt, so a conversation keeps its entry when you add or
  change one. On NemoChonk it stands at the start: there another schema reads the prompt again.

## Turning it off for one request

```json
{"prefix_cache": false}
```

Nothing is looked up or stored for that request. Use it to compare, or to avoid a known slowdown (below).

## Limits per model

From each runtime's `KNOWN_ISSUES.md`:

| Model | Limit |
| --- | --- |
| GLM-5.3-Flash (one and two nodes), RED-SNOW-5.3-Flash (one node) | Entries live in the idle pages of the KV pool and share it with the running request. The pool is 524,288 tokens for GLM-5.3-Flash on one node, 294,912 for its 2.48 choice, 327,680 for RED-SNOW, and 2,097,152 for GLM-5.3-Flash on two nodes. A conversation goes on from one of its saved states: 18, 12 to 14, 14 to 16 and 185 of them, and fewer when a machine has less free memory. The entries used least recently are dropped first, and such a conversation starts from the beginning again |
| RED-SNOW-5.3-Flash, two nodes | Entries live in idle KV pages. A full-window prompt that differs from the cached one (or one sent with `"prefix_cache": false`) evicts the entry. A follow-up that shares the cached prefix keeps it |
| Qwen3.8-27B, MiniCPM-V-4.7, CYBER-FROST 3.8, Qwen3.8-Flash-Next | Entries live in the idle pages of a KV pool of 524,288 tokens and share it with the running requests. An entry is dropped when a running request needs its pages, or when newer conversations need its saved state (Qwen3.8-27B has 87 of them, MiniCPM-V-4.7 125, CYBER-FROST 3.8 41, Qwen3.8-Flash-Next 64, and the MTP choice of the last two 60) |
| Qwen4-35B-A3B | The same, with a pool of 786,432 tokens: three conversations of a full window, or four agents with 120,000 tokens each at once. It keeps 107 saved states, and the MTP choice 137 |
| MiniCPM5-15B-A2.5B | Entries live in the idle pages of a KV pool of 1,048,576 tokens and share it with the running requests; up to 256 prompts are kept. An entry is dropped when a running request needs its pages |
| Qwen3.8-Flash-Next | After a hit that ends inside a 256-token page, the default profile can accept fewer drafted tokens, so decoding can be slower. Continuing a chat turn is usually such a hit. Replies are not affected. The size of the slowdown is not measured. To avoid it for one request, send `"prefix_cache": false` |
| Ling-3.1-Flash-1019 | Entries are kept on disk, not in GPU memory. A hit restores the snapshot from disk |
| MiniCPM-V-4.7 | An exact repeat is served from the prompt's length less 64 tokens. A cut never falls inside an image |

Other profiles state no user-visible limit.
