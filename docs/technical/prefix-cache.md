# Prefix cache

The prefix cache lets a request skip the prefill of tokens an earlier request already processed. This page explains
what the cache stores, when it stores it, how it chooses what to keep, how memory is planned for it, and why a cached
reply is byte-identical to an uncached one. The user view (`cached_tokens`, `"prefix_cache": false`) is on the API
reference's prefix cache page.

## The promise

A request whose prompt starts with tokens an earlier request already prefilled resumes after them. Its reply is
byte-identical to the reply the same request gets with the cache off: the same tokens, the same finish reason, the
same logits at the end of prefill. Drafted output still equals serial output. Only the speculation counters in
`usage.spec` may differ, because the drafter's own context can be restored in a slightly different grouping.

The cache is on in every released profile. It is kept in memory, except on Ling-3.1-Flash and on two
DeepSeek-V4.1-Flash-1214 profiles (1214-DEFUSED and two nodes), which keep its entries in a file on the local disk. It
starts empty at every boot in both cases.

## Prefill state only

The cache stores only state produced by prefill, never by decoding. Prefill and decode use different kernels, which
round differently, so a state taken after generated tokens is not the state an uncached request would have after
prefilling the same tokens.

For a chat this means: the next turn reuses the previous turn's prompt, and prefills the previous reply again, exactly
as an uncached server does.

## What an entry holds

A snapshot of everything a prompt leaves behind after `len` tokens, and nothing else:

- the attention cache pages for positions `0..len` (paged, 256 tokens a page);
- the recurrent state of each layer that has one (linear-attention or state-space layers), and its short convolution
  history;
- the drafter's own context, where the drafter keeps one.

Full pages are shared by reference between entries and live requests, with a reference count. The last partial page is
copied when a request resumes from it (copy on write), so no request writes a page another reader can see.

## Keys

The key is a chain hash over the token stream, seeded with a namespace. The namespace includes everything that makes
state non-interchangeable: the target and drafter pack fingerprints, cache data types and page size, the pinned prefill
algorithm, the cache format version, and the image preprocessing id. An entry from one namespace is never visible to
another.

A hit is never trusted on the hash alone: the entry keeps its exact tokens, and a lookup compares them.

## Where snapshots are taken (cut points)

A cut is a token count; the snapshot is the state after exactly that many tokens. Snapshots are taken during the
prefill, between two calls of the recurrent layers, so a cut costs a state copy, not an extra forward pass. The policy
takes few cuts, at the places a later request is likely to share:

1. **End cut:** a fixed margin before the end of the prompt. It serves the next turn of a conversation and a retried
   request. The margin covers the chat template rendering the end of a turn differently next time.
2. **Shared cut:** at the last 256-token block this prompt shares with an earlier prompt, discovered on the second
   time a block is seen. It serves traffic that shares a system prompt and differs after it. It is taken only when it
   saves enough beyond the hit the request already got.
3. **Progressive cuts** (optional, `REXL3_PREFIX_CHECKPOINT=N`, off by default): for very long prompts, a checkpoint
   every N tokens, keeping only the latest. A cancelled prefill keeps its checkpoints.

A gap rule skips a cut that would sit too close to one already held. The thresholds are per family (an interactive
policy for most released families; DeepSeek-V4.1 sets its own and takes no snapshot inside its sliding window).

## Lookup and restore

At the start of a prefill the engine looks up the longest entry that is a strict prefix of the prompt (at least one
token must remain, because the first sampled token needs the last row's logits). On a hit it attaches the entry's full
pages, copies the partial last page, copies the recurrent state back, and continues the prefill from `len` with any
chunk sizes.

Captures made during a prefill stay pending until the whole prompt is prefilled and the first token is sampled without
error. A request that fails or is cancelled releases them, so nothing it computed becomes visible (except checkpoints of
a cancelled prefill, when progressive cuts are on).

## Eviction

The default order is least recently used, with two refinements. When a saved state is needed, entries their own
conversation has passed (a later request resumed from them and stored a longer one) go first, so a long chat or tool
loop needs one or two saved states rather than one per request. Of these, the entry a chain starts from goes last: many chat templates drop a tool loop's
thinking at the next user message, and that prompt goes back there. When KV pages are what is short this does not apply:
a passed entry shares nearly all its pages with the newer one, so dropping it frees almost nothing.
An entry hit at least twice (a prefix several requests share, such as a system prompt) is evicted last while it stays in
use, and loses that protection after a period without hits. An entry being restored is never evicted. Evictions are counted by cause on `/metrics`.

`REXL3_PREFIX_EVICTION=size` selects a size-aware order instead: each entry earns credit for the prefill it saves per
page it holds, and a small insert cannot evict a much larger, more valuable entry. It decides only which entries exist,
never what a hit restores.

## Memory

The cache never makes the request pool smaller than admission promises.

- Admission charges each request its whole prompt plus `max_tokens`, as if nothing were shared. A hit can only make a
  request cheaper than it was charged.
- The cache's snapshot slots are allocated at boot, so the cache never allocates while serving.
- In a region of its own (`--prefix-cache on`), its pages are planned beside the request pool, not taken from it. How many entries and pages the cache gets comes
  from the profile's `--prefix-cache-mib` and the window: Qwen3.8, GLM-5.3 (and RED-SNOW), Flash-Next and Ling-3.1 plan
  for at least one entry that reaches the whole window when it fits, and report the reach at boot
  (`prefix_cache_reach_tokens` in `/v1/models`); MiniCPM-V-4.7, Nemotron-3.5 and DeepSeek-V4.1 use an earlier budget
  rule.
- **Pool-page mode** (`--prefix-cache pool`): the cache keeps its entries in the request pool's idle pages, so memory that
  running requests do not use remembers conversations. Before every prefill the free pages must cover every live request's claim; entries are
  evicted until they do. Qwen3.8, Flash-Next, Qwen4-MoE, Nemotron Omni, MiniCPM-V-4.7, NemoChonk, LFM3 and MiniCPM5 take it at any
  slot count, GLM-5.3 (and RED-SNOW) at one slot; other families refuse it by name. The profiles of Qwen3.8-27B,
  MiniCPM-V-4.7, CYBER-FROST 3.8, Qwen3.8-Flash-Next, Qwen4, LFM3, MiniCPM5, GLM-5.3-Flash and RED-SNOW use this mode.

## Two-node groups

Each rank holds its own share of every entry; rank 0 keeps the index and decides every hit. A snapshot, restore or
release is a local copy on each rank. Each rank reports a digest of the state it captured and, on restore, a digest of
the state it restored. Rank 0 uses a restore only when every rank restored exactly what it captured; anything else
becomes a cold prefill on every rank. A cache failure costs time, never the group. The cluster transport page explains
the lockstep this runs in.

## Why cached equals cold

The restored state equals the state a cold prefill has at `len`, bit for bit:

- attention cache rows do not depend on which other rows share a batch (row invariance);
- the recurrent state is a serial recurrence whose round trip through memory is exact;
- the convolution history and the drafter context are copies of raw rows;
- the rest of the prompt is prefilled on the same kernel path in any chunk sizes, because a row's bits do not depend on
  how the prompt was cut into chunks (chunked equals whole).

Each release checks cached against cold on every profile; the qualification page explains how.

## Known limits on main

| Profile | Limit |
| --- | --- |
| Qwen3.8-Flash-Next, default choice | After a hit that ends inside a 256-token page, the drafter can accept fewer tokens, so decoding can be slower. The output is unchanged |
| Ling-3.1-Flash-1019 | Entries are kept on disk and read back on a hit. The profile refuses a boot that plans no entries |
| DeepSeek-V4.1 | One slot. The 1214-DEFUSED and the two-node 1214 profiles keep entries in a file of 32 GiB and refuse a start with 20 GiB or less free on that disk. No snapshot inside the first sliding window of a prompt; a capture is skipped when free memory is below a floor |
| GLM-5.3-Flash, RED-SNOW | Pool-page mode, one slot |

Each runtime's `KNOWN_ISSUES.md` has the full list for its release.
