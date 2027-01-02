# Speculation and exactness

REXL3 drafts tokens ahead and checks them in one step, which is speculative decoding. It also reuses saved prompt
state (the prefix cache) and reads long prompts in chunks. None of these may change a single output byte. This page
states the guarantee, describes the drafters, and lists how each part of the guarantee is checked.

## The guarantee

For one binary, one pack and one request (the same messages, sampling settings and seed), the reply is the same token
for token:

| Equality | Meaning |
| --- | --- |
| Drafted equals serial | With speculation on, the reply equals the reply decoded one token at a time with no drafter |
| Cached equals cold | A reply that resumes from a saved prefix equals the reply computed from the whole prompt |
| Chunked equals whole | A prompt read in chunks of any size gives the same reply as one read in a single piece |
| Batched equals alone | A request's reply does not depend on what other requests share its steps, or in what order |
| Two nodes equal one | A two-node profile gives the reply that a single node gives for the same pack (checked where both exist) |

Two requests can be compared with these switches, which change speed and never content:

- `"draft": false` serves the request on the serial path, with no drafter.
- `"prefix_cache": false` serves the request without the prefix cache.

## Why it holds

Two rules carry the guarantee.

**Every row is computed the same way in any window.** A kernel's output for one row is bit-identical whether the row
runs alone or inside any window, batch or order. Work splits depend on the weight's shape, never on the number of rows;
every sum runs in a fixed order; no reduction crosses rows or streams. Serial decoding runs through the same kernels,
so the serial path is the reference.

**A token depends only on its seed, its position and its logits.** The sampler draws each token as the arg-max of
`logit / T` plus noise taken from a hash of (seed, absolute position, token id), over a fixed, ordered candidate set.
A step feeds the last token and a window of drafted tokens; each row is sampled this way at its own position, and drafts
are accepted while they equal those samples. A draft can only be accepted when it is the token serial decoding would
have produced, so a drafter changes how many tokens a step commits, never which ones.

The prefix cache restores the exact state the whole prompt would have reached at the cut point, and chunked prefill
uses the same row-invariant kernels, so neither changes the logits.

## Drafters

| Drafter | What proposes the tokens | Families that offer it |
| --- | --- | --- |
| MTP head | The model's own multi-token-prediction (NextN) layers | Qwen3.8 Flash-Next, Qwen4, GLM-5.3, Nemotron-3.5, DeepSeek-V4.1, Ling-3.1, NemoChonk |
| DFlash2 draft pack | A separate small draft model, given with `--draft DIR` | Qwen3.8 dense, Qwen3.8 Flash-Next, Qwen4, GLM-5.3, LFM3, Inkling-2 |
| DSpark draft pack | A separate draft model with its own block forward and selector, given with `--draft DIR` (Inkling-2 carries its own in the pack) | MiniCPM-V-4.7, MiniCPM5, Inkling-2 |
| Copy | Continues the longest earlier occurrence of the context's last tokens; no model compute | Every family but Ling-3.1 |
| Draft trees | Several candidate continuations searched best-first and verified together, instead of one chain | Used with DFlash2; `--no-spec-tree` turns trees off. DeepSeek-V4.1 refuses them, because they were not exact there |

`--spec` chooses which drafters may run:

| `--spec` | Meaning |
| --- | --- |
| `auto` | Every drafter the family offers, chosen per round and per stream by an arbiter that estimates committed tokens per millisecond of model time, with periodic probing |
| `mtp` | The model's MTP head only, at a fixed depth |
| `copy` | The copy drafter only |
| `none` | No speculation: one serial row per sequence per step |

A family refuses a mode it does not offer, by name. The shipped profiles use:

| Profile | `--spec` | Draft pack |
| --- | --- | --- |
| `qwen38-single-262k` (Qwen3.8-27B) | `auto` | DFlash2 |
| `qwen38-flash-next-single-262k` | `auto` | DFlash2 |
| `qwen38-flash-next-single-262k-mtp` | `mtp` | none |
| `cyberfrost-3.8-single-262k` | `mtp` | none |
| `cyberfrost-3.8-dflash-single-262k` | `auto` | DFlash2 |
| `glm53-flash-single`, `glm53-flash-tp2-1m` | `auto` | none (NextN layer) |
| `glm53-flash-2.48-dflash-single` | `auto` | DFlash2 |
| `redsnow-single`, `redsnow-tp2-512k` | `auto` | none (NextN layer) |
| `nemotron35-super-vl-single-1m` | `auto` | none (MTP head) |
| `minicpmv47-single-262k` | `auto` | DSpark |
| Every DeepSeek-V4.1 profile (`dsv41-...`) | `auto` | none (NextN layers) |
| `ling31-single-262k` | `mtp` | none (NextN layer) |
| `qwen4-35b-a3b-single-262k` | `auto` | DFlash2 |
| `qwen4-35b-a3b-single-262k-mtp` | `mtp` | none |
| `inkling2-mini-single-262k`, `inkling2-mini-sm86-single-64k` | `auto` | none (DSpark sidecar in the pack) |
| `inkling2-mini-sm86-dflash-single-64k` | `auto` | DFlash2 |
| `lfm3-1.7b-single-262k`, `lfm3-vl-2b-single-128k` | `auto` | DFlash2 |
| `minicpm5-single-262k` | `auto` | DSpark |
| `nemochonk-nano-single-262k`, `nemochonk-flash-tp2-262k`, `nemochonk-flash-tp2-1m` | `auto` | none (MTP head) |

The models reference page has every profile's values, generated from the runtimes. When a reply used speculation,
`usage.spec` reports how many tokens were drafted and accepted.

## How it is checked

| Check | Where | What it proves |
| --- | --- | --- |
| Row invariance | `crates/engine/src/harness.rs`: `row_invariance` | Each row's output alone equals its output inside every window size, on the backend under test |
| Batched equals alone | `harness.rs`: `serial_batched_equals_solo` | Requests stepped together give the replies they give alone |
| Drafted equals serial | `harness.rs`: `drafted_equals_serial` | The engine with drafting gives the serial replies |
| Chunked equals whole | `harness.rs`: `chunked_prefill_equals_whole` | Prefill in chunks gives the same state as a whole prefill |
| Rollback equals replay | `harness.rs`: `rollback_equals_replay` | Undoing rejected drafts leaves the state a fresh replay would reach |
| Full-window exactness on a live server | `tools/check_full_window_exact.py` | At the profile's full window, one greedy request sent four ways (drafted or serial, cold or cached) returns the same token ids and `finish_reason`; the counters prove the drafted legs accepted drafts, the serial legs drafted none, and the cached legs were served from the cache |
| Prefix cache on a live server | `tools/check_prefix_cache.py` | Cached replies equal uncached ones, greedy and seeded, with speculation on and off, across prompt sizes; `cached_tokens` reports what the cache did |
| Chunked equals whole on a live server | `tools/check_chunked_eq_whole.py` | Servers of one binary at different `--prefill-chunk` sizes return the same replies |
| Per-PR GPU gate | `scripts/gates/gb10_baseline.py` | Boots the profile as declared; requires that speculation ran (drafted and accepted counters rose, also in a concurrent burst) and that the prefix cache engaged, with greedy output equal to the same request with `"prefix_cache": false` |
| Release exactness receipt | `tools/release_qualification/exactness_receipt.py` | Per case, the drafted reply equals the serial reply, speculation was proven by counters, and the same seeded request repeated gives the same reply |
| Two nodes | `scripts/gates/verdict_tpv.py` | A two-node run's drafted replies equal its serial replies, and its long-prompt reply digests equal the single-node run's |

The harness functions run on the CPU mock backend in CI and on the GPU backend in the GPU gate. Each new kernel comes
with a row-invariance test, a golden hash and a comparison with a reference implementation.

## What is not guaranteed

- **Across builds, packs or KV formats.** The guarantee is for one binary and one pack. Another quantization of the same
  model, another engine build, or another `--kv-dtype` can give other replies. The `system_fingerprint` field of a
  reply identifies the build and settings that produced it.
- **Across seeds.** With no `seed`, the server derives one from the conversation, so the same conversation gets the same
  reply. A different `seed` gives a different sample at a non-zero temperature.
- **Against other implementations.** Replies are compared with reference implementations numerically (similarity,
  likelihood, top-1 agreement), not byte for byte. Byte equality is a property of this engine's own paths.
- **Speed.** Drafting changes speed only. How much it helps depends on the model, the drafter and the text; no figure is
  given here. Measured speeds are in each release's notes, with their method.
