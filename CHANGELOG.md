# Changelog

## [v0.1.7] - 2027-01-01

- **21 models on one new engine.** MiniCPM5-15B-A2.5B, two NemoChonk models and two LFM3 models are new since v0.1.6. Every model runs on
  the same server file, so a whole version takes about 0.5 GB.
- **Images on two more models.** Qwen4-35B-A3B and CYBER-FROST-3.8 read images now.
- **Tools and JSON.** `tool_choice` `required` and named functions are served, strict tools get arguments that fit their schema, and every
  value in a JSON reply is the model's own.
- **The quantizer is a download.** `rexl3-quant` turns a model from Hugging Face into an EXL3 pack that REXL3 serves on the same GB10.
- **One command updates everything:** `bash rexl3-update.sh install latest`.
- **Before you update:** Qwen3.8-Flash-Next and Nemotron-3.5-Super-VL think by default now. Raise a small `max_tokens`, or turn thinking off.


- The `community-cpu` check now runs a maintainer's pull request with the tests that pull request brings. It ran the older tests of `main` against the new code, so an engine update could not compile there and the check was red for reasons that said nothing about the change. Every other pull request still runs with the tests, fixtures and settings of `main` (#271).

- Added four models. NemoChonk-Nano-95B-A7B-Preview runs on one GB10 with 262,144 tokens and 8 requests at once.
  NemoChonk-Flash-422B-A24B-Preview runs on two GB10s with 262,144 tokens, or with 1,048,576 tokens and text only.
  LFM3-1.7B (262,144 tokens) and LFM3-VL-2B (128,000 tokens) run on one GB10 at more than 400 tokens a second for one
  request. Nano, Flash at 262,144 tokens and LFM3-VL-2B read images. Their licences limit commercial use: read them
  before you use a model for work (#269).
- Every model of v0.1.6 now runs on one engine build; 13 of the 16 were on the engine of v0.1.5 (#269).
- Qwen3.8-27B, Qwen3.8-Flash-Next, CYBER-FROST-3.8 and MiniCPM-V-4.7 keep the prompt cache in idle KV memory, and two
  requests that fill the window fit at once. Qwen3.8-27B remembers 87 conversations instead of 48, and MiniCPM-V-4.7 up to 125
  short ones, fewer than before. The server holds about 17 GiB less with MiniCPM-V-4.7, 12 GiB less with Qwen3.8-Flash-Next's
  default choice and 8 GiB less with Qwen3.8-27B. It holds more with CYBER-FROST-3.8 (1.3 and 2.1 GiB) and with
  Qwen3.8-Flash-Next's MTP choice (4.2 GiB) (#269).
- MiniCPM-V-4.7 keeps its speed in long conversations: 59 to 125 tokens a second at 141,000 tokens on one GB10, where it had
  25 to 29. Its draft model now reads the last 2,048 tokens instead of the whole conversation (#269).
- DeepSeek-V4.1 decodes a little faster and no longer does two pieces of needless work for every token. Contributed by @vcruz305 (#269).
- The launcher accepts the one copy of the server that `rexl3-update.sh` keeps for all models of a version, and a
  two-node site file no longer needs `binary_dir` when both nodes have the same version (#269).

- **A profile leaves with notice.** It is announced, stays for at least one release and 30 days, and then is in no new build. Its last
  release stays installable. `CONTRIBUTING.md` section 11.7 has the rule, `updates/leaving.json` the list; it is empty today.
- `rexl3-update.sh check` and `install` name a profile that is leaving and what to use instead. When a switch would lose one that ran on
  this machine, `install` asks first; `--yes` answers where nobody can type.

- A release is now a copy of the tested build on `main`, with the same models, server and settings. It also brings `rexl3-update.sh`
  and the quantizer. The cutting tool refuses a release that differs from the tested build in any file (#302).

- One command now updates REXL3: `rexl3-update.sh check` shows what is new, `install latest` or `install v<X.Y.Z>` stays
  on releases, and `install main` brings tested fixes and new models before the next release. It holds every model, never
  stops a running server, goes back to any installed version, and downloads weights only when a pack changes. The README
  section "Stay up to date" has the steps (#260).

- Added MiniCPM5-15B-A2.5B on one GB10: 262,144 tokens, 4 requests at once, thinking, tools and JSON, 108 tokens a second for one
  request. Contributed by @jwaynelowry (#252, #296).
- Qwen4-35B-A3B and CYBER-FROST-3.8 read images: up to 4 in a request, each up to 4,096 tokens (#296).
- `tool_choice` `required` and a named function are served, and a tool marked `"strict": true` gets only arguments that fit its schema.
  Inkling-2-Mini refuses both by name. `parallel_tool_calls` is accepted (#296).
- A chat request with a `json_schema` tells the model its schema in one line at the end of the prompt. NemoChonk and Inkling-2-Mini may
  think before a JSON answer; allow for the reasoning in `max_tokens` (#296).
- Every DeepSeek-V4.1 entry has a second choice that reads prompts in FP8, named like the default with `-fp8-prompts` at the end. It
  reads a prompt 13 to 19 % faster (#296).
- GLM-5.3-Flash goes on from the prompt cache when ten conversations take turns: the first token of a later turn comes after 1.2 to 1.4
  seconds instead of 15 to 20 (#296).
- Four agents with 115,000 tokens each run at once on Qwen4-35B-A3B. On later turns the first token comes after 3.3 seconds instead of 7
  to 8. When such prompts arrive at the same moment, the first reply starts later than before (#296).
- Replies with new text are written 20 to 24 % faster on Qwen3.8-Flash-Next and CYBER-FROST-3.8 (#296).
- LFM3-1.7B answers four requests at once at 769 tokens a second instead of 308. Contributed by @marco-jeffrey (#254, #296).
- LFM3-1.7B keeps up to 18 prompts in the cache instead of two, LFM3-VL-2B up to 16 (#296).
- Ling-3.1-Flash writes faster in long conversations: 26.6 tokens a second instead of 23.5 at 118,000 tokens (#296).
- The launcher checks a model many times faster: GLM-5.3-Flash in 11 seconds instead of 148. A machine that is ready is checked once,
  which saves 4.6 seconds in front of every start (#296).
- `"log_requests": true` in a site file writes one line to the server's log for each finished request, never its text (#296).
- `rexl3-quant encode --cold shrink` encodes experts that saw few calibration rows. Contributed by @jwaynelowry (#261, #296).


- The daily pack check accepts the version of `CYBER-FROST-3.8` that replaced the one the sealed v1, v2 and v3 trees pin. The old version no longer exists on Hugging Face; the new one holds the same 27 files (#270).

- `./launch.sh start` works for two-node models. The launcher refused two settings that the server gives itself, waited
  until its time limit and then stopped a server that was up and answering (#269).
- CYBER-FROST-3.8 can be downloaded again. Hugging Face no longer serves the revision it named; the new one has the same
  files (#269).
- Prompts that are read at the same time all stay in the prompt cache. All but the first to finish could be lost, and the
  next turn of those conversations started from the beginning (#269).
- A request with a very large `max_tokens` no longer empties the prompt cache (#269).
- After a prompt-cache hit, Qwen3.8-Flash-Next, CYBER-FROST-3.8 and Qwen4-35B-A3B draft as well as after a new prompt.
  Replies were right before, only slower. Reported by @Blackwellboy (#177, #269).
- DeepSeek-V4.1 packs with a BF16 output head answer correctly; every reply was noise. The released packs were not affected.
  Reported by @Blackwellboy (#227, #269).
- Two prompts of a million tokens sent together no longer end with a 504. The time limits left at their defaults are now
  14,400 seconds for every window above 524,288 tokens (#269).
- A start right after another large GPU program has ended no longer fails with `CUDA error 2` although memory is free: the
  server asks the driver again for up to 2.55 seconds (#269).
- A reply that runs out of time always ends with that reason (#269).
- `/v1/models` says what GLM-5.3-Flash and RED-SNOW-5.3-Flash really do with thinking: GLM always thinks, and RED-SNOW does not
  read `reasoning_effort` (#269).

- **The known issues of 17 models no longer say "not qualified yet" about a tested model.** Each `KNOWN_ISSUES.md` now
  says which tests the model passed and names the record that lists them. The server, settings, defaults and packs are
  the same as before (#303).

- Every value in a JSON reply is the model's own. Where the format allowed none of the model's 64 most likely tokens, the server took
  another one, so a reply could be valid JSON with a wrong value (#289, #296).
- Two-node DeepSeek-V4.1 serves sampling penalties, `logit_bias` and `uncapped_top_k` again. In v0.1.6 such a request could fail or stop
  the pair (#296).
- A failed link between two nodes no longer lets wrong text out: every model asks the link before it uses a step's result (#296).
- The chat prompts of RED-SNOW-5.3-Flash and DeepSeek-V4.1 are the ones their own code builds. RED-SNOW's lacked a token after
  earlier replies, and DeepSeek's spelled tool definitions differently (#296).
- A tool call without the outer `<tool_call>` tag is read as a call. Reported by @justincasey (#216, #296).
- Text sent to Ling-3.1-Flash as a list of parts reaches the model; a tool's result sent that way was left out (#296).
- Control words typed in a message to Nemotron-3.5-Super-VL stay text (#296).
- `prompt_logprobs` no longer fills the memory on LFM3 and two-node DeepSeek-V4.1 (#296).
- A server start asks the driver again when it refuses memory for a moment, for every request of memory (#296).
- `setup` names a model revision that Hugging Face no longer has, and says why a second node could not be reached over SSH.
  The first was reported by @Blackwellboy (#128, #296).


- Models: deepseek-v4.1/deepseek-v4.1-flash-1017 v5, deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 v5, deepseek-v4.1/deepseek-v4.1-flash-1214 v2, deepseek-v4.1/deepseek-v4.1-flash-1214-defused v2, deepseek-v4.1/deepseek-v4.1-flash-1214-tp2 v3, glm-5.3/glm-5.3-flash v6, glm-5.3/glm-5.3-flash-tp2 v5, glm-5.3/red-snow-5.3-flash-tp2 v5, inkling-2/inkling-2-mini v3, lfm3/lfm3-1.7b v2, lfm3/lfm3-vl-2b v2, ling-3.1/ling-3.1-flash-1019 v5, minicpm-v-4.7/minicpm-v-4.7-35b-a3b v6, minicpm5/minicpm5-15b-a2.5b v1, nemochonk/nemochonk-flash-422b-a24b v2, nemochonk/nemochonk-nano-95b-a7b v2, nemotron-3.5/nemotron-3.5-super-vl v6, qwen3.8/cyber-frost-3.8 v5, qwen3.8/qwen3.8-27b v9, qwen3.8/qwen3.8-flash-next v8, qwen4/qwen4-35b-a3b v3.

## [v0.1.6] - 2026-12-26

- **Three new DeepSeek-V4.1-Flash-1214 runtimes on canonical engine `0.1.6-1e9a390d` (all 10 gates including fresh Q200 measured directly on `1e9a390d`, 0 carried gates):**
  - `deepseek-v4.1-flash-1214` (`dsv41-flash-1214-sage-1.55`, single node, 262K): median `35.74 tok/s` decode, `2,602 tok/s` 50% / `2,466 tok/s` 100% prefill; Q200 `183/200` (`91.5%`, BFCL `60.0%`).
  - `deepseek-v4.1-flash-1214-defused` (`dsv41-flash-1214-defused-sage-1.55`, single node, 262K): median `35.42 tok/s` decode, `2,643 tok/s` 50% / `2,483 tok/s` 100% prefill; Q200 `183/200` (`91.5%`, BFCL `65.0%`).
  - `deepseek-v4.1-flash-1214-tp2` (`dsv41-flash-1214-sage-2.84`, two nodes, 1M): median `44.58 tok/s` decode, `2,268 tok/s` 50% / `2,017 tok/s` 100% prefill; Q200 `186/200` (`93.0%`, BFCL `65.0%`).
- **Faster DeepSeek-V4.1 TP2 decode with exact f16 prompt and decode exchange (68/68 exactness):** Sharded NextN drafting, attention QKV/o-projection, shared expert, MoE, and LM head across two GB10 ranks with row-count-invariant `f16` partial exchange on decode (`rows = 1..=16`) and exact `f16` prompt exchange (`REXL3_DSV41_TP_PREFILL_FP8=0` set in the shipped TP2 profile, avoiding row-scaled FP8 rounding on prompt slices longer than 16 tokens), verified `drafted_cold == drafted_cached == serial_cached == serial_cold` at full 1M context, plus 32 GiB disk-backed prefix snapshots.
- **Lean 8-asset public release:** All 16 GB10 runtimes (13 carried forward from `v0.1.5` plus 3 new `DeepSeek-V4.1-Flash-1214` runtimes) pack into one deterministic `rexl3-runtimes-v0.1.6.tar.gz` archive alongside the `0.1.6-1e9a390d` and carried `0.1.5-5b710c61` engine binaries, corresponding source archives, and `rexl3-install.sh`.


- The `local-validation` check now requires the other maintainer's approval on every release and model pull request, and
  a review no longer turns it red on a pull request from a fork (#258).

- The intake check's limit on open pull requests per outside author is now 5; it was 3 (#244). Trusted testers with
  the contributor role stay exempt from it.

- The update check now holds a release pull request while a quality run of a merged change is still open.
  `updates/main.json` lists those runs, and a listed run can only be replaced by its report
  (#259).

- Added `tools/swarm_decision/`, a standard-library Python harness for Nemotron 3.5 Decision 8B on REXL3's
  `POST /v1/decisions`: 25 fixed routing, output-judging and guardrail cases, a golden generator that records the
  reference server's answers, a parity check that replays them against REXL3 and reports probability delta, argmax
  match and p50/p95 latency (near-tie argmax flips whose live selected label sits within 0.02 of the reference
  top label are reported separately and do not fail the gate), a decision regression gate with a 16-row
  AGPL-3.0-only synthetic router prompt fixture written for REXL3, and a small decision-routed swarm
  orchestrator. The 16-row fixture is a wiring and
  label smoke test, not evidence of router quality; with 16 rows the `0.90` and `0.95` agreement defaults allow
  one flip and zero flips. This is the tools half of the Nemotron 3.5 Decision series tracked in #239. The engine
  work it calls is #243 (part (a), shared decision-read) plus the upcoming part (b) `nemotron_decision` family
  and `/v1/decisions` endpoint pull request. Engine source and tools stay in separate pull requests.

- Pull requests to main now get a `tested-engine` check: engine code that merges must be exactly the code the GB10 gates
  were run on. It does nothing until main carries its first build record, `updates/main.json` (#255).

- Once tested updates are on, an outside contributor's engine pull request can merge here as their own: it needs the
  record of its tested build and a maintainer's approval of that exact commit. Until then it is imported as before. (#256)

- The contributing guide now describes how tested fixes and new models will reach users from main between releases. It
  takes effect with the first tested build (#257).

- `verify` and `model-completeness` now run on pull requests from forks. The pinned checkout action refuses a fork's
  head in a `pull_request_target` workflow unless the workflow opts in, so both required checks failed at checkout on
  every outside pull request. They opt in on the candidate checkout only, where the head is read as data and never run.
- `community-intake-labels` now applies labels when the intake check fails, and a failed `verify` prints its error
  line. Both steps captured the exit status after a failing command, which the step shell never reached.

- Two release-tooling tests that check the release-notes fragment parser no longer fail once a release cut has
  emptied `changes/unreleased/`. Each now parses a pinned copy of the fragment it checked before, so `verify` on pull
  requests to `main` passes again after a release.

- `NOTICE` and `THIRD_PARTY_NOTICES.md` on main are again the versions of the engine source beside them. The attributions
  of kernels, a tokenizer and test data added with v0.1.5 were only in the engine source archive (#265).
- A release pull request may now carry these two files. The scope check refused them, which is why they fell behind (#265).

- Models: glm-5.3/glm-5.3-flash v5, glm-5.3/glm-5.3-flash-tp2 v4, nemotron-3.5/nemotron-3.5-super-vl v5, ling-3.1/ling-3.1-flash-1019 v4, qwen3.8/cyber-frost-3.8 v3, inkling-2/inkling-2-mini v2, qwen4/qwen4-35b-a3b v2, qwen3.8/qwen3.8-flash-next v6, minicpm-v-4.7/minicpm-v-4.7-35b-a3b v4, qwen3.8/qwen3.8-27b v7, deepseek-v4.1/deepseek-v4.1-flash-1017 v4, deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 v4, glm-5.3/red-snow-5.3-flash-tp2 v4, deepseek-v4.1/deepseek-v4.1-flash-1214 v1, deepseek-v4.1/deepseek-v4.1-flash-1214-defused v1, deepseek-v4.1/deepseek-v4.1-flash-1214-tp2 v1.

## [v0.1.5] - 2026-12-20

- **Unified 5-asset public release:** All 13 GB10 model runtimes ship inside one deterministic `rexl3-runtimes-v0.1.5.tar.gz` archive alongside `rexl3-serve`, `rexl3-cluster`, `rexl3-engine-source`, and `rexl3-install.sh`, collapsing the public release asset list from 40+ files to 5 shared assets (#224).
- **DeepSeek-V4.1 quality and kernel fixes (`1.55bpw` single-node 262K and two-node 1M):** Fixed MLA prefill chunk-invariance, Engram hash handling, and CUDA graph decode paths — verified at 100% GSM8K (80/80), 100% HumanEval (40/40), 100% Hard Reasoning (20/20), 92.5% IFEval (37/40), and 55% BFCL hard20 on both single-node 262K and two-node 1M topologies.
- **Full 13-runtime single-engine `0.1.5` (`5b710c61`) freeze:** All 13 GB10 runtimes (Qwen3.8, Qwen4, GLM-5.3, RedSnow-5.3, DeepSeek-V4.1, Ling-3.1, Nemotron-3.5, MiniCPM-V-4.7, CyberFrost-3.8, Inkling-2-Mini) verified on one canonical engine build.
- **Two changes need attention before you upgrade** (Breaking changes): replies change on both DeepSeek-V4.1 runtimes, and on the Qwen, Ling-3.1 and MiniCPM-V chat formats a tool result sent as a `<tool_response>`-wrapped user message is now plain text, so send tool results as `tool` messages.
- **Thanks** to the people whose public reports and findings informed engine work in this release and the last: @fattchris (#172), @justincasey (#141, #189, #196, #199, #200, #216), @Blackwellboy (#177, #179) and @Weschera (#112). The v0.1.4 notes cited some of these by issue number only. One example is the GLM-5.3 attention-shape refusal, which came from @fattchris's analysis in #172.

- **DeepSeek-V4.1 picks its prefill chunk at start.** A single-node server left at the default `--prefill-chunk` (4,096, as the shipped `dsv41-single-262k` profile is) now takes the largest of 4,096, 2,048, 1,024 and 512 rows that keeps every routed expert in memory and leaves at least 5.75 GiB free after the memory plan, and 512 when none does. The start-up line `event=dsv41_fp8_prefill rows=...` reports the choice. Any other `--prefill-chunk` value, and every rank of a two-node group, keeps the chunk as given.
- **DeepSeek-V4.1 single-node decode runs as CUDA graphs.** Decode and MTP verify steps are captured as three graphs, split at the two engram lookups that run on the host, and replayed with no per-step host work beyond the launch. This is on by default on a single node when every routed expert is resident. The start-up line `event=dsv41_graph` says whether it is on and, if not, why. `REXL3_DSV41_GRAPH=0` turns it off.
- **DeepSeek-V4.1 runs its grouped MoE path by default** when every expert of a layer is resident: one launch per layer instead of one per expert, with no stream synchronization per layer. `REXL3_DSV41_FAST_MOE=0` turns it off, and with it the single-node decode graphs, which run only on this path. The DeepSeek-V4.1 profiles no longer set the variable.
- **`prompt_logprobs` on GLM-5.3-Flash and DeepSeek-V4.1.** `/v1/completions` with `prompt_logprobs: k` returns each prompt token's log-probability and the `k` most likely tokens at its position, as on the families that already served it.
  - GLM-5.3-Flash on one node serves it for the first time, over the tokenizer's real vocabulary (padding columns never enter the result).
  - Single-node DeepSeek-V4.1 now reduces each row on the GPU and keeps the results per slot, so concurrent readouts do not share state.
  - The two-node DeepSeek-V4.1 group still returns full rows to the leader, which computes the result.
  - Where it is not served, the request is refused by name (HTTP 400) with the reason:
    - a DeepSeek-V4.1 server with `--prefill-chunk` below 64 (the readout works in 64-row tiles);
    - RED-SNOW-5.3-Flash, and any GLM-family pack with mixed-width routed experts or an fp16 indexer projection;
    - a two-node GLM-5.3-Flash or RED-SNOW-5.3-Flash group, whose rows are reduced on one node.

  Generation is unchanged on every family.
- **Sampling with no `top_k` cutoff: `"uncapped_top_k": true`** on `/v1/chat/completions` and `/v1/completions`. Each token is sampled as if the whole vocabulary were the candidates, instead of the 56 candidates that `top_k` 0 and -1 are served as.
  - Send it with `top_k` left out, 0 or -1. A positive `top_k` beside it gets HTTP 400 naming the field.
  - With `min_p`, a row is answered from the device's top candidates when the `min_p` floor proves they hold every kept token, and from the whole row otherwise. Without `min_p` or `top_p`, every token reads the whole row, which is slower. `top_p` without `min_p`, temperature 0 and `response_format` ignore the field.
  - Without the field nothing changes, and no profile sets it. A runtime that cannot read whole rows refuses it. `GET /v1/models` lists it under `sampling` where it is served, and `/metrics` counts its use (`rexl3_uncapped_rows_total`, `rexl3_uncapped_widened_rows_total`, `rexl3_uncapped_full_row_reads_total`).
- **New flag `--max-images-per-request N`** (default 4, the limit before this release). A request may carry up to `N` images. One more gets HTTP 400 ("at most N images per request") before any image is read.
  - The flag also raises the byte budgets: the per-request encoded total becomes `N` x 10 MiB, and the image preparation reserve becomes the worst case of one request with `N` full-size images, unless `--image-retained-bytes` is given. With an explicit `--image-retained-bytes`, a single request that needs more gets HTTP 413 rather than a retryable 503.
  - Each vision family reserves GPU feature memory for `slots` x `N` images at start, so a count that does not fit is refused at boot, not while serving.
  - A count too large to reserve is refused at start with a message that names the flag.
  - Shipped profiles keep the default. To send many large inline images, also raise `--max-body-mib` and `--max-total-request-mib`.
- **The engine can now build the vision towers of Qwen3.8-Flash-Next and Qwen4-35B-A3B,** including Qwen4 towers stored unquantized (BF16 or F16). The runtimes in this release still start with `--no-vision`, so they refuse images, and image input on these models is not qualified (Known issues).
- **DFlash2 drafting wastes less work.** Committed tokens do not change, because the target model verifies every draft.
  - A round verified on the device now waits for the GPU once instead of twice.
  - The draft's projections split their work across more of the GPU when a layer is too narrow to fill it.
  - When drafting runs draft trees, a stream that accepts few drafts can now drop to a 4-row draft block, down from 8.
  - On a GB10 with a DFlash2 draft, the Qwen3.8-Flash-Next engine (also used by Qwen4-35B-A3B and CYBER-FROST-3.8) now keeps the draft-aware budget (`event=spec_budget policy=plan drafter=dflash`) instead of applying a second, draft-unaware trim.

- **Control-token spellings inside message text stay text.** Chat formats rendered the prompt to one string and tokenized it with every added token recognized, so a control token spelled inside user, system or tool text, a tool definition or tool-call arguments became that control token. Message data is now encoded as text, and only the control tokens the chat format writes become control-token ids. Some model-written structure that a client sends back in an assistant turn stays structure, for example `<think>` and `<tool_call>` on the Qwen formats. A request with no control-token spelling in its data gets the same token ids as before. `/v1/completions` raw prompts are unchanged.
- **DeepSeek-V4.1 engram layers read the rows the model was trained with.** The n-gram hash multipliers of engram layers 1 and 14 are drawn below a bound computed from a vocabulary size. The reference uses the compressed vocabulary (99,092 ids). The engine used the tokenizer's 129,280 entries, so every multiplier was wrong and each n-gram read unrelated rows of the engram tables. The multipliers now match the reference. Replies change (Breaking changes).
- **Three DeepSeek-V4.1 fixes for output that depended on how the work was cut.** Each could make a reply depend on the prefill chunk size, on where a prefix-cache hit ended, or on whether it was drafted or decoded serially:
  - Attention now packs the selected keys together before it reads them. Earlier builds could leave gaps at the end of a prefill chunk, which moved keys between attention tiles and changed the result with the chunk size.
  - The split-KV decode attention now cuts the key list into fixed 256-key buckets. The cut used to depend on the number of rows in the step, so from about position 256 a speculative verify step (2 to 8 rows) could split the keys differently from serial decode (1 row).
  - Where the GPU supports the FP8 (E4M3) prefill path, the EXL3 projections now take it at every chunk size, including 256- and 512-row chunks and a one-row tail. Before, they could fall back to FP16 for some chunk sizes. The start-up line `event=dsv41_fp8_prefill` shows which projections use it. Its scratch reuses idle parts of the MoE scratch instead of growing a buffer.
- **MiniCPM-V-4.7: a cold server no longer exits under concurrent image and text load.** This fixes the v0.1.4 known issue.
  - With the drafter on, image encoding on another thread could invalidate the drafter's first CUDA graph capture. The engine treated the refusal as fatal and exited (exit 70, `cudaErrorStreamCaptureInvalidated`).
  - A refused capture now runs that step without the graph and logs `event=graph_capture_refused`. The next step of the same shape tries to capture again, and four refusals in a row turn graphs off, as before. Device faults that persist stay fatal.
  - A step run with or without its graph gives the same output, so replies do not change. The workaround of warming the server with single requests is no longer needed.
- **The quantizer no longer lets a near-dead channel take most of a tensor's error budget.** This matters only if you make packs with `rexl3-quant`.
  - A channel whose RMS is near 1e-10 of the tensor's mean, and whose random sign is negative, could get a scale near zero, because the 1e-10 floor was added after the sign and could cancel it. The channel then grew until it held most of the tensor's energy. The tensor's squared relative output error rose to about 0.5, or about 10 times normal when the cancellation was partial.
  - Weights with many such channels were affected, for example MXFP4 routed experts with very small block scales, and the result varied from seed to seed.
  - The floor now moves the scale away from zero on its own side. Channel scales above about 2e-3 are unchanged, so tensors without near-dead channels encode exactly as before.


- Pull requests that change the engine source are built and CPU-tested on a GitHub-hosted runner (`community-cpu`):
  `cargo fmt`, `clippy` and the CPU workspace tests, with no secrets and a read-only token. The toolchain, build
  settings and every existing test and fixture come from the protected base, so a pull request cannot replace the
  tests and fixtures it is judged by. Its code is tested merged into the current base.
- Tests that assert a wall-clock bound, or read a binary fixture the public tree leaves out, are skipped in that check
  (`tools/community_cpu_skips.txt`); they still run with every other engine test on maintainer hardware. The two
  absent fixtures the source includes at compile time get empty stand-ins so the code builds
  (`tools/community_cpu_absent_fixtures.txt`). Clippy findings are reported as warnings; the lint step fails only when
  the code does not compile.

- Pull requests from outside contributors get an intake check (`community-intake`): title, branch, template, a linked
  issue for large changes, maintainer-only paths, the no-ported-code attestation, licence headers and third-party
  notices, no edits to existing tests or fixtures, and an optional GPU receipt bound to the head commit. Size and
  scope labels are applied, and changes to build scripts, procedural macros or dependencies are flagged for a
  maintainer to read first. It runs from the protected base and never runs the pull request's code. The contributor
  licence agreement is not part of it: the CLA bot reports it as its own check (`license/cla`), which updates when
  the contributor signs.
- A separate check, `community-import-only`, fails by design on any outside pull request that changes engine source:
  engine source from outside is imported into the development repository and closed here as imported, never merged
  here. Maintainers' engine source updates and outside docs or tools changes pass it.
- The intake check enforces the limit of 3 open pull requests per outside author. Trusted testers hold the contributor
  role: they are outside collaborators on this repository with the Triage role (GitHub reports them as `COLLABORATOR`).
  They are exempt from that limit and from the linked issue rule for large changes. Every other repository rule still
  applies to them, including the CLA (`license/cla`), the intake and static checks, import-only for engine source
  and maintainer review.

- The runtime tree verifier has an explicit rule for the new top-level `experimental/` folder, where unsealed community
  recipes will live: it is never verified or released, it must be a real folder, and `runtimes/experimental` is
  refused so experimental recipes cannot sit among sealed trees. New tests prove that a sealed-tree violation beside an
  `experimental/` folder is still caught.

- Pull requests to `main` now also need `community-import-only` and `license/cla` to pass. The committed copy of the
  `main-guard` ruleset lists them beside `verify`, `pr-rules`, `model-completeness` and `local-validation`. Outside
  engine source changes are therefore imported into the development repository rather than merged here, and no
  pull request merges before its author has signed the contributor licence agreement.

- Accepted optional `choice_closure_sha256` and bound same-build `topology_carried_from` harness-gate provenance (`capability`, `doctor`, `lifecycle`) in `tools/release_evidence.py`, pinned end-to-end against the trusted approval registry while keeping `v0.1.0`–`v0.1.4` verification unchanged (#225).

- Added optional `runtime_assets` manifest support (`rexl3-runtimes-v<X.Y.Z>.tar.gz`) to collapse public GitHub Releases to 5 shared assets regardless of model count, verifying outer and every inner sealed member on publish and attestation while keeping `v0.1.0`–`v0.1.4` verification unchanged (#224).

- The `community-intake` licence-header check no longer fails a pull request because one of its files is too large
  for GitHub to return as a diff. Such a file now gets a FLAG for a maintainer to read for licence headers and
  third-party material. A readable file with a licence that is not accepted still fails, and so does a file list
  entry the API returns in an unexpected shape.

- Supported optional `additional_identity_receipts` on same-build multi-epoch qualification receipts in `tools/release_evidence.py`, requiring strict non-path identity equality and identical `path_normalised_profile_digest` against the primary launcher observation (#246).

- Models: glm-5.3/glm-5.3-flash v5, glm-5.3/glm-5.3-flash-tp2 v4, nemotron-3.5/nemotron-3.5-super-vl v5, ling-3.1/ling-3.1-flash-1019 v4, qwen3.8/cyber-frost-3.8 v3, inkling-2/inkling-2-mini v2, qwen4/qwen4-35b-a3b v2, qwen3.8/qwen3.8-flash-next v6, minicpm-v-4.7/minicpm-v-4.7-35b-a3b v4, qwen3.8/qwen3.8-27b v7, deepseek-v4.1/deepseek-v4.1-flash-1017 v4, deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 v4, glm-5.3/red-snow-5.3-flash-tp2 v4.

## [v0.1.4] - 2026-12-15

- v0.1.4 runs every runtime on one engine build: engine 0.1.4, engine commit `5dc1d10c`, release binary `rexl3-serve` sha256 `bdb996b3…` (two-node profiles also `rexl3-cluster` `ea7502f7…`). Every runtime version in this release was sealed on that build.
- Two new models: **Qwen4-35B-A3B** (one GB10, 262,144 tokens, 16 slots, MTP or DFlash2 drafting) and **Inkling-2-Mini** (one GB10, 262,144 tokens). **Qwen3.8-Flash-Next** moves to a new 3.67 bpw pack with DFlash2 drafting as its default choice.
- **Security for servers on a network.** An API key (`--api-key-file`, or `api_key_file` in a launcher site file), a refusal to bind a network address without one, a `Host` check on loopback servers, a body-read timeout, a per-start group key at the two-node rendezvous, and private state directories. Two-node sites must add a key before they upgrade (Breaking changes).
- **Requests:** structured output (`response_format` `json_object` and `json_schema`), exact sampling penalties and `logit_bias`, per-mode sampling defaults from each model card, the `developer` role, and an image cache that encodes a repeated image once.
- **The launcher** reports every `doctor` check, prints timed progress lines, says why a start failed and what to do next, and hashes a cached model once instead of twice.

- **CYBER-FROST-3.8** (EXL3 3.35 bits per weight, SAGE; the Qwen3.8-Flash-Next architecture), version 2: the same pack (`vcruz305/CYBER-FROST-3.8-SAGE-REXL3-3.35bpw` at revision `33be4227`) on one GB10, 262,144 tokens, 2 slots, port 8899, prefix cache on, image input off. Two choices: the default `cyberfrost-3.8-single-262k` (MTP speculation) and the opt-in `cyberfrost-3.8-dflash-single-262k` (the DFlash2 draft `r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw`), which is **part of this version** for the first time: it was not part of v0.1.3 and now carries its own sealed receipt.
  - **Default choice `cyberfrost-3.8-single-262k`.** This is the first runtime in a release to carry gates from an earlier sealed build. Exactness, lifecycle, doctor, capability, boundary, prefix-cache, vision and performance ran fresh on the engine 0.1.4 release binary (commit `5dc1d10c`); all passed. Context and Q200 are carried from a sealed qualification of the same pack and profile on an earlier engine build (commit `6a102c7f`). The carry rests on a bit-identity receipt: four full-window requests of 261,818 tokens (drafted and serial, cold and cached) gave token-identical output on both builds.
    - Fresh gates: exactness 69 of 69, including drafted output equal to serial output and cached equal to cold on a 261,818-token prompt, and chunked prefill (512-token chunks) equal to whole prefill at four prompt lengths up to 60,000 tokens.
    - Carried: context needles 8 of 8 at 126,976 and 258,048 prompt tokens.
    - Speed on the release binary: 63.2 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 1,105 and 1,059 tok/s at 50% and 100% of the window (cold prompts of 131,194 and 260,282 tokens, about 119 and 246 s each, median of 3 runs). Lowest free memory 38.7 GiB over those runs, with no swap. Boot to ready took 10.1 s on the first boot and 13.9 s on a restart.
    - Carried Q200: 178 of 200 (89.0%) at reasoning effort `xhigh`, greedy, a 65,536-token text budget and 8,192 for BFCL, a client on the same host with two workers. 6 text replies ran to the budget and count as incorrect. GSM8K 77/80, HumanEval 39/40, IFEval 34/40, hard reasoning 19/20 (graded by an independent reviewer), BFCL hard-20 9/20, every suite at or above its floor.
  - **Opt-in choice `cyberfrost-3.8-dflash-single-262k`.** Every gate ran fresh on the release binary; all passed: exactness 69 of 69 (drafted equal to serial and cached equal to cold at 261,818 tokens; chunked equal to whole up to 60,000 tokens) and context needles 8 of 8 at 126,976 and 258,048 tokens.
    - Speed by the same method: 60.6 tok/s for one stream, and 1,115 / 1,078 tok/s prompt speed. Lowest free memory 40.5 GiB, with no swap. Boot to ready 10.6 s first, 13.6 s on a restart.
    - Q200 178 of 200 (89.0%) by the same protocol, with the same suite scores and 6 replies at the budget. The DFlash2 draft was trained for Qwen3.8-Flash-Next, not this model, and in these runs it decodes slower than MTP (60.6 against 63.2 tok/s); the default stays MTP.
  - v0.1.3 (version 1, default choice) measured 63.0 tok/s and 1,146 / 1,105 tok/s, and Q200 178 of 200 with the same suite scores (one client worker on another host).

- **DeepSeek-V4.1-Flash-1017 two-node** (EXL3 1.55 bits per weight, SAGE), version 3: the same pack (revision `c40cf25c`) and two-node profile (`dsv41-tp2-1m`: two GB10s, 1,048,576 tokens, 1 slot, port 8940, speculative decoding `auto`, prefix cache on, text only), requalified on engine 0.1.4 (commit `5dc1d10c`, `rexl3-serve` `bdb996b3…`, `rexl3-cluster` `ea7502f7…`) with a fresh full gate chain. The profile now declares `json_schema` structured output, which version 2 did not.
  - Gates: all 11 passed with fresh evidence and none carried. Exactness 68 of 68, including chunked prefill equal to whole prefill at prompts up to 1,047,526 tokens, exact sampling penalties, and context needles up to the full window. A separate full-window check, run outside the sealed receipt on the same servers, also found drafted output equal to serial output and cached equal to cold at the full 1,048,576-token window.
  - Speed on the release binaries: 37.6 tok/s generation for one stream (median of 3 runs). Prompt speed 891 and 550 tok/s at 50% and 100% of the 1,048,576-token window (median of 3 runs), with no swap.
  - Q200 with `reasoning_effort` `off`, greedy, a 32,768-token budget for text and BFCL, client on a third host: GSM8K 78/80, HumanEval 40/40, IFEval 35/40, hard reasoning 16/20 (graded by an independent reviewer), BFCL hard-20 13/20; replies that ran to the budget count as incorrect, and all 4 hard-reasoning misses are such replies. Every suite is at or above its floor.

- **DeepSeek-V4.1-Flash-1017** (EXL3 1.55 bits per weight, SAGE), version 3: the same pack (revision `c40cf25c`) and single-node profile (`dsv41-single-262k`: one GB10, 262,144 tokens, 1 slot, port 8940, speculative decoding `auto`, prefix cache on, text only), requalified on engine 0.1.4 (commit `5dc1d10c`) with a fresh full gate chain. The profile now declares `json_schema` structured output, which version 2 did not.
  - Gates: all 11 passed with fresh evidence and none carried from an earlier engine: doctor, lifecycle, performance smoke, performance, exactness, prefix cache, capabilities, vision (declared off), context, boundary and quality.
  - Speed on the release binary: 30.4 tok/s generation for one stream (median of 3 runs). Prompt speed 1,283 and 1,038 tok/s at 50% and 100% of the window (median of 3 runs). Swap use stayed under 0.01 GiB.
  - Q200 with `reasoning_effort` `off`, greedy, an 8,192-token budget, one client worker: GSM8K 78/80, HumanEval 40/40, IFEval 35/40, hard reasoning 16/20 (graded by an independent reviewer), BFCL hard-20 13/20; replies that ran to the budget count as incorrect, and all 4 hard-reasoning misses are such replies. Every suite is at or above its floor; hard reasoning is exactly at its floor of 80%.

- **GLM-5.3-Flash** (EXL3 2.25 bits per weight, SAGE) on two GB10 nodes, version 3 (`glm53-flash-tp2-1m`: tensor parallel, the full 1,048,576-token window, 1 slot, port 8950, speculation, prefix cache and image input on), requalified on engine 0.1.4 (commit `5dc1d10c`) with a fresh full gate chain.
  - Gates: all passed. Exactness 68 of 68, including chunked prefill (512- and 256-token chunks) equal to whole prefill at five prompt lengths up to 1,047,682 tokens. Context needles 16 of 16 at 126,976, 258,048, 520,192 and 1,044,480 prompt tokens. Vision 3 of 3.
  - Speed on the release binary (two GB10s): 56.8 tok/s generation for one stream (median of 3 runs, each the median of 5 replies of 256 tokens, short context). Prompt speed 1,134 tok/s at 50% and 980 tok/s at 100% of the window (cold prompts of 524,309 and 1,044,466 tokens, about 462 and 1,065 s each, median of 3 runs).
  - Q200 184 of 200 (92.0%) at reasoning effort `xhigh`, greedy, with a 65,536-token text budget and 8,192 for BFCL. One client worker ran remote from the leader. 3 text replies ran to the budget and count as incorrect. GSM8K 77/80, HumanEval 39/40, IFEval 37/40, hard reasoning 19/20, BFCL hard-20 12/20. Every suite is at or above its floor.
  - v0.1.3 (version 2) measured 56.6 tok/s and 1,139 / 985 tok/s, with the same Q200 total and suite scores.

- **GLM-5.3-Flash** (EXL3 2.25 bits per weight, SAGE) on one GB10, version 4 (262,144 tokens, 1 slot, port 8950, prefix cache and image input on), requalified on engine 0.1.4 (commit `5dc1d10c`) with a fresh full gate chain for each of its two choices. The default is `glm53-flash-single` (speculation with the pack's own NextN layer). The opt-in choice `glm53-flash-2.48-dflash-single` (the 2.48 bits-per-weight pack `vcruz305/GLM-5.3-Flash-SAGE-REXL3-2.48bpw` with the DFlash2 draft `incoai/GLM-5.3-Flash-DFlash2`) is **part of this version** for the first time: it was not release-qualified in v0.1.3 and now carries its own sealed receipt.
  - **Default choice `glm53-flash-single`.** Gates: all passed. Exactness 69 of 69, including drafted output equal to serial output and cached equal to cold on a 261,838-token prompt, and chunked prefill (512-token chunks) equal to whole prefill at four prompt lengths up to 60,035 tokens. Context needles 8 of 8 at 126,976 and 258,048 prompt tokens. Vision 3 of 3.
    - Speed on the release binary: 39.6 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 957 tok/s at 50% and 956 tok/s at 100% of the window (cold prompts of 131,089 and 258,026 tokens, about 137 and 270 s each, median of 3 runs). Lowest free memory 10.5 GiB over those 3 runs, with no swap.
    - Q200 183 of 200 (91.5%) at reasoning effort `xhigh`, greedy, with a 32,768-token text budget and 8,192 for BFCL, one client worker on the same host. 4 text replies ran to the budget and count as incorrect. GSM8K 77/80, HumanEval 39/40, IFEval 36/40, hard reasoning 19/20, BFCL hard-20 12/20. Every suite is at or above its floor.
  - **Opt-in choice `glm53-flash-2.48-dflash-single`.** Gates: all passed, with the same counts and prompt lengths as the default: exactness 69 of 69 (drafted equal to serial and cached equal to cold at 261,838 tokens; chunked equal to whole up to 60,035 tokens), context needles 8 of 8 at 126,976 and 258,048 tokens, vision 3 of 3.
    - Speed by the same method: 32.6 tok/s for one stream, and 913 / 912 tok/s prompt speed. Lowest free memory 5.4 GiB over those runs, with no swap: this choice holds a larger pack and a draft, so start it on an idle host.
    - Q200 186 of 200 (93.0%) by the same protocol (effort `xhigh`, greedy, 32,768-token text budget, 8,192 for BFCL, one client worker on the same host); 3 text replies ran to the budget and count as incorrect. GSM8K 78/80, HumanEval 40/40, IFEval 34/40, hard reasoning 20/20, BFCL hard-20 14/20.
  - v0.1.3 (version 3, default choice only) measured 39.8 tok/s and 968 / 976 tok/s, and Q200 183 of 200 with a 65,536-token text budget (IFEval 37/40, hard reasoning 18/20; the other suites as above). This version's Q200 used half that budget.

- **Inkling-2-Mini** (EXL3 4.23 bits per weight, SAGE; `REXL3/Inkling-2-Mini-EXL3-4.23bpw-SAGE-REXL3` at revision `852fd50d`, from `thinkingmachines/Inkling-2-Mini`), new in this release, version 1 (`inkling2-mini-single-262k`: one GB10, 262,144 tokens, 1 slot, port 8961, speculative decoding with the pack's own drafter, prefix cache and image input on), qualified on engine 0.1.4 (commit `5dc1d10c`) with a full gate chain. The release approval covers this one GB10 choice; the runtime's `profile.json` also lists two choices for 24 GiB SM86 cards, which are not part of v0.1.4.
  - Gates: all passed. Exactness 69 of 69, including drafted output equal to serial output and cached equal to cold on a 261,796-token prompt, and chunked prefill (512-token chunks) equal to whole prefill at four prompt lengths up to 60,022 tokens. Context needles 8 of 8 at 126,976 and 258,048 prompt tokens. Vision 3 of 3; image input is served but its preprocessing differs from the reference processor (`KNOWN_ISSUES.md`, "Images are partial").
  - Speed on the release binary: 57.5 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 1,579 and 1,505 tok/s at 50% and 100% of the window (cold prompts of 131,106 and 260,025 tokens, about 83 and 173 s each, median of 3 runs). Lowest free memory 61.1 GiB over those runs, with no swap. Boot to ready took 5.0 s on the first boot and 7.0 s on a restart.
  - Q200 180 of 200 (90.0%) at reasoning effort `high` (the template default), greedy, a 32,768-token text budget and 8,192 for BFCL, one client worker on the same host. 8 text replies ran to the budget and count as incorrect, 7 of them IFEval (see the known issue on greedy reasoning loops). GSM8K 79/80, HumanEval 40/40, IFEval 33/40, hard reasoning 19/20 (graded by an independent reviewer), BFCL hard-20 9/20. This is the runtime's first version; every suite is at or above the floors in its recipe.

- **Ling-3.1-Flash-1019** (EXL3 1.51 bits per weight, SAGE), version 3: the same pack and single-node profile (`ling31-single-262k`: one GB10, 262,144 tokens, 1 slot, port 8889, speculative decoding with the pack's MTP head, prefix cache on, 512-token prefill chunks, text only, thinking on by default), requalified on engine 0.1.4 (commit `5dc1d10c`) with a fresh full gate chain.
  - Gates: all passed. Exactness 69 of 69, including drafted output equal to serial output and cached equal to cold on a 261,811-token prompt. The chunked-prefill check compared the shipped profile, which already prefills in 512-token chunks, with a server set to 512-token chunks, at four prompt lengths up to 59,964 tokens; both gave equal output, but this receipt holds no comparison against whole (unchunked) prefill. Context needles 8 of 8 at 126,976 and 258,048 prompt tokens.
  - Speed on the release binary: 31.1 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 316 and 213 tok/s at 50% and 100% of the window (cold prompts of 131,108 and 260,147 tokens, about 415 and 1,221 s each, median of 3 runs).
  - Memory during those runs: lowest free memory 4.9 GiB, with no swap. This profile still leaves little headroom; start it on an idle host.
  - Q200 179 of 200 (89.5%) with thinking on (`reasoning_effort` `on`), greedy, a 32,768-token budget and 8,192 for BFCL, one client worker on the same host; 8 text replies ran to the budget and count as incorrect. GSM8K 75/80, HumanEval 40/40, IFEval 32/40, hard reasoning 20/20, BFCL hard-20 12/20, every suite at or above its floor.
  - v0.1.3 (version 2) measured 30.8 tok/s and 325 / 217 tok/s, with lowest free memory 2.3 GiB and up to 0.12 GiB of swap, and the same Q200 total and suite scores with the client on another host.

- **MiniCPM-V-4.7-35B-A3B** (EXL3 6.08 bits per weight, SAGE, with the DSpark draft pack `r0b0tlab/MiniCPM-V-4.7-35B-A3B-DSpark-EXL3-6.00bpw`), version 3: the same packs and single-node profile (`minicpmv47-single-262k`: one GB10, 262,144 tokens, 4 slots, port 8889, speculation, prefix cache and image input on), requalified on engine 0.1.4 (commit `5dc1d10c`) with a fresh full gate chain. New in this version: the profile starts with the model card's sampling values for replies that do not think (`temperature` 0.7, `top_p` 0.95, `top_k` 100, `repetition_penalty` 1.03, applied to any field a request leaves out; the card states no thinking-mode set), and structured output (`response_format` `json_schema`) is declared.
  - Gates: all passed. Exactness 68 of 68, including chunked prefill (2,048- and 1,024-token chunks) equal to whole prefill at five prompt lengths up to 261,260 tokens. Context needles 8 of 8 at 130,048 and 261,120 prompt tokens. Vision 3 of 3.
  - Speed on the release binary: 115.7 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, draft on, short context). Prompt speed 2,712 and 1,873 tok/s at 50% and 100% of the window (cold prompts of 131,097 and 260,189 tokens, median of 3 runs). Lowest free memory 42.3 GiB, with no swap. Boot to ready 13.6 s first, 12.3 s on a restart.
  - Q200 183 of 200 (91.5%) with thinking on, greedy, an 8,192-token budget, a client on the same host with two workers: GSM8K 76/80, HumanEval 40/40, IFEval 34/40, hard reasoning 20/20, BFCL hard-20 13/20. Every suite is at or above its floor. v0.1.3 (version 2) measured 111.8 tok/s and 2,669 / 1,848 tok/s, and the same Q200 counts.

- **Nemotron-3.5-Super-VL** (EXL3 3.85 bits per weight, SAGE), version 4: the same pack and single-node profile (`nemotron35-super-vl-single-1m`: one GB10, 1,048,576 tokens, 16 slots, port 9100, speculation, prefix cache and vision on), requalified on engine 0.1.4 (commit `5dc1d10c`) with a fresh full gate chain.
  - Gates: all passed. Exactness 69 of 69, including drafted output equal to serial output and cached equal to cold on a 1,048,260-token prompt, and chunked prefill (512-token chunks) equal to whole prefill at four prompt lengths up to 59,969 tokens. Context needles 16 of 16 at 126,976, 258,048, 520,192 and 1,044,480 prompt tokens. Vision 3 of 3.
  - Speed on the release binary: 51.1 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 871 and 583 tok/s at 50% and 100% of the window (cold prompts of 524,313 and 1,046,622 tokens, about 602 and 1,796 s each, median of 3 runs). Lowest free memory 28.1 GiB over those runs, with no swap.
  - Q200 179 of 200 (89.5%) at reasoning effort `xhigh` with thinking on, greedy, a 32,768-token text budget and 8,192 for BFCL, a client on the same host sending the text suites two requests at a time; 8 text replies ran to the budget and count as incorrect. GSM8K 76/80, HumanEval 40/40, IFEval 28/40, hard reasoning 20/20, BFCL hard-20 15/20, every suite at or above its floor.
  - v0.1.3 (version 3) measured 50.0 tok/s and 861 / 575 tok/s, and the same Q200 total and suite scores with a 65,536-token text budget and the client on another host.

- **Qwen3.8-27B** (EXL3 4.00 bits per weight with the DFlash2 draft pack `r0b0tlab/Qwen3.8-27B-DFlash2-EXL3-4.00bpw`), version 6: the same packs and single-node profile (`qwen38-single-262k`: one GB10, 262,144 tokens, 6 slots, port 8889, speculation, prefix cache and image input on, reasoning effort `low` by default), requalified on engine 0.1.4 (commit `5dc1d10c`) with a fresh full gate chain. New in this version: the profile starts with the model card's sampling values per reply mode (thinking: `temperature` 1.0, `top_p` 0.95, `top_k` 20; thinking off: `temperature` 0.7, `top_p` 0.8, `top_k` 20, `presence_penalty` 1.5; applied to any field a request leaves out), and structured output (`response_format` `json_schema`) is declared.
  - Gates: all passed. Exactness 68 of 68, including chunked prefill (512- and 256-token chunks) equal to whole prefill at five prompt lengths up to 261,249 tokens. Context needles 8 of 8 at 130,048 and 261,120 prompt tokens. Vision 3 of 3.
  - Speed on the release binary: 64.8 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, draft on, short context). Prompt speed 834 and 636 tok/s at 50% and 100% of the window (cold prompts of 131,125 and 260,213 tokens, median of 3 runs). Lowest free memory 34.6 GiB, with no swap. Boot to ready 5.8 s first and on a restart.
  - Q200 188 of 200 (94.0%) at reasoning effort `low`, greedy, a 32,768-token text budget and 8,192 for BFCL, a client on the same host with two workers: GSM8K 79/80, HumanEval 39/40, IFEval 35/40, hard reasoning 20/20, BFCL hard-20 15/20. The floor is 70% in every suite. v0.1.3 (version 5) measured 62.5 tok/s and 839 / 638 tok/s, and the same Q200 counts.

- **Qwen3.8-Flash-Next**, version 5, **serves a new pack**: `r0b0tlab/Qwen3.8-Flash-Next-EXL3-3.67bpw-SAGE-REXL3` (EXL3 3.67 bits per weight, SAGE, revision `8bb1b4d9`), replacing the 3.05 bits-per-weight pack of versions 2 to 4. One GB10, 262,144 tokens, port 8899, prefix cache on, image input off (the engine does not build this model's vision tower). The default choice is now DFlash2 drafting and MTP is opt-in, the reverse of version 4. Both choices were qualified on engine 0.1.4 (commit `5dc1d10c`), each with its own fresh full gate chain and Q200 run. Because the pack, the default and the slot count changed, these figures are not comparable one to one with version 4.
  - **Default choice `qwen38-flash-next-single-262k` (DFlash2 draft pack `r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw`, 16 slots).** All gates passed: exactness 69 of 69, including drafted output equal to serial output and cached equal to cold on a 261,808-token prompt, and chunked prefill (512-token chunks) equal to whole prefill at four prompt lengths up to 60,024 tokens; context needles 8 of 8 at 130,048 and 261,120 prompt tokens.
    - Speed on the release binary: 59.8 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 1,053 and 1,007 tok/s at 50% and 100% of the window (cold prompts of 131,097 and 260,189 tokens, median of 3 runs). Lowest free memory 15.3 GiB, with no swap. Boot to ready 15.2 s first, 14.6 s on a restart.
  - **Opt-in choice `qwen38-flash-next-single-262k-mtp` (the pack's MTP head, 2 slots).** All gates passed: exactness 69 of 69 with the same full-window and chunked cases, and context needles 8 of 8.
    - Speed by the same method: 60.2 tok/s for one stream, and 1,046 / 1,000 tok/s prompt speed. Lowest free memory 36.1 GiB, with no swap. Boot to ready 13.6 s first, 14.4 s on a restart. This choice runs 2 slots; for concurrent serving use the default choice at 16 slots.
  - Q200, each choice at reasoning effort `xhigh` with thinking on, greedy, a 65,536-token text budget and 8,192 for BFCL, a client on the same host with two workers: 181 of 200 (90.5%) for both. GSM8K 75/80, HumanEval 39/40, IFEval 37/40, hard reasoning 20/20, BFCL hard-20 10/20, every suite at or above its floor; 3 text replies ran to the budget and count as incorrect.
  - For reference only, v0.1.3 (version 4, 3.05 bits-per-weight pack, MTP default at 2 slots) measured 71.7 tok/s and 1,135 / 1,061 tok/s, and Q200 185 of 200.

- **Qwen4-35B-A3B** (EXL3 5.89 bits per weight, SAGE; `r0b0tlab/Qwen4-35B-A3B-EXL3-5.89bpw-SAGE-REXL3` at revision `45369cec`, from `Qwen/Qwen4-35B-A3B`), new in this release, version 1: one GB10, 262,144 tokens, 16 slots, port 8965, prefix cache on, default reasoning effort `high`, image input off (the engine does not build this model's vision tower). Two choices, each qualified on engine 0.1.4 (commit `5dc1d10c`) with its own full gate chain and Q200 run: the default `qwen4-35b-a3b-single-262k-mtp` (the pack's MTP head) and the opt-in `qwen4-35b-a3b-single-262k` (the DFlash2 draft pack `r0b0tlab/Qwen4-35B-A3B-DFlash2-EXL3-4.00bpw`).
  - **Default choice `qwen4-35b-a3b-single-262k-mtp`.** All gates passed: exactness 69 of 69, including drafted output equal to serial output and cached equal to cold on a 261,819-token prompt, and chunked prefill (512-token chunks) equal to whole prefill at four prompt lengths up to 60,022 tokens; context needles 8 of 8 at 130,048 and 261,120 prompt tokens.
    - Speed on the release binary: 87.3 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 1,863 and 1,736 tok/s at 50% and 100% of the window (cold prompts of 131,107 and 260,085 tokens, about 70 and 150 s each, median of 3 runs). Lowest free memory 56.8 GiB, with no swap. Boot to ready 5.6 s first, 7.6 s on a restart.
  - **Opt-in choice `qwen4-35b-a3b-single-262k` (DFlash2).** All gates passed, with the same exactness and context cases and counts.
    - Speed by the same method, over 4 runs: 95.4 tok/s for one stream, and 1,874 / 1,745 tok/s prompt speed. Lowest free memory 58.9 GiB; swap use stayed under 2 MiB. Boot to ready 5.6 s first, 7.8 s on a restart.
  - Q200, each choice at reasoning effort `high` with thinking on, greedy, a 65,536-token text budget and 8,192 for BFCL, a client on the same host with two workers: 179 of 200 (89.5%) for both. GSM8K 78/80, HumanEval 40/40, IFEval 28/40, hard reasoning 20/20 (graded by an independent reviewer), BFCL hard-20 13/20; 1 text reply ran to the budget and counts as incorrect. This is the runtime's first version; every suite is at or above the floors in its recipe.

- **RED-SNOW-5.3-Flash two-node** (EXL3 4.91 bits per weight, SAGE), version 3: the same pack (revision `f6b89637`) and two-node profile (`redsnow-tp2-512k`: two GB10s, 524,288 tokens, 1 slot, port 8952, speculative decoding `auto`, pool prefix cache, 2,048-token prefill chunks, image input on), requalified on engine 0.1.4 (commit `5dc1d10c`, `rexl3-serve` `bdb996b3…`, `rexl3-cluster` `ea7502f7…`) with a fresh full gate chain. The profile now declares `json_schema` structured output, which version 2 did not.
  - Gates: all 11 passed with fresh evidence and none carried. Exactness 68 of 68, including chunked prefill equal to whole prefill at prompts up to 522,912 tokens, exact sampling penalties, context needles up to the full window, and vision. A separate full-window check, run outside the sealed receipt on the same servers, also found drafted output equal to serial output and cached equal to cold at the full 524,288-token window.
  - Speed on the release binaries: 34.4 tok/s generation for one stream (median of 3 runs). Prompt speed about 1,097 and 1,010 tok/s at 50% and 100% of the window (median of 3 runs).
  - Q200 with thinking off, greedy, an 8,192-token budget: GSM8K 69/80, HumanEval 39/40, IFEval 30/40, hard reasoning 13/20 (graded by an independent reviewer), BFCL hard-20 8/20. Every suite is at or above its floor.
  - The receipt comes from a second, clean run of the whole chain. The first run on this engine failed two gates because of how it was run, not because of the engine: a quality-eval check sent a request while the context gate was measuring, and a capability gate repeated on the same running server met an image the new image cache had already encoded. Both failed runs are kept with notes; the second run started from fresh servers and passed every gate.


- A daily read-only check, `pack-revisions`, confirms that every pack revision a runtime on `main` pins still exists on Hugging Face, with every locked file at its locked size and, for the large files, its SHA-256. It checks anonymously, as an install does, and names the runtime, pack and revision of any pin that stops resolving, so a rewritten pack repository is caught before a fresh install fails (#128, reported by @Blackwellboy). The two sealed DeepSeek-V4.1 version 1 trees, whose pinned revision is gone, pass only through a reviewed record that the revision their pack sheets name still holds the same files.

- Every asset of a release now gets a signed GitHub artifact attestation. A maintainer runs the new `attest-release` workflow from `main` after publishing; it first checks each published asset's bytes against the digests the reviewed release commit names, then signs those digests. Check a downloaded asset with GitHub CLI 2.51.0 or later: `gh attestation verify <asset> -R REXL3/REXL3 --signer-workflow REXL3/REXL3/.github/workflows/attest-release.yml --source-ref refs/heads/main --deny-self-hosted-runners`. The attestation proves the asset is the one the release names; it does not prove how the engine binaries were built, which happens on maintainer-operated GB10 hosts (docs/RELEASING.md, "Release attestations") (#207).

- The engine source tree on `main` now matches the v0.1.4 engine commit `5dc1d10c4cee1364e7a5d69066777a7d1f6afd0e` (tree `1e8616d08295c114fd486927b720095d88406482`). That tree covers `crates/`, `third_party/`, `testdata/`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `rustfmt.toml`, `.cargo/`, `SOURCE_BUILD.md`, `SOURCE_IDENTITY.json`, `THIRD_PARTY_NOTICES.md`, `tools/switch_registry.json` and the 18 cluster examples under `docs/examples/` that `SOURCE_IDENTITY.json` lists. Every v0.1.4 runtime is sealed on that build. The files are byte-identical to the shared engine-source archive `rexl3-engine-source-0.1.4-5dc1d10c.tar.gz` that the v0.1.4 approvals pin, except that `main` keeps its own `NOTICE` and does not take three files of the export tool. The engine version is 0.1.4, and the workspace gains the `crates/sage` crate (its MIT notice is in `THIRD_PARTY_NOTICES.md`).

- **API key.** `rexl3-serve --api-key-file PATH` makes every route except the health routes need `Authorization: Bearer <key>`; a missing or wrong key gets HTTP 401 `invalid_api_key`. The key file must be readable by its owner only, and the key is never an argument, never logged and not in `/metrics`. The launcher takes the key as the site option `api_key_file` (and `nodes.leader.api_key_file` for a two-node site) and sends it with its own readiness and smoke requests; `status`, `diagnostics` and `print-command` report only `configured` or `none`. `rexl3-router --backend-api-key-file` reads the backends' `/metrics` with the key. The key travels in clear text: on a network you do not control, use an SSH tunnel or a TLS-terminating proxy.
- **Network safety for the HTTP server.** A server bound to a network address refuses to start without an API key unless `--allow-keyless-network-bind` says it is meant to be open (Breaking changes). A loopback server answers only to `Host` names it knows (an IP literal, `localhost`, the machine's own name, or `--allowed-host NAME`), so a web page cannot reach it through the browser by pointing its own name at the machine. A request body that stalls or trickles is cut off with HTTP 408 after `--body-read-timeout` (default 30 s, and at least 256 KiB/s on average after that), releasing its reserved bytes at once.
- **Two-node groups.** A group started by the launcher (`rexl3-cluster up`) proves a per-start group key at the rank rendezvous (boot line `event=tp_auth mode=hmac`), and the leader drops a connection on its tensor-parallel port that has not identified itself as a rank (`event=tp_connection_dropped`) without ending the boot. Frames after the rendezvous are still neither encrypted nor authenticated, so keep the link private. `rexl3-cluster` keeps a group's scripts, pids and logs in a private directory under `$HOME/.local/state/rexl3-cluster/` (Breaking changes), and cluster-file node names, `http_host` and every string are validated when the file is read.
- **Structured output.** `POST /v1/chat/completions` serves `response_format` `{"type": "json_object"}` and `{"type": "json_schema", ...}`. The grammar is enforced token by token in the engine with speculative decoding and the prefix cache on, and the reply is byte-identical to the same request with `"draft": false` or `"prefix_cache": false`. Every runtime choice declares `capabilities.json_schema`. A schema the grammar engine cannot compile, structured output together with tools, and `/v1/completions` with a JSON format are refused with HTTP 400 naming `response_format`.
- **Sampling penalties, exact.** `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` follow vLLM's definitions and ranges, and the reply equals what a sampler over the whole vocabulary gives, drafted or serial, batched or alone, cached or cold. They work together with `response_format`. `GET /v1/models` lists in `sampling` the fields a runtime applies; a runtime that cannot apply a penalty refuses a non-neutral value with HTTP 400 naming the field.
- **Sampling defaults from the model card.** A profile may carry the values its model card recommends with thinking on and with thinking off (`--sampling-defaults`). A chat request that leaves a field out gets the profile's value for the reply's mode, then the pack's `generation_config.json`; a value the request sends always wins. The Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and MiniCPM-V-4.7 entries ship their card values (Breaking changes); `GET /v1/models` reports what applies in `sampling_defaults`.
- **Chat completions accept the `developer` role**, rendered as the `system` message, on every family.
- **An image is encoded once per server, not once per turn.** A repeated image (each turn repeats the history) reuses its encoding, keyed by the SHA-256 of its bytes and the encoder's identity, and takes no image-preparation credit; the answers do not change. `--vision-cache-mib N` (default 256, `0` off) bounds the cache, and four `rexl3_vision_cache_*` metrics report it.
- **With `--spec mtp`, Qwen3.8-Flash-Next and Qwen4 draft with the MTP head for every stream of a concurrent round**, each stream at its own depth, instead of only for a lone stream. Drafts only decide how many rows a verify step carries; committed tokens do not change.
- **`--prefix-cache pool`** (the cache kept in the KV pool's idle pages) is built for Qwen3.8-Flash-Next, Qwen4, dense Qwen3.8, Nemotron and MiniCPM-V-4.7 at any slot count, with snapshot slots scaled to the spare memory the KV pool leaves.
- **Ling-3.1 boots at the widest window that fits** when 262,144 tokens do not fit in the memory free at start, on a 1,024-token grid, and logs `event=boot_window_fit`; `/v1/models` reports the granted window, and the launcher becomes ready with the warning `BOOT_WINDOW_REDUCED`. Below 131,072 tokens it still refuses by name. Ling-3.1 also prefills one `--prefill-chunk` piece a step, so a cancelled or expired request stops at the next piece; the pieces and replies are unchanged.
- **Ling-3.1 prefix snapshots on disk are private** (directory 0700, files 0600, an older directory tightened at start, a linked or foreign directory refused) and are removed at a clean stop.
- **The launcher says more and hashes less.**
  - `./launch.sh doctor` runs every check it can and lists each one; on a terminal it prints a table and a one-line verdict (`--summary` anywhere). Piped output and `--json` are unchanged apart from stderr listing every failure.
  - `start` and `setup` print one timed line per step (host check, model files, download, the server's boot phases, test requests) and where the time went before `READY`.
  - When the server exits before it is ready, `start` gives its exit code or signal and its last `error:` lines. First-run refusals name the cause and the next step (missing engine binary, unsafe state directory, unknown profile, invalid site file, model download, GPU or port busy, readiness timeout). `install-deps` prints each step with its time and keeps the package tools' output in a private log it names on failure.
  - A start with the model already cached hashes it once instead of twice (measured on one GB10, Qwen3.8-27B packs of 16.57 GiB, page cache warm, three runs each: 16.1 s before, 8.1 s after). A first download hashes each file as it arrives instead of re-hashing every earlier file. Every check is still made.
- **Packs validated on the user's own device.** `./launch.sh local add` records a pack made on the device with its local validation receipt and generates a `state: local` profile; `start --local NAME` serves it through the same lifecycle, and the server reports it as `local (receipt sha256:...)`. Release profiles and gates do not count a local pack as validated. `rexl3-serve --capabilities` and `--pack-layout` print what each family serves and how its pack is laid out.
- **Bounded CUDA graph caches** for MiniCPM-V-4.7, Ling-3.1 and Inkling-2 (at most 64 graphs, least recently used dropped). A DeepSeek-V4.1 tree step with several trees verifies each path and no longer fails the batch.
- **Clearer start-up logs.** The server logs what the model's backend supports (`event=backend_caps`), the KV pool it was built over (`event=engine_pools`), and a warning when the native tokenizer is not in use (`event=toks_unavailable`). Nothing they report changes what is served.
- **Admission backfill (opt-in).** `--admission-backfill-rounds N` lets a later request that fits overtake a blocked queue head for N admission rounds, only into room the head does not need. Without the flag admission is strict first-in, first-out, as before. No shipped profile sets it.

- Fixed the governance audit's immutable-releases check to fail closed when the settings response has no boolean `enabled` field (for example `{}` or `"enabled": null`), as its documentation says. Previously only an explicit `"enabled": false` was reported. Covered by a new unit test. Reported and fixed by @Blackwellboy (#182).

- Fixed the governance audit's merged-PR scan stopping early. The pulls listing is sorted by last update, but the scan stopped on the merge date of a page's last PR, so a PR merged long ago and updated recently could end the scan before a later page that still held PRs merged in the 14-day window. It now stops on the update date. Covered by a new unit test. Reported and fixed by @Blackwellboy (#181).

- The `model-completeness` job's time limit went from 15 to 45 minutes. A release pull request re-checks every runtime tree it changes against its dev assets. With the 13 trees in the v0.1.4 release, the asset download took 13 minutes and the check about 3.5 more, so that run was cancelled before it reported. The `verify` job already allows 90 minutes for the same download (#223).

- A model whose pack changed can now hold versions sealed on both packs in its one folder. `MODEL.json` names the new pack's runtime id and describes the new pack; production verification accepts a tree sealed under the earlier id only through its reviewed entry in the new pack-change table (`MODEL_PACK_CHANGES` in `tools/model_layout.py`), and refuses any other mismatch. When the first version on the new pack is promoted, `tools/promote_runtime.py` moves `MODEL.json` to the new id and the new pack's description (metadata copied from the earlier `MODEL.json` is refused) only if nothing else changes and every sealed tree in the folder still matches. The table is not a runtime-id or pack alias: it never lets one pack's evidence, receipts or model lock stand for the other's. This lets Qwen3.8-Flash-Next version 5 (`qwen38-flash-next-sage-rexl3-3.67`, the 3.67 bpw SAGE-REXL3 pack) be promoted beside versions 2 to 4 (`qwen38-flash-next-exl3-3.05`).

- Synced the production release verifier with the v0.1.4 engine commit, so the v0.1.4 approvals verify. A vision-off profile's sealed receipt now carries the profile's vision declaration (its reason) instead of a dated maintainer grant, and production accepts it; receipts sealed before the change still verify with their older record, whose grant fields are no longer checked. The verifier also admits the API key file a two-node leader is started with (only on the leader, only immediately before `--host`, only with an absolute path), and carries a gate across the reviewed DeepSeek-V4.1 pack revision whose files are byte-identical. The runtime template approved for v0.1.4 is added to the template allow-list.

- The release-manifest test suite passes again on main. It had required every released manifest to publish its evidence archives, but v0.1.3 keeps them on the development release with `"evidence_assets": "dev-release"`. The test now expects publication exactly when that switch is absent (#197).

- **Drafted replies that end on a `stop` string or a closed tool-call block report the serial path's token count.** A drafted round commits several tokens at once. When a reply ended inside such a round, its text was cut at the right place, but `usage.completion_tokens`, `total_tokens`, `reasoning_tokens` and `return_token_ids` still counted the whole round, up to seven tokens past the end. A drafted reply now reports exactly what the same request with `"draft": false` reports, on every family. Reported by @justincasey (#196).
- **Ling-3.1 replies stay correct after a `prompt_logprobs` request.** On v0.1.3, a `/v1/completions` request with `prompt_logprobs` used the decode top-k's per-row counters as scratch. Every later request on the same server could then get a wrong first token, and with the MTP drafter on (the shipped profile) drafted replies stopped matching the serial reply, until the server restarted. The readout now uses its own part of the buffer. A server that never served a readout was not affected.
- **`--kv-dtype` is checked against the model family that serves.** A value the family does not implement used to be accepted and ignored: `--kv-dtype int8` on DeepSeek-V4.1 served the `q4` cache and reported `kvi8q4` in `system_fingerprint`. It is now refused at start, by name, with the values the family accepts, and `system_fingerprint` names the serving family's format only. No shipped profile changes. Reported by @Weschera (#111).
- **Malformed model configs are refused at load instead of being served wrongly or panicking.** A DeepSeek-V4.1 `compress_ratios` entry other than 0, 1 or 2 is refused with its index (reported by @Blackwellboy, #157). A GLM-5.3 attention shape the kernels are not built for is refused with the shape found and the shape supported (found while reviewing #172). A Nemotron shard index that names anything but a plain `.safetensors` file of the model folder is refused before any file is opened. The shipped packs load as before.
- **MoE and top-k launchers refuse shapes past their kernels' limits, and decode MoE routes past 768 entries spill to a workspace.** The prefill MoE launchers refuse more than 512 routed experts, Ling's fused top-k more than 64 rows, and the Nemotron router and projection launchers a list or ticket capacity shorter than the kernels write. The decode MoE launchers now route more than 768 entries through a workspace, checked bit for bit against the shared-memory route; Ling keeps its 768-entry limit and refuses past it. Every shipped profile is inside these limits, so no reply changes. The Ling cases were reported by @Blackwellboy (#178).
- **Build: kernels and objects are rebuilt when their inputs change.** `gb-cuda` reruns when `CUDA_PATH` changes, a kernel that includes another `.cu` file is rebuilt when the included file changes (a test now pins it; reported by @justincasey, #141), and the quantizer crate's kernels are rebuilt when `GB_CUDA_ARCH` changes (reported by @Blackwellboy, #156). The compiled serving kernels and the kernel hash are unchanged.
- **A refused boot is reported as a refusal, not a panic.** The server prints `error: cannot start the engine: ...` once and logs `event=engine_failed panicked=false boot_refused=true`. The exit status is still 101.
- **A SIGTERM while the weights load no longer aborts the server.** A load still running at the end of `--shutdown-grace` is no longer waited for: the server logs `event=shutdown_load_unjoined` and exits 0, instead of being aborted by the shutdown watchdog.
- **A large `response_format` `json_schema` no longer aborts the server.** The grammar compiles on a thread with a 256 MiB stack, and a schema that compiles but cannot be decoded is refused with HTTP 400 naming `response_format` before the request is queued, instead of an HTTP 500 at the first step.
- **A chat template that never finishes is stopped.** Rendering is bounded to 50,000,000 steps; such a template ends with `chat template failed: ... step budget` (HTTP 400, or a boot error) instead of holding one of the server's preparation places. The shipped templates render far inside the budget.
- **An empty `messages` list gets the same HTTP 400** (`param` `messages`) on every family and both chat routes, from the server's own validation.
- **DeepSeek-V4.1 answers HTTP 413** for a chat prompt past the rendered-prompt byte limit, as every other family does (it was 400).
- **Reasoning and tool-call splits survive `skip_special_tokens=true`.** With a pack whose tokenizer marks `</think>`, `<tool_call>` and `</tool_call>` special, the decoder dropped them before the splitters saw them, so `content` came back empty and the answer sat in `reasoning_content`.
- **A constrained greedy request on Qwen3.8-Flash-Next and Qwen4 commits its best allowed token** (the highest-logit allowed token, not the lowest-id one, when the constraint refuses the argmax).
- **DeepSeek-V4.1: an image fills its whole span in the prompt.** The span now includes its start, row-separator and end positions, which used to overwrite the chat tokens after the image. DeepSeek-V4.1 still ships with images off (Known issues).
- **The download steps in each bundle's `README.md` work against a published release.** They fetch `<runtime-id>-v<N>-approval.json` and the bundle with `curl` (no GitHub login), fetch each engine binary the approval names, and check every size and SHA-256 before `bundle/` is created.

- The `verify` job's time limit went from 30 to 90 minutes. Each push to `main` re-verifies every runtime tree against its dev assets. With the 25 trees on main since v0.1.3, the asset download alone took 25 minutes, so that run was cancelled before it reached the tests. Pull-request runs skip unchanged trees and are unaffected (#198).

- Models: glm-5.3/glm-5.3-flash v4, glm-5.3/glm-5.3-flash-tp2 v3, nemotron-3.5/nemotron-3.5-super-vl v4, ling-3.1/ling-3.1-flash-1019 v3, qwen3.8/cyber-frost-3.8 v2, inkling-2/inkling-2-mini v1, qwen4/qwen4-35b-a3b v1, qwen3.8/qwen3.8-flash-next v5, minicpm-v-4.7/minicpm-v-4.7-35b-a3b v3, qwen3.8/qwen3.8-27b v6, deepseek-v4.1/deepseek-v4.1-flash-1017 v3, deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 v3, glm-5.3/red-snow-5.3-flash-tp2 v3.

## [v0.1.3] - 2026-11-23

- v0.1.3 is a fix release. Every runtime choice of v0.1.1 and v0.1.2 was qualified again, with a fresh full gate chain, on one engine build: engine 0.1.3, engine commit `0c8bc43c`, release binary `rexl3-serve` sha256 `bd77b147…`. No gate result is carried from an earlier engine.
- It ships the fixes for the tester reports listed under Bug fixes: driver and NCCL updates no longer stop an install, the two-node DeepSeek-V4.1 rank check passes, fresh DeepSeek-V4.1 downloads work again, and launcher stops are clean.
- Ling-3.1-Flash-1019 now thinks by default, so a request that names no thinking setting gets a clean answer.
- The known issues listed below replace the "None" of the v0.1.2 notes.
- Every qualification chain ran on the same published release binary, and each seal is verified again by a second maintainer before publication.

- **CYBER-FROST-3.8** (EXL3 3.35 bits per weight, SAGE; the Qwen3.8-Flash-Next architecture), new in this release, version 1 (`cyberfrost-3.8-single-262k`: one GB10, 262,144 tokens, 2 slots, port 8899, MTP speculation and prefix cache on, image input off), qualified on engine 0.1.3 with a full gate chain. It pins pack `vcruz305/CYBER-FROST-3.8-SAGE-REXL3-3.35bpw` at revision `33be4227`.
  - Gates: all passed. Exactness 68 of 68, including chunked prefill equal to whole prefill at five prompt lengths up to 261,120 tokens, with 256- and 512-token chunks. Context needles 8 of 8 at 131,072 and 262,144 tokens.
  - Speed on the release binary: 63.0 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 1,146 and 1,105 tok/s at 50% and 100% of the window (cold prompts, median of 3 runs). Lowest free memory 36.4 GiB during those runs, with no swap. Boot to ready took 14.4 s on the first boot and 13.6 s on a restart.
  - Q200 178 of 200 (89.0%) at reasoning effort `xhigh`, greedy, a 65,536-token text budget and 8,192 for BFCL, one client worker on another host. 6 text replies ran to the budget with no answer and count as incorrect. GSM8K 77/80, HumanEval 39/40, IFEval 34/40, hard reasoning 19/20, BFCL hard-20 9/20.
  - This is the runtime's first version. Its floors were set from this run at two cases below each suite's score. Hard reasoning was graded by an independent reviewer, who passed four answers that give the correct value without working, because those questions ask only for the value. The Q200 run and its requirements file use a later revision of the evaluation tools; the engine and the binary are those of the v0.1.3 engine commit `0c8bc43c`.
  - One qualifier row was rerun with a corrected probe: prefix cache, cold versus warm. The probe gave the reply 32 tokens, which this model, thinking by default in this profile, spends inside its reasoning, so the first attempt failed. The earlier attempts of that row, the failed one included, are kept in the sealed evidence.
  - The runtime's `profile.json` also lists the opt-in choice `cyberfrost-3.8-dflash-single-262k`, which is **not part of v0.1.3**. Its DFlash2 draft was trained for Qwen3.8-Flash-Next, not this model, and on Qwen3.8-Flash-Next it is not faster than MTP (69.5 against 71.7 tok/s in this release's runs, above). Use the default choice.

- **DeepSeek-V4.1-Flash-1017** (EXL3 1.55 bits per weight, SAGE) on two GB10 nodes, version 2 (`dsv41-tp2-1m`: tensor parallel, the full 1,048,576-token window, 1 slot, q4 KV cache, speculative decoding and prefix cache on, image input off, port 8940), requalified on engine 0.1.3 with a fresh full gate chain. It pins pack revision `c40cf25c` (#128), and two-node `verify` and `start` no longer refuse its ranks (#109).
  - Gates: all passed. Exactness 68 of 68, including chunked prefill equal to whole prefill on a prompt near the full window. Context needles 16 of 16 at 131,072 to 1,048,576 tokens.
  - Speed on the release binary (two GB10s): 37.3 tok/s generation for one stream (median of 3 runs, each the median of 5 replies of 256 tokens, short context). Prompt speed 897 tok/s at 50% and 554 tok/s at 100% of the window (cold prompts, median of 3 runs).
  - Q200 182 of 200 (91.0%) with reasoning effort off, greedy, a 32,768-token budget, one client worker remote from the leader; 7 text replies ran to the budget and count as incorrect. GSM8K 78/80, HumanEval 40/40, IFEval 35/40, hard reasoning 16/20, BFCL hard-20 13/20, every suite at or above the version 1 floors. v0.1.1 measured 37.2 tok/s and 898 / 554 tok/s with the same Q200 total.

- **DeepSeek-V4.1-Flash-1017** (EXL3 1.55 bits per weight, SAGE) on one GB10, version 2 (`dsv41-single-262k`: 262,144 tokens, 1 slot, q4 KV cache, port 8940, speculative decoding and prefix cache on, image input off), requalified on engine 0.1.3 with a fresh full gate chain. Version 1 shipped in v0.1.0. It pins pack revision `c40cf25c` (#128).
  - Gates: all passed. Exactness 68 of 68, including chunked prefill equal to whole prefill at five prompt lengths up to 261,120 tokens, with 128- and 256-token chunks. Context needles 8 of 8 at 131,072 and 262,144 tokens.
  - Speed on the release binary: 29.5 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 1,279 and 1,034 tok/s at 50% and 100% of the window (cold prompts, median of 3 runs). Lowest free memory 2.57 GiB during those runs, with no swap, and 1.24 GiB over the whole qualification (on full-window prompts). Run nothing else on the host.
  - Q200 182 of 200 (91.0%) with reasoning effort off, greedy, an 8,192-token budget for text and BFCL, one client worker on another host; 7 text replies ran to the budget and count as incorrect. GSM8K 78/80, HumanEval 40/40, IFEval 35/40, hard reasoning 16/20, BFCL hard-20 13/20. Every suite is at or above the floors sealed for version 1; hard reasoning is exactly at its floor, and its 4 misses are replies that ran to the budget.
  - v0.1.0 measured 29.6 tok/s and 1,274 / 1,034 tok/s, with the same Q200 scores in every suite.

- **GLM-5.3-Flash** (EXL3 2.25 bits per weight, SAGE) on two GB10 nodes, version 2 (`glm53-flash-tp2-1m`: tensor parallel, the full 1,048,576-token window, 1 slot, port 8950, speculation, prefix cache and image input on), requalified on engine 0.1.3 with a fresh full gate chain.
  - Gates: all passed. Exactness 68 of 68, including chunked prefill equal to whole prefill on a 1,047,682-token prompt. Context needles 16 of 16 at 131,072 to 1,048,576 tokens. An extra full-window check also passed: drafted output equal to serial output, and cached equal to cold, at 1,048,576 tokens.
  - Speed on the release binary (two GB10s): 56.6 tok/s generation for one stream (median of 3 runs, each the median of 5 replies of 256 tokens, short context). Prompt speed 1,139 tok/s at 50% and 985 tok/s at 100% of the window (cold prompts, median of 3 runs).
  - Q200 184 of 200 (92.0%) at reasoning effort `xhigh`, greedy, with a 65,536-token text budget and 8,192 for BFCL. One client worker ran remote from the leader. 3 text replies ran to the budget and count as incorrect. GSM8K 77/80, HumanEval 39/40, IFEval 37/40, hard reasoning 19/20, BFCL hard-20 12/20. Every suite is at or above the floors sealed for version 1.
  - v0.1.1 measured 56.8 tok/s and 1,133 / 980 tok/s, with the same Q200 total.

- **GLM-5.3-Flash** (EXL3 2.25 bits per weight, SAGE) on one GB10, version 3 (`glm53-flash-single`: 262,144 tokens, 1 slot, port 8950, speculation, prefix cache and image input on), requalified on engine 0.1.3 with a fresh full gate chain. Only this default choice is part of v0.1.3. The opt-in choice `glm53-flash-2.48-dflash-single` (a 2.48 bits-per-weight pack with a DFlash2 draft), which the runtime's `profile.json` also lists, is not release-qualified and is not part of v0.1.3; its `KNOWN_ISSUES.md` says so.
  - Gates: all passed. Exactness 69 of 69, including drafted output equal to serial output and cached equal to cold on a 261,838-token prompt, and chunked prefill (512-token chunks) equal to whole prefill at four prompt lengths up to 60,000 tokens. Context needles 8 of 8 at 126,976 and 258,048 prompt tokens. Vision 3 of 3.
  - Speed on the release binary: 39.8 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 968 tok/s at 50% and 976 tok/s at 100% of the window (prompts of about 131,000 and 258,000 tokens, cold, median of 3 runs). Lowest free memory 11.2 GiB over the qualification's baseline runs, with no swap.
  - Q200 183 of 200 (91.5%) at reasoning effort `xhigh`, greedy, with a 65,536-token text budget and 8,192 for BFCL, one client worker on the same host. 3 text replies ran to the budget and count as incorrect. GSM8K 77/80, HumanEval 39/40, IFEval 37/40, hard reasoning 18/20, BFCL hard-20 12/20. Every suite is at or above the floors sealed for this pack.
  - v0.1.1 (version 2) measured 38.9 tok/s and 997 / 994 tok/s; its Q200 scores were carried from version 1 and differ from this run only in hard reasoning (19/20).

- **Ling-3.1-Flash-1019** (EXL3 1.51 bits per weight, SAGE), version 2: the same pack and single-node profile (`ling31-single-262k`: one GB10, 262,144 tokens, 1 slot, port 8889, speculative decoding with the pack's MTP head, prefix cache on, text only), requalified on engine 0.1.3 with a fresh full gate chain. It now thinks by default and plans its boot from exact free memory (see the upgrade notes).
  - Gates: all passed. Exactness 68 of 68, including chunked prefill equal to whole prefill up to a 261,120-token prompt. Context needles 8 of 8 at 131,072 and 262,144 tokens.
  - Speed on the release binary: 30.8 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 325 and 217 tok/s at 50% and 100% of the window (cold prompts, median of 3 runs).
  - Memory during those runs: lowest free memory 2.3 GiB, and up to 0.12 GiB of swap used. Start this profile on an idle host.
  - Q200 179 of 200 (89.5%) with thinking on, a 32,768-token budget, one client worker on another host; 8 text replies ran to the budget and count as incorrect. GSM8K 75/80, HumanEval 40/40, IFEval 32/40, hard reasoning 20/20, BFCL hard-20 12/20, every suite at or above the floors sealed for version 1.
  - The Q200 summary was rebuilt from the run's stored rows with a later revision of the scoring tool, which counts an answer cut off at the budget as incorrect, as for every other runtime. The engine, the binary and the converter are those of the v0.1.3 engine commit `0c8bc43c`.
  - v0.1.1 measured 27.1 tok/s and 341.8 / 223.3 tok/s.

- **MiniCPM-V-4.7-35B-A3B** (EXL3 6.08 bits per weight, SAGE, with a DSpark draft pack), version 2: the same packs and single-node profile (`minicpmv47-single-262k`: one GB10, 262,144 tokens, 4 slots, port 8889, speculation, prefix cache and image input on), requalified on engine 0.1.3 with a fresh full gate chain.
  - Gates: all passed. Exactness 68 of 68, including chunked prefill equal to whole prefill up to a 261,120-token prompt. Context needles 8 of 8.
  - Speed on the release binary: 111.8 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, draft on, short context). Prompt speed 2,669 and 1,848 tok/s at 50% and 100% of the window (cold prompts, median of 3 runs). Lowest free memory 41.3 GiB, with no swap.
  - Q200 183 of 200 (91.5%) with thinking on, greedy, an 8,192-token budget, a client on the same host sending the text suites two requests at a time: GSM8K 76/80, HumanEval 40/40, IFEval 34/40, hard reasoning 20/20, BFCL hard-20 13/20. Every suite is at or above the floors sealed for version 1. v0.1.1 measured 112.2 tok/s and 2,706 / 1,884 tok/s.

- **Nemotron-3.5-Super-VL** (EXL3 3.85 bits per weight, SAGE), version 3: the same pack and single-node profile (`nemotron35-super-vl-single-1m`: one GB10, 1,048,576 tokens, 16 slots, port 9100, speculation, prefix cache and vision on), requalified on engine 0.1.3 with a fresh full gate chain. Context and quality, which version 2 carried from version 1, were measured again.
  - Gates: all passed. Exactness 68 of 68, including chunked prefill equal to whole prefill on a prompt near the full window. Context needles 16 of 16 at 131,072 to 1,048,576 tokens.
  - Speed on the release binary: 50.0 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 861 and 575 tok/s at 50% and 100% of the window (cold prompts, median of 3 runs). Lowest free memory 26.9 GiB, with no swap.
  - Q200 179 of 200 (89.5%) at reasoning effort `xhigh`, greedy, a 65,536-token text budget and 8,192 for BFCL, a client on another host sending the text suites two requests at a time; 8 text replies ran to the budget and count as incorrect. GSM8K 76/80, HumanEval 40/40, IFEval 28/40, hard reasoning 20/20, BFCL hard-20 15/20, every suite at or above the floors sealed for version 2.
  - v0.1.1 measured 50.1 tok/s and 881 / 589 tok/s.

- **Qwen3.8-27B** (EXL3 4.00 bits per weight with a DFlash2 draft pack), version 5: the same packs and single-node profile (`qwen38-single-262k`: one GB10, 262,144 tokens, 6 slots, port 8889, speculation and prefix cache on, vision on), requalified on engine 0.1.3 with a fresh full gate chain.
  - Gates: all passed. Exactness 68 of 68, including chunked prefill equal to whole prefill at five prompt lengths up to 261,120 tokens, with 256- and 512-token chunks. Context needles 8 of 8 at 131,072 and 262,144 tokens.
  - Speed on the release binary: 62.5 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 839 and 638 tok/s at 50% and 100% of the window (cold prompts, median of 3 runs). No swap during those runs.
  - Q200 188 of 200 (94.0%) at reasoning effort `low`, greedy, a 32,768-token text budget and 8,192 for BFCL, a client on the same host sending the text suites two requests at a time: GSM8K 79/80, HumanEval 39/40, IFEval 35/40, hard reasoning 20/20, BFCL hard-20 15/20. The floor is the sealed 70% in every suite. v0.1.1 measured 62.2 tok/s and 836 / 635 tok/s.

- **Qwen3.8-Flash-Next** (EXL3 3.05 bits per weight), version 4, one GB10, 262,144 tokens, 2 slots, port 8899, prefix cache on, image input off under the existing exception. Both choices were requalified on engine 0.1.3, each with its own fresh full gate chain and Q200 run.
  - **Default choice `qwen38-flash-next-single-262k` (MTP speculation).** All gates passed: exactness 68 of 68, including chunked prefill equal to whole prefill up to a 261,120-token prompt, and context needles 8 of 8.
    - Speed on the release binary: 71.7 tok/s generation for one stream (median of 3 runs, each the median of 5 streamed replies of 256 tokens, short context). Prompt speed 1,135 and 1,061 tok/s at 50% and 100% of the window (cold prompts, median of 3 runs). Lowest free memory 26.8 GiB, with no swap.
  - **Opt-in choice `qwen38-flash-next-single-262k-draft` (DFlash2 draft pack `r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw`).** All gates passed: exactness 68 of 68 and context needles 8 of 8.
    - Speed by the same method: 69.5 tok/s for one stream, and 1,166 / 1,098 tok/s prompt speed. Lowest free memory 30.2 GiB, with no swap.
  - Q200, each choice at reasoning effort `xhigh`, greedy, a 65,536-token text budget and 8,192 for BFCL, one client worker on the same host: 185 of 200 (92.5%) for both. GSM8K 78/80, HumanEval 40/40, IFEval 38/40, hard reasoning 20/20, BFCL hard-20 9/20. That is every suite at or above the floors sealed for version 3; 1 text reply ran to the budget and counts as incorrect.
  - The decode, prefill and graph-cache changes listed under New features and Bug fixes are in this version. v0.1.1 measured 69.5 tok/s and 1,047 / 996 tok/s for the default choice, and 63.0 tok/s and 1,027 / 979 tok/s for the drafting choice.

- **RED-SNOW-5.3-Flash** (EXL3 4.91 bits per weight, SAGE; a GLM-5.3-Flash derivative) on two GB10 nodes, version 2 (`redsnow-tp2-512k`: tensor parallel, 524,288-token window, 1 slot, port 8952, speculation with the pack's MTP layer, pool-page prefix cache and image input on), requalified on engine 0.1.3 with a fresh full gate chain. Context and quality, which version 1 carried from the previous engine build under a bit-identity record, were measured again.
  - Gates: all passed. Exactness 68 of 68, including chunked prefill equal to whole prefill on a 522,912-token prompt. Context needles 12 of 12 at 131,072, 262,144 and 524,288 tokens.
  - Speed on the release binary (two GB10s): 34.4 tok/s generation for one stream (median of 3 runs, each the median of 5 replies of 256 tokens, MTP on, short context). Prompt speed 1,103 tok/s at 50% and 1,017 tok/s at 100% of the window (cold prompts, median of 3 runs).
  - Q200 161 of 200 (80.5%) with thinking off, greedy, an 8,192-token budget for text and BFCL. One client worker ran remote from the leader, and no text reply ran to the budget. GSM8K 69/80, HumanEval 39/40, IFEval 30/40, hard reasoning 15/20, BFCL hard-20 8/20. Every suite is at or above the floors sealed for version 1, and the total is above its 80% bar.
  - v0.1.1 measured 34.5 tok/s and 1,097 / 1,014 tok/s, with Q200 160 of 200.


- Added an opt-in release manifest key, `"evidence_assets": "dev-release"`, for a release whose qualification evidence archives stay on the development release because the raw run files in them include host details. With the key, `tools/cut_release.py` still downloads every model's evidence archive and verifies it against the sealed approval, and a missing or altered archive still refuses the cut, but the archive is not uploaded and is not part of the expected asset set for `--publish` and `--verify`. The release notes then give each archive's name, sha256 and size from the sealed approval and state that it is not a release asset. No approval, registry anchor or promoted tree changes, and a manifest without the key behaves exactly as before, so `v0.1.0` to `v0.1.2` verify as published. See docs/RELEASING.md, "Evidence archives kept on the development release".

- The engine source tree on `main` now matches the v0.1.3 engine commit `0c8bc43cf37318210544cd54da80b5b0bb6ccd76` (tree `5776f1387f040f3c0762c42dc33214512e1194db`). That tree covers `crates/`, `third_party/`, `testdata/`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `rustfmt.toml`, `.cargo/`, `SOURCE_BUILD.md`, `SOURCE_IDENTITY.json`, `THIRD_PARTY_NOTICES.md`, `tools/switch_registry.json` and the 18 cluster examples under `docs/examples/` that `SOURCE_IDENTITY.json` lists. Every v0.1.3 runtime is sealed on that build. The files are byte-identical to the shared engine-source archive `rexl3-engine-source-0.1.3-0c8bc43c.tar.gz` that the v0.1.3 approvals pin, except that `main` keeps its own `NOTICE` and does not take three files of the export tool.

- **Host packages are checked by known-working versions.** Each runtime's dependency lock states a tested floor and the versions the release was qualified on for `cuda-cudart-13-0`, `libcublas-13-0`, and `libnccl2` in the two-node runtimes.
  - A later version of the same major version is accepted with `DEPENDENCY_NOT_YET_QUALIFIED` instead of being refused, so a routine `apt upgrade` (for example `libnccl2` 2.30.7 to 2.32.6) no longer stops `doctor`, `install-deps` or the two-node launcher.
  - The CUDA runtime, driver CUDA version and cuBLAS reported by `rexl3-serve --version` are judged the same way (`NATIVE_NOT_YET_QUALIFIED`); the binary's own build identity stays exact.
  - A package on `apt-mark hold` reads as installed.
  - Two-node profiles still refuse nodes whose versions differ from each other.
  - Still refused, with what to do in the message: a version below its tested floor, another major version, an NCCL build for another CUDA major version, and an Ubuntu release other than 24.04.
  - `doctor` reports `host_policy`, `dependency_qualification` and `host_versions`.
- **A pending restart is a warning (`REBOOT_PENDING`), not a stop.** A driver upgraded without a restart is refused by name (`DRIVER_MODULE_MISMATCH`).
- **Reproducible engine build.** `cargo build --release --locked` of one commit gives byte-identical `rexl3-serve`, `rexl3-cluster`, `rexl3-router`, `exl3-inspect` and `rexl3-quant` in any directory, for any user, from an empty or a used target directory, when the Rust, CUDA and host compiler versions match. The nodes of a cluster may each build their own binaries; `rexl3-cluster check` compares their sha256 as before. `docs/REPRODUCIBLE_BUILDS.md` lists what must match. The v0.1.3 release binary was built independently on more than one host, with identical bytes.
- **Qwen3.8-Flash-Next decode and prefill.** Decode windows of one to four rows stage only the window's rows for the MoE gate/up, which fits two CTAs per SM. Measured on one GB10 with the shipped argv, 512-token greedy answers at 39-, 4,026- and 35,708-token prompts: decode +0.6 to +0.8% with MTP and +2.9 to +4.0% without speculation. Prefill reads the next chunk's n-gram table pages ahead and runs the routed-expert GEMMs as ring-fed launches. Output bits are unchanged.
- **GLM-5.3-Flash DFlash2 draft licence.** The draft role of the GLM-5.3-Flash lock pins `incoai/GLM-5.3-Flash-DFlash2` at its Apache-2.0 revision `6cc6c481`. The files are the same as the earlier revision, so the locked hashes are unchanged, and the runtime's notices state the Apache-2.0 licence.
- **Prompt log-probabilities on more models.** `/v1/completions` with `prompt_logprobs: k` (0 to 20) runs one teacher-forced pass over the prompt and returns each prompt token's log-probability and the `k` most likely tokens at that position. It was served for DeepSeek-V4.1 only. It is now also served for Qwen3.8-27B, Qwen3.8-Flash-Next, MiniCPM-V-4.7 (text prompts), Ling-3.1-Flash-1019 and Nemotron-3.5-Super-VL, all on one node. Other models refuse it by name, and chat completions do not take it. `docs/REQUEST_CONTRACT.md` in the engine source gives the response shape.
- **DeepSeek-V4.1 `fp16` KV prefill (#110, still open).** The `fp16` index-score kernel is vectorized, with served outputs unchanged. Measured in the review of the change, on a development build and not on the release binary: one GB10, the `dsv41-single-262k` argv and environment with `--kv-dtype fp16` and `--prefix-cache off`, a 33,015-token prompt, median of 3 runs, prompt tokens divided by time to first token. `fp16` prefill was 1,293 tok/s, against 653 tok/s before the change and 1,451 tok/s for `q4` on the same host and build, so part of the gap remains. No shipped profile uses `fp16`, and this release does not qualify it (see Known issues). Reported by @Weschera.
- **DeepSeek-V4.1 image rows (#112, still open).** Image rows now select the vision-language router bias instead of the text-row bias. This does not resolve the report: image input stays off in both DeepSeek-V4.1 profiles (see Known issues). Reported by @Weschera, with a cross-family control from @ExileAI.
- **GLM two-node split `lm-held`, opt-in.** The engine gains a tensor-parallel split in which each rank holds only its vocabulary half of the output head instead of the whole head. No shipped profile turns it on. It is our own implementation, motivated by @justincasey's two-node RED-SNOW-5.3-Flash patch and measurements in #95.
- Discrete GPU memory planning, half-bit EXL3 loading and cache page eviction.
- Ada (sm_89) groundwork: PDL instructions guarded to sm_90 and later, sm_89 EXL3 plans included, and the Ada prefill fallback and capability caches hardened. Ada is not qualified for v0.1.3.
- Flash-Next HCG, HCX and QSA kernels use L2 tiling and shared KV.
- Owned-MoE collectives compacted, and NCCL scatter-gather used.
- DFlash2 absorb uploads are ordered on model streams.

- Fixed the release-cut verification to fetch a newly uploaded draft by its release ID before publication, avoiding GitHub's 404 response for draft lookups by tag. This keeps the maintainer release ceremony from stopping after assets have uploaded successfully. Validated against a simulated API; no live release was created or modified. (PR #171)

- Fixed the promotion verifier refusing an approval whose qualification receipt keeps a superseded attempt. When the qualifier reruns a row because its probe changed, it keeps the earlier attempt and its files in the sealed evidence. The verifier now checks that history (each attempt's bytes, the archive, and that a rerun uses a different probe and passes) and expects those files in the evidence asset, as the sealer does. Receipts without a superseded attempt verify as before. (PR #190)

- **Install on an up-to-date DGX Spark (#109).** Runtimes no longer pin one NVIDIA driver package that Ubuntu has since withdrawn. Any 580-branch build from 580.142 is accepted. Builds after 580.178.04, the highest this release was qualified on, print `DRIVER_NOT_YET_QUALIFIED` and continue. The installer keeps an accepted driver, and when the package it would propose is gone it stops by name (`DRIVER_PACKAGE_UNAVAILABLE`) instead of failing inside `apt-get`. Reported by @Weschera and confirmed by @ExileAI.
- **Two-node DeepSeek-V4.1 refused every rank (#109).** Attested two-node `verify`, `prepare` and `start` read each rank's `rexl3-serve --version` without the profile environment, as the sealed identity does. `dsv41-tp2-1m` sets `REXL3_DSV41_KV=q4`, which changed the reported fingerprint, so every rank failed with `NATIVE_VERSION_MISMATCH`. Reported by @Weschera.
- **Fresh DeepSeek-V4.1 downloads (#128).** Both DeepSeek-V4.1 runtimes pin pack revision `c40cf25cc3148bae95ac27483505c883840bf8a7` in place of `cba79c67`, which no longer exists on Hugging Face. All 24 locked files have the same sizes and SHA-256 at both revisions. Reported by @Blackwellboy.
- **The launcher stop cut active streams (#155).** The single-node launcher waits 12 seconds after SIGTERM before it escalates, which covers the engine's graceful stop and its watchdog. If escalation is needed, `stop` reports `STOPPED_FORCED`, exits 24 and records `forced_stop: true` instead of claiming a clean stop. Reported by @NeoAiLabs.
- **Engine build tracking (#156).** CUDA objects are rebuilt when `REXL3_CUDA_ARCH`, the nvcc flags or the CUDA toolkit change, and an interrupted switch can no longer leave a valid-looking build stamp beside stale objects. The vendored tokenizer objects are rebuilt when one of their headers or sources changes. Reported and tested by @Blackwellboy.
- **Malformed model configs (#157)** are refused with a clear error instead of a panic or silent acceptance. Reported by @Blackwellboy.
- **Engine and cluster edge cases (#158):** the TP balancer honours its sweep budget, GLM's MTP debug tail is bounded, truncated `.npy` headers are refused without a panic, and an SSH timeout keeps its output. The `cut_release` part shipped earlier. Reported by @Blackwellboy.
- **RoCE transport (#159):** a failed `start()` leaves the transport retryable instead of marking it started. Reported by @Blackwellboy.
- **Steering overlay loader (#161).** A direction whose width differs from the model's hidden width is refused, naming both widths; the old check compared the length with itself. A cut or malformed overlay file is refused with an error that names the file, instead of a panic. The overlay inflater's fixed-Huffman distance code 0 is corrected. `--intervention` itself is now refused at startup, because no forward pass in this build applies an overlay (see the upgrade notes). No shipped profile passes the flag. Reported by @Blackwellboy.
- **Ling-3.1-Flash-1019 prefill state (#176).** The fused KDA prefill kernel flipped a slot's state parity while other blocks of the same launch could still read it. Now and then one head of one layer was left with another state, and the reply after that prefill could differ between two runs of the same request. The parity now flips only after every block has read it. A run that did not hit the race gives the same bits as before. Found in our own testing; @Blackwellboy reported the same race from the v0.1.1 source.
- **DeepSeek-V4.1 KV documentation (#111):** this model implements `q4` and `fp16` caches only. `--kv-dtype int8` is not a third format: it runs the `q4` cache without an error, which is why `int8` and `q4` measured the same. Reported by @Weschera.
- **DeepSeek-V4.1 decode MoE top-p documentation (#160):** the engine's comment now states the real default, 1.0 (no pruning), and the 16-row cutoff. Nothing changes at run time: both profiles set 1.0. Reported by @Blackwellboy.
- **Qwen3.8-Flash-Next graph caches (#141):** the window and draft-chain CUDA-graph caches are bounded (least recently used, 128 window graphs and 64 chain graphs). An evicted shape is captured again to the same bits, so long sessions with many shapes no longer grow device memory. Reported by @justincasey, whose patch and measurements were the reference for this fix; the patch itself is not part of this release.
- **Ling-3.1-Flash-1019 prefix snapshots** are written to disk with direct I/O instead of through the page cache, to keep snapshot writes from pushing the serving process's memory into swap.
- **DeepSeek-V4.1 tool calls under `stop`:** a reply that ends at a DSML tool-calls block keeps its last text when the request carries a `stop` list.
- **Chat completions accept `parallel_tool_calls`.** Some client libraries add the field on their own; it was refused with HTTP 400. `true`, null or absent serve the reply as before, and `false` ends the reply at its first complete tool call.

- Models: qwen3.8/qwen3.8-27b v5, qwen3.8/qwen3.8-flash-next v4, qwen3.8/cyber-frost-3.8 v1, glm-5.3/glm-5.3-flash v3, glm-5.3/glm-5.3-flash-tp2 v2, glm-5.3/red-snow-5.3-flash-tp2 v2, nemotron-3.5/nemotron-3.5-super-vl v3, minicpm-v-4.7/minicpm-v-4.7-35b-a3b v2, deepseek-v4.1/deepseek-v4.1-flash-1017 v2, deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 v2, ling-3.1/ling-3.1-flash-1019 v2.

## [v0.1.2] - 2026-11-15

- Deduplicated packaging over the nine unchanged `v0.1.1` runtime seals on engine `75031112`, reducing release assets from 47 to 39.
- Corrected third-party license attributions and notice files across runtime templates (#164, #165, #166).
- Unified single-PR release promotion and `uploads.github.com` asset uploads (#154, #163, #167).
- Hardened `cut_release.py` immutable-releases enforcement (#162).
- Published shared engine corresponding source once while retaining per-seal digest and size validation.
- Supported co-author trailers on promotion commits and documented single-PR promotion and local-validation rules (#163).
- Accepted new approval anchors only from release PRs with matching manifest entries (#163).
- Required immutable releases to report `enabled` as boolean `true` before cutting a release (#162).
- Allowed initial promotion of new registry versions with an authenticated `--new-anchor` and loaded modular registries correctly (#163).
- Bound registry modules to their expected paths and prevented approval-only PRs from changing the verification workflow (#163).
- Corrected multi-model promotion commands to reuse the protected `main` base (#163).
- Uploaded release assets through `uploads.github.com` (#167).
- Models: qwen3.8/qwen3.8-27b v4, qwen3.8/qwen3.8-flash-next v3, glm-5.3/glm-5.3-flash v2, glm-5.3/glm-5.3-flash-tp2 v1, glm-5.3/red-snow-5.3-flash-tp2 v1, nemotron-3.5/nemotron-3.5-super-vl v2, minicpm-v-4.7/minicpm-v-4.7-35b-a3b v1, deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 v1, ling-3.1/ling-3.1-flash-1019 v1.

## [v0.1.1] - 2026-11-12

- DeepSeek-V4.1-Flash-1017 (EXL3 1.55 bits per weight, SAGE) on two GB10 nodes, tensor parallel: the model's full 1,048,576-token window, 1 slot, q4 KV cache, speculative decoding and prefix cache on, image input off (`dsv41-tp2-1m`, port 8940). SAGE is our own mixed-precision quantization method for EXL3. The method is not published. A fresh full gate chain on the release binary (engine 0.1.1, two GB10s) passed all 11 gates, including context needles at 131,072 to 1,048,576 tokens (16 of 16) and chunked prefill equal to whole prefill on a 1,047,526-token prompt; an extra full-window check (drafted equal to serial, cached equal to cold at 1,048,576 tokens) also passed. Measured on that binary: 37.2 tok/s generation for one stream (median of 3 runs of 5 replies of 256 tokens, short context), prompt speed 898 tok/s at 524,292 tokens and 554 tok/s at 1,048,396 tokens (cold prompts, median of 3 runs; the full-window prompt takes about 31.5 minutes). Q200 182 of 200 (91.0%) with reasoning effort off, greedy, a 32,768-token budget, one client worker remote from the leader; 7 text replies ran to the budget and count as incorrect. This is the pack's own baseline: floors are each suite's score minus two, overall bar 90%. Thinking is off unless a request sets a reasoning effort. Details and methods in `docs/packs/deepseek-v4.1-flash-1017-tp2.md`. Added by #130.


- GLM-5.3-Flash (EXL3 2.25 bits per weight, SAGE) on two GB10 nodes, tensor parallel, is now its own runtime unit (`glm-5.3/glm-5.3-flash-tp2`, runtime `glm53-flash-tp2-sage-2.25`): the model's full 1,048,576-token window, 1 slot, speculative decoding and prefix cache on, vision on (`glm53-flash-tp2-1m`, port 8950). SAGE is our own mixed-precision quantization method for EXL3. The method is not published. A fresh full gate chain on the release binary (engine 0.1.1, two GB10s) passed all 11 gates, including context needles at 131,072 to 1,048,576 tokens (16 of 16, each answered again from the cache) and chunked prefill equal to whole prefill on a 1,047,682-token prompt. Measured on that binary: 56.8 tok/s generation for one stream (median of 3 runs of 5 replies of 256 tokens, short context), prompt speed 1,133 tok/s at 524,309 tokens and 980 tok/s at 1,044,466 tokens (cold prompts, median of 3 runs; the full-window prompt takes about 18 minutes). Q200 184 of 200 (92.0%) at reasoning effort `xhigh`, greedy, a 65,536-token budget, one client worker remote from the leader; 3 text replies ran to the budget and count as incorrect. The floors are this pack's v0.1.0 two-node scores minus two cases per suite. Every reply thinks; thinking cannot be switched off. Details and methods in `docs/packs/glm-5.3-flash-tp2.md`. Added by #145.


- GLM-5.3-Flash (EXL3 2.25 bits per weight, SAGE) version 2: the single-node profile (`glm53-flash-single`: one GB10, 262,144 tokens, 1 slot, port 8950, speculation and prefix cache on, vision on) requalified on engine 0.1.1 under the runtime's current id `glm53-flash-sage-2.25` (earlier `glm53-flash-2.25bpw-sm121`; the pack repository is now `r0b0tlab/GLM-5.3-Flash-EXL3-SAGE-2.25bpw`, same revision and files). SAGE is our own mixed-precision quantization method for EXL3. The method is not published. Doctor, lifecycle, capability, boundary, vision, exactness (68 of 68, including chunked prefill equal to whole prefill on a 261,120-token prompt), prefix cache and performance ran fresh on the release binary; context and quality are carried from version 1's sealed single-node qualification. Measured on the release binary: 38.9 tok/s generation for one stream (median of 3 runs of 5 streamed replies, short context), prompt speed 997 and 994 tok/s at 50% and 100% of the window (cold prompts, median of 3 runs), lowest free memory 9.9 GiB with no swap. Q200 (carried, reasoning effort `xhigh`): GSM8K 77/80, HumanEval 39/40, IFEval 37/40, hard reasoning 19/20, BFCL hard-20 12/20. The two-node profile is now its own runtime unit (`glm-5.3/glm-5.3-flash-tp2`). `MODEL.json` names the current id; version 1 stays in the tree under the earlier id. Details and methods in `docs/packs/glm-5.3-flash.md`. Added by #143.

- Ling-3.1-Flash-1019 (EXL3 1.51 bits per weight, SAGE) is new: one GB10, the 262,144-token window, 1 slot, speculative decoding with the pack's MTP head, prefix cache on, text only (`ling-3.1/ling-3.1-flash-1019` version 1, runtime `ling31-flash-1019-sage-1.51`, profile `ling31-single-262k`, port 8889). SAGE is our own mixed-precision quantization method for EXL3. The method is not published. A fresh full gate chain on the release binary (engine 0.1.1, one GB10) passed all 11 gates, including context needles at 131,072 and 262,144 tokens (8 of 8, each answered again from the cache) and chunked prefill equal to whole prefill up to a 261,369-token prompt. Measured on that binary: 27.1 tok/s generation for one stream (median of 3 runs of 5 streamed replies of 256 tokens, short context), prompt speed 341.8 tok/s at 131,109 tokens and 223.3 tok/s at 260,148 tokens (cold prompts, median of 3 runs; the full-window prompt takes about 19.5 minutes); the floors are 20, 250 and 150 tok/s. Q200 179 of 200 (89.5%) with thinking on, text suites at temperature 0 with a 32,768-token budget, one client worker on the same host; 8 text replies ran to the budget and count as incorrect. The floors equal this run's scores minus two cases per suite. Thinking is off unless a request sets `chat_template_kwargs.enable_thinking` to true. Details and methods in `docs/packs/ling-3.1-flash-1019.md`. Added by #153.


- MiniCPM-V-4.7-35B-A3B (EXL3 6.08 bits per weight, SAGE) on one GB10: 262,144-token window, 4 slots, speculative decoding with a DSpark draft pack, prefix cache and image input on (`minicpmv47-single-262k`, port 8889). SAGE is our own mixed-precision quantization method for EXL3. The method is not published. Measured in its qualification on one GB10 (engine 0.1.1): 112.2 tok/s generation for one stream (median of 3 runs of 5 replies of 256 tokens, draft on), prompt speed 2,706 tok/s at 131,097 tokens and 1,884 tok/s at 260,189 tokens (cold prompts, median of 3 runs); Q200 183 of 200 (91.5%) with thinking on, greedy text suites with an 8,192-token budget. Thinking is off unless a request sets `enable_thinking`. Details and methods in `docs/packs/minicpm-v-4.7-35b-a3b.md`. Added by #126.

- Nemotron-3.5-Super-VL (EXL3 3.85 bits per weight, SAGE) version 2: the same pack and single-node profile (`nemotron35-super-vl-single-1m`: one GB10, 1,048,576 tokens, 16 slots, port 9100, speculation and prefix cache on, vision on) requalified on engine 0.1.1. SAGE is our own mixed-precision quantization method for EXL3. The method is not published. Doctor, lifecycle, capability, boundary, vision, exactness (68 of 68, including chunked prefill equal to whole prefill on a 1,047,552-token prompt), prefix cache and performance ran fresh on the release binary; context (16 of 16, prompts up to 1,047,552 tokens) and quality are carried from version 1's sealed qualification. Measured on the release binary: 50.1 tok/s generation for one stream (median of 3 runs of 5 streamed replies, short context), prompt speed 881 tok/s at about 524,000 tokens and 589 tok/s at about 1,047,000 tokens (cold prompts, median of 3 runs), lowest free memory 27.2 GiB with no swap. Q200 (carried, reasoning effort `xhigh`): gsm8k 76/80, humaneval 40/40, ifeval 28/40, hard reasoning 20/20, BFCL hard-20 15/20. `LATEST` moves to version 2; version 1 stays in the tree. Details and methods in `docs/packs/nemotron-3.5-super-vl.md`. Added by #142.

- Qwen3.8-27B (EXL3 4.00 bits per weight with a DFlash2 draft pack) version 4: the same packs and single-node profile (`qwen38-single-262k`: one GB10, 262,144 tokens, 6 slots, port 8889, speculation and prefix cache on, vision on) requalified on engine 0.1.1. Doctor, lifecycle, capability, boundary, vision, exactness (68 of 68), prefix cache and performance ran fresh on the release binary; context and quality are carried from version 3's sealed qualification. Measured on the release binary: 62.2 tok/s generation for one stream (median of 3 runs of 5 streamed replies, short context), prompt speed 836 and 635 tok/s at 50% and 100% of the window (cold prompts, median of 3 runs), lowest free memory 35.5 GiB with no swap. Q200 (carried, reasoning effort `low`): GSM8K 79/80, HumanEval 39/40, IFEval 35/40, hard reasoning 20/20, BFCL hard-20 15/20. `LATEST` moves to version 4; version 3 stays in the tree. Details and methods in `docs/packs/qwen3.8-27b.md`. Added by #146.

- Qwen3.8-Flash-Next (EXL3 3.05 bits per weight) version 3, one GB10, 262,144 tokens, 2 slots, port 8899, prefix cache on, image input off under the existing exception. The default choice `qwen38-flash-next-single-262k` keeps version 2's serving line (MTP speculation) and is requalified on engine 0.1.1: doctor, lifecycle, capability, boundary, vision, exactness (68 of 68), prefix cache and performance ran fresh on the release binary, context and quality are carried from version 2; measured 69.5 tok/s generation for one stream (median of 3 runs of 5 streamed replies, short context) and 1,047 / 996 tok/s prompt speed at about 131,000 / 260,000 tokens (cold, median of 3). New opt-in choice `qwen38-flash-next-single-262k-draft` (runtime id `qwen38-flash-next-dflash2-exl3-3.05`) drafts with a DFlash2 draft pack (`r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw`, Apache-2.0, 0.48 GiB): a fresh full gate chain passed (exactness 70 of 70; outputs equal the default choice's token for token), 63.0 tok/s for one stream and 1,027 / 979 tok/s prompt speed by the same method, Q200 at reasoning effort `xhigh` with the same counts as the default choice (gsm8k 78/80, humaneval 40/40, ifeval 38/40, hard reasoning 20/20, BFCL hard-20 9/20). It is faster for several concurrent streams and for code and structured output, and slower for single-stream long prose; keep the default for that. `LATEST` moves to version 3; version 2 stays in the tree. Details and methods in `docs/packs/qwen3.8-flash-next.md`. Added by #144.

- RED-SNOW-5.3-Flash (EXL3 4.91 bits per weight, SAGE; a GLM-5.3-Flash derivative) on two GB10 nodes, tensor parallel: 524,288-token window, 1 slot, speculative decoding with the pack's MTP layer, pool-page prefix cache and image input on (`redsnow-tp2-512k`, port 8952). SAGE is our own mixed-precision quantization method for EXL3. The method is not published. Measured on the release binary (engine 0.1.1, two GB10s): 34.5 tok/s generation for one stream (median of 3 runs of 5 replies of 256 tokens, MTP on, short context), prompt speed 1,097 tok/s at 262,337 tokens and 1,014 tok/s at 520,333 tokens (cold prompts, median of 3 runs). Q200 160 of 200 (80.0%) with thinking off, greedy text suites with an 8,192-token budget, one client worker remote from the leader; this score, the pack's own baseline, and the context gate were measured on the previous engine build and carried under a 51-case bit-identity record (token-identical outputs, including a 523,135-token full-window request). Thinking is off unless a request sets `enable_thinking`. Details and methods in `docs/packs/red-snow-5.3-flash-tp2.md`. Added by #127.


Thanks to the testers whose reports shaped this release. @Blackwellboy filed thirteen reports on the v0.1.0 engine source and tools (#83, #84, #86, #90–#93, #96–#101). Each one is fixed in v0.1.1, written as our own implementation with their analysis and suggested patches as the reference. They also found the GLM-5.3-Flash two-node pack-sheet error (#114) and the missing DeepSeek-V4.1 pack revision (#128). @justincasey's two-node RED-SNOW-5.3-Flash patch and measurements (#95) were the reference for the new RED-SNOW two-node profile and the GLM engine work under it: P2 prefill for every expert format of that pack, the pool-page prompt cache, the modelled activation reserve and the embedding table read in place. @Weschera reported the driver-pin install blocker (#109) and measured the DeepSeek-V4.1 KV dtypes and vision path (#110–#112). @ExileAI confirmed #109 on the Qwen3.8-27B recipe and narrowed #112 with a cross-family run. Thanks also to @0xWhiteMage and @justincasey for the GLM-5.3-Flash drafter request and discussion in #87.


- Production verification now recognises an owner thinking exception in a sealed qualification receipt. A profile whose thinking row ran in its excepted form (`capability/thinking_excepted`, which records rather than requires a thinking-off reply without reasoning) must carry a valid, unexpired `thinking_exception` record that matches the one in that case's detail; a record without that case, or that case without a record, is refused. Every other capability case stays strict, and speculative-decoding and prefix-cache exceptions are still never accepted. PR #131.

- Added the `v0.1.0` engine source tree (`crates/`, `Cargo.toml`, `Cargo.lock`, `third_party/`, `rust-toolchain.toml`, `.cargo/`, `SOURCE_BUILD.md`, `SOURCE_IDENTITY.json`, `THIRD_PARTY_NOTICES.md`), the tester-agent quickstart in `AGENTS.md`, and structured tester issue templates under `.github/ISSUE_TEMPLATE/` directly to `main`.

- The engine source tree on `main` (`crates/`, `third_party/`, `testdata/`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `.cargo/`, `SOURCE_BUILD.md`, `SOURCE_IDENTITY.json` and the cluster examples under `docs/examples/`) now matches the v0.1.1 engine commit `75031112ba1279b6da97d5604be5160648cc9f2c` (tree `519678470f283dd5d39281d7d90df8bbc31999e8`, dev engine release `engine-v0.1.1-75031112`), the build every v0.1.1 runtime is sealed on. It also ships `rustfmt.toml` and `tools/switch_registry.json`, so the tree passes its own `cargo fmt --check`, clippy and unit tests. The files are byte-identical to the engine-source archive the v0.1.1 approvals pin. Added by #147.

- The engine source now includes an early version of REXL3's own EXL3 quantizer (`crates/quant`, which builds the `rexl3-quant` command). In v0.1.1 it ships as source only: no prebuilt binary and no user guide yet, and the packs in this release were not produced with it. A guided quantizer is planned for a later release. Added by #147.

- The RED-SNOW-5.3-Flash two-node profile (#127) and the GLM engine pieces it uses (P2 prefill for every expert format of that pack, the pool-page prompt cache, the modelled activation reserve, the embedding table read in place) were built as our own implementation with @justincasey's patch and measurements in #95 as the reference.

- Increased the production `verify` workflow timeout from 10 to 30 minutes so authenticated development asset downloads and runtime verification can finish as the registry grows.

- Production verification now accepts a carried gate whose source run was launched from another folder. This only applies when the receipt pins the source run's launch observation and both launches are the same profile choice once absolute folder paths are taken out; any other launch difference is still refused. Bit-identity records also accept the reviewed earlier runtime id. This matches the development sealer (REXL3/REXL3-dev#343, #344), so requalified receipts composed there verify in production. PR #135.

- Production verification now accepts gate receipts carried forward to a new engine build. A carried gate's evidence keeps the release lock and run paths of the build it was measured on, which change with every binary, so no carried gate could verify before. It is still bound to the model pack, profile choice, capabilities, topology and context, and to a registry-pinned source approval. A carried gate may also come from a lock that only gained a role the profile choice does not fetch, and quality and context may carry to another choice of the same bundle when that choice's fresh exactness gate proves drafted equals serial and cached equals cold at the full window. PR #102.
- The engine corresponding source now includes `rustfmt.toml` and `tools/switch_registry.json`, which the source's own format check and two engine tests read. Reported by @Blackwellboy in #84. PR #102.

- Production verification now accepts a carried qualification gate whose source is a complete, all-pass bundle of an earlier engine build that was never sealed, when the evidence also holds a bit-identity record showing the new build answers that bundle binary's requests with identical outputs, a full-window request included. Before, a carried gate needed a registry-pinned sealed approval of the earlier build. Exactness and prefix-cache checks still always re-run. The release tools also gain a one-time pin tool for registry entries sealed before carry-forward existed. PR #116.

- Production verification now carries the GLM-5.3-Flash v0.1.0 qualification gates across two reviewed renames that changed no serving input: the single and two-node entries were split into their own runtime ids, and both were renamed to the `glm53-flash-sage-2.25` and `glm53-flash-tp2-sage-2.25` ids with the pack repository moved to `r0b0tlab/GLM-5.3-Flash-EXL3-SAGE-2.25bpw` (same revision, same files). Every other identity key stays strict, and the pack records must still match exactly. PR #115.

- A model folder whose runtime was renamed can now hold versions sealed under both ids. `MODEL.json` names the runtime's current id; production verification accepts a tree sealed under the earlier id only through its exact reviewed pair in the runtime-id alias table, for a profile choice that tree seals, and refuses any other mismatch. When the first version under the new id is promoted, `tools/promote_runtime.py` moves `MODEL.json` to the new id (and to a reviewed pack-repo rename) only if nothing else changes and every sealed tree in the folder still matches. This lets GLM-5.3-Flash version 2 (`glm53-flash-sage-2.25`) be promoted beside version 1 (`glm53-flash-2.25bpw-sm121`). PR #138.

- `tools/promote_runtime.py` can now promote a later version of a model that is already on `main`. It used to refuse with `existing LATEST differs` whenever `LATEST` named an earlier version, so no requalified version could be promoted. It now moves `LATEST` forward from `v<M>` to the new `v<N>`, and still refuses a `LATEST` that names a later version, is malformed or is not a regular file. PR #137.

- Production sealing and verification now refuse development engine release tags and pre-release native engine versions. Approvals backed by an engine release must name a stable version, while unsealed source-bundle evidence remains supported. PR #118.

- The template allow-list (`runtimes/templates/APPROVED.json`) now accepts a list of approved digests per template version as well as a single digest. Template `v1` lists both the digest the existing trees were sealed against and the digest the v0.1.1 approvals were sealed against, so promotion, carry-source pinning and verification accept the new approvals without re-sealing the existing trees. An unlisted version or digest is still refused. PR #125.

- Engine build: `crates/cuda/build.rs` runs at most Cargo's job count of `nvcc` processes instead of one per stale kernel file, and drops the AArch64-only host flag when the target is another architecture (#83, reported by @Blackwellboy).
- Engine source archive: it now ships `rustfmt.toml` and `tools/switch_registry.json`, and workspace clippy passes, so the archive passes its own `cargo fmt --check`, clippy and unit tests (#84, reported by @Blackwellboy; the exporter half landed in #102).
- `--allow-unvalidated-pack` is required for every family, including unlisted DeepSeek-V4.1 and Qwen3.5-MoE packs (#86, reported by @Blackwellboy).
- DeepSeek-V4.1: Engram table mappings are unmapped at the address and length `mmap` returned (#90); a `prompt_logprobs` readout over 64 tokens and the n-gram splice on a short context no longer panic (#91); the device total counts the shared RoPE tables once (#97); three comments and the boot-margin note match the code (#98). Reported by @Blackwellboy.
- `rexl3-cluster`: `--all` on `up`, `down`, `supervise`, `logs`, `exec` and `env` is refused by name, and a short top-level `memory.min_free_gib` list is refused instead of checking the missing ranks against 0 GiB (#92, reported by @Blackwellboy).
- `/v1/decisions`: an explicit `null` description or yes/no text reads as absent (#93, reported by @Blackwellboy).
- Speculation: the draft cost model prices 9- to 15-row blocks correctly (#96), and the arbiter's copy probe can no longer take a round to `max_rows + 1` (#100). Reported by @Blackwellboy.
- Server: a panic on a tensor-parallel group's engine thread leaks the engine like every other fatal exit, instead of dropping it before `die()` answers (#101, reported by @Blackwellboy).
- Tests: the vision mutation tests pass in a default debug build (#99, reported by @Blackwellboy).

- Models: qwen3.8/qwen3.8-27b v4, qwen3.8/qwen3.8-flash-next v3, glm-5.3/glm-5.3-flash v2, glm-5.3/glm-5.3-flash-tp2 v1, glm-5.3/red-snow-5.3-flash-tp2 v1, nemotron-3.5/nemotron-3.5-super-vl v2, minicpm-v-4.7/minicpm-v-4.7-35b-a3b v1, deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 v1, ling-3.1/ling-3.1-flash-1019 v1.

## [v0.1.0] - 2026-11-06

First production release of **REXL3**: an OpenAI-compatible Rust + CUDA 13 (`sm_121`) inference engine (`rexl3-serve` and two-node cluster coordinator `rexl3-cluster`) for NVIDIA GB10 (`aarch64`) hosts, shipping five hash-locked EXL3 runtime bundles qualified at their full context windows (`262,144` or `1,048,576` tokens) with lossless speculative decoding and prefix caching enabled by default.

> SAGE is our own mixed-precision quantization method for EXL3. The method is not published.

### Shipped models and measured GB10 performance

- **Qwen3.8-27B (`qwen3.8/qwen3.8-27b` `v3`, runtime `qwen38-27b-dflash2-exl3-4.00`, port `8889`, PR #66):**
  - Pack: `r0b0tlab/Qwen3.8-27B-EXL3-4.00bpw` (`15.4 GiB`) + DFlash2 draft `r0b0tlab/Qwen3.8-27B-DFlash2-EXL3-4.00bpw` (`1.2 GiB`).
  - Profile `qwen38-single-262k`: 1 GB10, `262,144`-token window, 6 slots, `--spec auto` (DFlash2), 40,960 MiB prefix cache, image input on, default reasoning effort `low`.
  - Measured on GB10: **62.5 tok/s** decode; **808.6 / 621.9 tok/s** prefill (50% / 100%); Q200: GSM8K `79/80` (`98.75%`), HumanEval `39/40` (`97.5%`), IFEval `35/40` (`87.5%`), hard reasoning `20/20` (`100%`), BFCL `15/20` (`75.0%`).

- **Qwen3.8-Flash-Next (`qwen3.8/qwen3.8-flash-next` `v2`, runtime `qwen38-flash-next-exl3-3.05`, port `8899`, PR #73):**
  - Pack: `turboderp/Qwen3.8-Flash-Next-exl3` (`3.05 bpw`, `79.3 GiB`).
  - Profile `qwen38-flash-next-single-262k`: 1 GB10, `262,144`-token window, 2 slots, `--spec mtp`, 22,528 MiB prefix cache, vision off (owner exception through `2027-01-31`).
  - Measured on GB10: **70.3 tok/s** decode; **1,047 / 1,006 tok/s** prefill (50% / 100%); Q200: GSM8K `78/80` (`97.5%`), HumanEval `40/40` (`100%`), IFEval `38/40` (`95.0%`), hard reasoning `20/20` (`100%`), BFCL `9/20` (`45.0%`).

- **GLM-5.3-Flash (`glm-5.3/glm-5.3-flash` `v1`, runtime `glm53-flash-2.25bpw-sm121`, port `8950`, PR #69):**
  - Pack: `r0b0tlab/GLM-5.3-Flash-EXL3-2.25bpw-sm121` (`2.25 bpw`, `91.8 GiB`).
  - Profile `glm53-flash-single` (default, 1 GB10, `262,144`-token window, 1 slot, `--spec auto` NextN, 3,584 MiB prefix cache, image input on): **39.7 tok/s** decode; **971.4 / 976.3 tok/s** prefill (50% / 100%).
  - Profile `glm53-flash-tp2-1m` (2 GB10s over RoCE, TP=2, `1,048,576`-token window, 1 slot, `--spec auto` NextN, 13,440 MiB prefix cache, image input on): **57.2 tok/s** decode; **1,130.6 / 979.3 tok/s** prefill (50% / 100%).
  - Q200 (both profiles): GSM8K `77/80` (`96.25%`), HumanEval `39/40` (`97.5%`), IFEval `37/40` (`92.5%`), hard reasoning `19/20` (`95.0%`), BFCL `12/20` (`60.0%`).

- **Nemotron-3.5-Super-VL (`nemotron-3.5/nemotron-3.5-super-vl` `v1`, runtime `nemotron35-super-vl-sage-3.85`, port `9100`, PR #71):**
  - Pack: `vcruz305/Nemotron-Super-VL-EXL3-3.85bpw` (mixed-precision SAGE EXL3 `3.85 bpw`, `55.8 GiB`).
  - Profile `nemotron35-super-vl-single-1m`: 1 GB10, `1,048,576`-token window, 16 slots, `--spec auto` (MTP), prefix cache on, image input on (up to 3,328 tokens/image).
  - Measured on GB10: **50.8 tok/s** decode; **879 / 589 tok/s** prefill (50% / 100% of 1M window); Q200: GSM8K `76/80` (`95.0%`), HumanEval `40/40` (`100%`), IFEval `28/40` (`70.0%`), hard reasoning `20/20` (`100%`), BFCL `15/20` (`75.0%`).

- **DeepSeek-V4.1-Flash-1017 (`deepseek-v4.1/deepseek-v4.1-flash-1017` `v1`, runtime `dsv41-flash-1017-sage-1.55`, port `8940`, PR #75):**
  - Pack: `vcruz305/DSV4.1-Flash-1017-SAGE-REXL3-1.55bpw` (mixed-precision SAGE EXL3 `1.55 bpw`, `298.3 GiB`).
  - Profile `dsv41-single-262k`: 1 GB10, `262,144`-token window, 1 slot, `--kv-dtype q4`, `--spec auto` (MTP), prefix cache on, vision off (owner exception through `2026-12-31`). The two-node `dsv41-tp2-1m` profile is planned for `v0.1.1`.
  - Measured on GB10: **29.6 tok/s** decode; **1,274 / 1,034 tok/s** prefill (50% / 100%); Q200: GSM8K `78/80` (`97.5%`), HumanEval `40/40` (`100%`), IFEval `35/40` (`87.5%`), hard reasoning `16/20` (`80.0%`, owner-accepted for `v0.1.0`), BFCL `13/20` (`65.0%`).

### Engine, runtime, and release highlights

- Native Rust + CUDA 13 (`sm_121`) engine (`rexl3-serve` and `rexl3-cluster`) supporting uniform and mixed-bit-rate (`MixedK` K2–K8) EXL3 packs, lossless speculative decoding (`drafted == serial` `24/24`), block-hashed prefix caching (`84/84` exact reuse checks), and chunk-size-invariant prefill (`chunked == whole` across `512`/`256`/`128` chunks up to `60,000` tokens).
- Self-contained `./launch.sh` runtime bundles (`install-deps`, `doctor`, `setup`, `verify`, `start`, `smoke`, `status`, `logs`, `diagnostics`, `stop`) with strict boot-time verification of `release.lock.json`, binary SHA-256, and `model.lock.json` shard hashes.
- Change-scoped release qualification (`T0` carry-forward from freeze commit `799fa750f8eb7d4c45d757d9c44beeb7182b5d51` onto primary release engine `afc9b5dfb69d070a306ffe6696d9b4f96db4ddec`) and per-profile subset approvals (PR #64, PR #68).
- Models: qwen3.8/qwen3.8-27b v3, glm-5.3/glm-5.3-flash v1, nemotron-3.5/nemotron-3.5-super-vl v1, qwen3.8/qwen3.8-flash-next v2, deepseek-v4.1/deepseek-v4.1-flash-1017 v1.

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

No unreleased changes yet. Each user-visible change lands as a fragment under
`changes/unreleased/` and moves here at release time (see `docs/RELEASING.md`).
