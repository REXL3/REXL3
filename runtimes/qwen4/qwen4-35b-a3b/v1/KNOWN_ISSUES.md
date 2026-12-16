# Qwen4-35B-A3B EXL3 5.89 bpw SAGE-REXL3: frozen configuration, not qualification

Two choices, on one GB10 with a 262,144-token context, the prefix cache on (sized by the window rule, no
`--prefix-cache-mib`) and vision declared off because the tower is not built (see "Vision" below):

- The DFlash2 choice, `qwen4-35b-a3b-single-262k`: the pack with its DFlash2 draft (`--draft`, `--spec auto`), 16 slots.
- The MTP choice, `qwen4-35b-a3b-single-262k-mtp`: the pack's in-pack MTP head (`--spec mtp`), no draft, 16 slots.

The entry's default choice (`default_profile`) is `qwen4-35b-a3b-single-262k-mtp`.

Capabilities: text, SSE, reasoning, tools, prefix cache, `response_format` `json_schema` (constrained decoding).
Images, audio and video are refused by the server.

State: `final` (`handoff.json`). Configuration freeze does not imply throughput, long-context or quality qualification on
the GB10: `qualification.state` is `unverified`, and the gate results for the release binary travel with the release
approval, not in this file.

The entry is `runtimes/qwen4/qwen4-35b-a3b/` (family/model layout, `MODEL.json` in `rexl3.prod-model.v1`). The engine family is `qwen4_moe`,
served by the Flash-Next engine code as a member. The runtime id `qwen4-35b-a3b-sage-rexl3-5.89` (the entry and its DFlash2 choice)
and `qwen4-35b-a3b-mtp-sage-rexl3-5.89` (the MTP choice) keep the pack identity.

## Release status and current known issues

Not released yet. Each issue says what happens, who is affected and what to do:

- **The draft pack is public under Apache-2.0 (resolved; was: private, source without a licence).**
  `r0b0tlab/Qwen4-35B-A3B-DFlash2-EXL3-4.00bpw` (pinned revision `fad58cd4`) is REXL3's 4.00 bpw quantization of
  `RadixArk/Qwen4-35B-A3B-Dflash2` (revision `cb9d9b21`). The source declared Apache-2.0 on 2026-12-07 (revision `162f0a55`,
  weights unchanged), and the draft pack has been public since 2026-12-08 with the licence and attribution on its card
  (revision `fad58cd4`, which adds the `LICENSE` file and the card to revision `880b196f`; every other file is
  byte-identical between the two). The lock pins `fad58cd4`. The launcher can download it. The MTP choice needs no draft.
- **Images are refused.** The engine builds no vision tower for this family; the profile runs `--no-vision` and declares
  vision off for that reason (see "Vision" below). There is no workaround in this runtime.
- **The DFlash2 choice cannot use an existing local copy of the packs.** It drafts with the lock's `draft` role, so it is
  served from the packs the launcher downloads. The MTP choice accepts `--site model_dir`.
- **A prefix-cache hit at a cut inside a KV page does not restore the MTP head's one-ahead row** (inherited from the
  Flash-Next engine's prefix restore, REXL3/REXL3#177). Replies are not affected: drafts only decide how many tokens a verify
  step carries. Measured on the MTP choice (8 prompts of 391-4,188 tokens, every hit mid-page): identical outputs, identical
  accepted tokens and rounds, 7 more drafted tokens out of 1,566 on the cached runs. Who is affected: nobody visibly at the
  shipped cut rule. What to do: nothing; the engine fix follows #177.
- **Decode is about 20% slower during the first ~50 s after ready, on text whose n-gram rows are not yet resident.** The
  server is ready before the n-gram table is warm: the warm reads the exact rows file (38.15 GiB) into the page cache
  behind readiness. Replies are not affected. What to do: nothing; the warm ends by itself (`event=qwen_ngram_warm done`).

## Serving contract

```
rexl3-serve --model PACK --draft DRAFT --spec auto --slots 16 --max-model-len 262144 \
  --prefix-cache on --served-model-name default --no-vision --default-reasoning-effort high --queue-timeout 1500
```

The MTP choice is the same line with `--spec mtp`, no `--draft` and `--slots 16`. No environment variable is
set: the n-gram table warms behind readiness by default for this member.

- `--default-reasoning-effort high`: the chat template thinks at effort `high` when a request names no setting; without
  the flag the server would insert `enable_thinking=false`. A request may send `reasoning_effort` (`low`, `high`, `xhigh`,
  `off`) or `enable_thinking: false`.
- `--queue-timeout 1500`: the KV pool is one shared 262,144-token budget with strict FIFO admission (see the recipe's
  `switch_justifications`).
- **Why 16 slots.** The memory planner on one GB10 with this pack and the exact rows resident: device weights
  26.1-26.3 GiB (flash_next_plan_weights), free after the plan 86.7-87.9 GiB; about 17-20 GiB of MemAvailable at ready with the exact rows resident (36-39 GiB with the K=8 table).

## The n-gram table: two forms

The pinned folder holds both tables of the pack, and the lock lists both:

| | Exact rows (`ngram_rows.safetensors`, served) | Coded table, K=8 (`ngram_embedding.safetensors`) |
|---|---|---|
| Size | 40,960,943,288 bytes (38.15 GiB) | 20,800,491,560 bytes (19.37 GiB) |
| Read by the engine | yes, whenever the file is present | only when the rows file is absent |
| Served fingerprint (`rexl3-serve --print-fingerprints`, `served` line) | `sha256:67709f2a3d1f28d0dc9388ec99507df2d9201f642a57bf012fa85b45668120e3` | `sha256:2ac8713f39f2d261814e6a76d513abe6581985551af2bf58230cf6be60ba19ea` |

Neither is device memory: both are read through the host page cache. The K=8 table is the documented smaller option, not a
profile choice in this release: the launcher verifies the folder against the lock, so a folder without the rows file is
refused (missing locked file), not served from the coded table. The canonical fingerprint (`sha256:fed297a81456a060ce038076bba32a931678c1e05a87bb7eccafb5ebe4d9bf49`) is the same for
both folders; the `served` line tells them apart.

## Pack identity and validation

- Pack: `r0b0tlab/Qwen4-35B-A3B-EXL3-5.89bpw-SAGE-REXL3` at revision `45369ceca7638c7ebb7e40c6642cb63e6ad2ad7d`, REXL3's 5.89 bpw quantization of `Qwen/Qwen4-35B-A3B` at revision
  `c06f0c19`. Four weight shards, `model.safetensors.index.json`, the two n-gram tables, the tokenizer files
  and the preprocessor configs of the source model. `architectures` = `Qwen4MoeForConditionalGeneration`. Licence: Apache-2.0 (pack model
  card metadata), the `LICENSE` file is locked.
- Fingerprint `sha256:fed297a81456a060ce038076bba32a931678c1e05a87bb7eccafb5ebe4d9bf49` is registered in `crates/model/src/fingerprint.rs` `VALIDATED_TEXT`, its four weight shards are
  pinned (SHA-256 and CRC-32) in `VALIDATED_SHARDS`, and the pair with the DFlash2 draft is listed in
  `VALIDATED_FLASH_NEXT_DRAFT`. `--allow-unvalidated-pack` is never passed.
- **Arithmetic precision.** Against the fp32 reference forward on 32 held-out rows, the engine gives KL 0.1076 and top-1
  agreement 90.4%. The same pack evaluated in bf16 arithmetic in torch gives 0.1087 / 90.1%: the engine's arithmetic is at
  the level of the pack's own bf16 evaluation.

## Measured on one GB10 (method: served, 262,144 window, 16 slots, prefix cache on, exact rows resident)

- Decode: 96.3 tok/s (code prompt, 512 new tokens) with the DFlash2 draft; 84-87 tok/s with MTP; 60.4 tok/s
  without drafts.
- Cold prefill: 2,054 / 2,341 / 2,798 tok/s at 2K / 18K / 72K tokens (cold). Prefix-cache hit TTFT: 0.13-0.14 s. Boot to ready: 7-8.5 s.
- These are not gate results: the gate run on the release binary measures every choice fresh.

## Q200 first baseline (2026-12-08)

Method: Q200v2 (180 text rows and BFCL hard20) against a served 262,144-window boot of each choice on one GB10, on the
binary built from the merged family head, 2 workers, 8,192-token budget per reply. A row cut by the budget or left
unusable counts as incorrect. The 20 hard_reasoning rows were graded by an independent reviewer who saw only the review
packet, one reviewer per effort. Both choices gave identical answers at every effort, so one table covers both.

| Set (rows) | low | high | xhigh |
|---|---|---|---|
| gsm8k (80) | 77 | 78 | 76 |
| humaneval (40) | 40 | 40 | 39 |
| ifeval (40) | 32 | 30 | 32 |
| hard_reasoning (20) | 19 | 19 | 19 |
| BFCL hard20 (20) | 10 | 11 | 9 |
| Total (200) | 178 | 178 | 175 |

This is the first baseline for this pack. It is not a regression guard for this release: there was no earlier Qwen4
baseline to hold it to. Later releases are held to it per category, at two cases below each count.

## The two choices

- **The DFlash2 choice, `qwen4-35b-a3b-single-262k`.** `--draft @DRAFT_DIR@ --spec auto`.
  - Runtime id: `qwen4-35b-a3b-sage-rexl3-5.89` (the entry's).
  - Gate recipe: `scripts/gates/recipes/qwen4-35b-a3b-sage-rexl3-5.89.json`.
  - Release requirements: `evals/releases/qwen4-35b-a3b-sage-rexl3-5.89-v1`.
  - **The draft.** The lock's `draft` role, `r0b0tlab/Qwen4-35B-A3B-DFlash2-EXL3-4.00bpw` at `fad58cd4ad9a9d36df83f04cf2077ca9fad99bab`. With a draft, the MTP head is not loaded.
- **The MTP choice, `qwen4-35b-a3b-single-262k-mtp`.** `--spec mtp`, no draft, `--slots 16`. Every other flag and the
  capabilities are the DFlash2 choice's.
  - Runtime id: `qwen4-35b-a3b-mtp-sage-rexl3-5.89` (a choice-level override).
  - Gate recipe: `scripts/gates/recipes/qwen4-35b-a3b-mtp-sage-rexl3-5.89.json`.
  - Release requirements: `evals/releases/qwen4-35b-a3b-mtp-sage-rexl3-5.89-v1`.
  - The launcher downloads only the target for it, and `--site model_dir` can point it at an existing local copy.
- **Outputs.** Both choices give the same tokens as serial decoding: a draft only decides how many rows a
  verify window carries, never which token is committed.

## Vision (declared off: tower not built)

The engine builds no vision tower for the `qwen4_moe` family (`unbuilt_vision()`, `crates/server/src/main.rs`); the pack
carries the source model's vision tensors and preprocessor configs. The profile runs `--no-vision`, and the gate recipes
declare vision off with that reason (`declared_off.vision`). Images are refused with HTTP 400, and the gate's vision stage
checks that refusal.

## Open gaps at the configuration freeze

1. **Draft repository public, with a licence.** Done 2026-12-08; see the first known issue.
2. **GB10 gate run on this pack.** `speed_floors` are set in the recipes; the first gate run
   on the release head sets the performance baseline.
3. **Nine gates on the freeze build.** doctor, lifecycle, capability, vision, context, exactness, prefix_cache, performance,
   quality on the release binary.
4. **Seal and prod PRs.**
