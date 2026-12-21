# Qwen3.8-Flash-Next EXL3 3.67 bpw SAGE-REXL3: frozen configuration, not qualification

Two choices, both on one GB10 with a 262,144-token context, the prefix cache on (sized by the
window rule, no `--prefix-cache-mib`) and vision declared off because the tower is not built (see
"Vision" below):

- The default, `qwen38-flash-next-single-262k`: the pack with its DFlash2 draft (`--draft`, `--spec auto`), 16 slots.
- The opt-in `qwen38-flash-next-single-262k-mtp`: the pack's in-pack MTP head (`--spec mtp`), no draft, 2 slots
  (see the known issue on MTP and concurrent requests below).

Capabilities: text, SSE, reasoning, tools, prefix cache, `response_format` `json_schema`
(constrained decoding). Images, audio and video are refused by the server.

State: `final` (`handoff.json`). `profile.json`, `model.lock.json`, `dependencies.lock.json`
and `requirements-runtime.lock` are the final, sealed files of this entry. Configuration freeze
does not imply throughput, long-context or quality qualification on the GB10:
`qualification.state` is `unverified`, no measurement is transferred from earlier runs, and the
gate results for the release binary travel with the release approval, not in this file.

The entry is `runtimes/qwen3.8/qwen3.8-flash-next/` (family/model layout, `MODEL.json`
in `rexl3.prod-model.v1`). The runtime id `qwen38-flash-next-sage-rexl3-3.67` (the entry and its
default choice) and `qwen38-flash-next-mtp-sage-rexl3-3.67` (the MTP choice) keep the pack identity
(the naming regex `^[a-z0-9]+([.-][a-z0-9]+)*$`, pack details carried by `MODEL.json`, never by
folder names).

## Release status and current known issues

Released as version 2 in v0.1.0 and as version 3 in v0.1.1, which added the opt-in drafting choice. v0.1.2 shipped version 3 again, unchanged. Those versions serve the 3.05 bpw pack `turboderp/Qwen3.8-Flash-Next-exl3` at 2 slots with MTP as the default. This entry now serves the 3.67 bpw pack with DFlash2 as the default at 16 slots and the MTP choice at 2 slots; it is not released yet.

Where the sections below say "not yet run", "pending" or "to be confirmed", they describe the entry before its release qualification. The receipts of that qualification are in the evidence archive of each release named above.

Known issues as of 2026-11-19. Each says what happens, who is affected and what to do:

- **NVIDIA driver: the 580 branch at build 580.142 or later; builds after 580.178.04 are accepted but not yet qualified.** This applies to every host. `libnvidia-compute-580` and `nvidia-utils-580` must both be the same upstream build; Ubuntu's `-0ubuntu0.24.04.1` and NVIDIA's CUDA-repository `-1ubuntu1` packages of one build count as the same driver. On a build later than 580.178.04, `./launch.sh doctor` and `install-deps` continue and print `DRIVER_NOT_YET_QUALIFIED` (`doctor` reports `driver_qualification: newer-than-tested`): 580.142 is the tested floor and 580.178.04 the highest build this runtime was qualified on, and results on a later build are not covered by the release's qualification evidence. The CUDA driver, runtime and cuBLAS versions that `rexl3-serve --version` reports must be the qualified ones or later on the same major version: a later one is accepted and `doctor` prints `NATIVE_NOT_YET_QUALIFIED`, and an older one or another major version stops `doctor` with `NATIVE_VERSION_MISMATCH`. A build below 580.142, or two different builds on one host, stops `doctor` with `SYSTEM_DEPENDENCY_VERSION_MISMATCH`; another driver branch (570, 590) is not accepted. When a driver change is needed and the configured repositories no longer offer the `580.178.04-0ubuntu0.24.04.1` package, `install-deps` stops with `DRIVER_PACKAGE_UNAVAILABLE` and installs nothing. What to do: stay on the 580 branch at 580.142 or later; if the package is unavailable, install any 580 build at or above 580.142 with the host package manager (both packages at the same build), reboot and rerun `./launch.sh doctor`.
- **A pending restart no longer stops the launcher.** When the host has a restart pending (`/var/run/reboot-required`, set by a kernel or system library update), `doctor` and `install-deps` print `REBOOT_PENDING` and continue. A driver upgraded without a restart is refused by name: `doctor` stops with `DRIVER_MODULE_MISMATCH` when the loaded NVIDIA kernel module is not the installed driver build, and after `install-deps` has changed the driver packages itself it stops with `DRIVER_MODULE_MISMATCH` too (with `REBOOT_REQUIRED` when the loaded module's build cannot be read and a restart is pending). What to do: restart the host, then rerun `./launch.sh doctor`.
- **A request that names no reasoning setting does not think**, although the pack's chat template would. What to do: to turn thinking on, send `{"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "xhigh"}}` and leave room for the reasoning in `max_tokens`.
- **Images are refused.** The engine does not build this model's vision tower; the profile runs `--no-vision` and declares vision off for that reason (see "Vision" below). There is no workaround in this runtime.
- **The default choice cannot use an existing local copy of the packs.** It drafts with the lock's `draft` role, so it is served from the packs the launcher downloads (see "The two choices" below). The MTP choice accepts `--site model_dir`.
- **The MTP choice runs 2 slots, not 16.** The in-pack MTP head drafts only while one sequence is active: with two or more concurrent requests, decoding continues without MTP drafts (the engine's copy drafter can still propose), so a 16-slot MTP line would lose most of its speculation under load. Who is affected: users of `qwen38-flash-next-single-262k-mtp` who send concurrent requests. What to do: for concurrent serving use the default DFlash2 choice, which drafts for every active sequence at 16 slots. The MTP choice returns to 16 slots once batched MTP drafting lands (gap X219).
- **After a prefix-cache hit that ends inside a 256-token page, the MTP choice (`--spec mtp`) can accept fewer drafted tokens, so decoding can be slower.** Such a hit clears the multi-token-prediction row at the cut point. Continuing an earlier chat turn is one such hit: its saved prefix ends 64 tokens before that turn's prompt ends, which is almost never a page boundary. Replies are not affected: a drafted token is kept only when it equals the model's own token. The size of the slowdown has not been measured. The default DFlash2 choice does not draft from this state and is not affected. To avoid it for one request, send `{"prefix_cache": false}`; that request then prefills its whole prompt. The cause is reported in the public repository as issue REXL3/REXL3#177 (a cross-repository reference), which is open.

## Serving contract

The default choice:

```
rexl3-serve --model PACK --draft DRAFT --spec auto --slots 16 --max-model-len 262144 \
  --prefix-cache on --served-model-name default --no-vision --queue-timeout 1500
```

The MTP choice is the same line with `--spec mtp` and no `--draft`. Both run with

```
REXL3_NGRAM_WARM=0
```

The grouped MoE prefill and the compensated-fp16 HCG pre-mix are the engine defaults for the family
(`REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL` on when unset; explicit `0` is a documented debug opt-out),
so the profile sets neither prefill switch. The HCG pre-mix is the **declared prefill contract**: it
is unconditional and has no switch (see the prefill contract section below).

Pinned explicitly: model (and draft), served name (`default`), host/port, `--max-model-len`
262144, `--slots 16` (2 for the MTP choice), `--spec auto` (or `mtp`), `--prefix-cache on`, and `--queue-timeout 1500`
(a non-default pin: the 300 s default fails requests queued behind a full-window request — see
the shared-pool section below). `--slots` and `--max-model-len` are serving-contract options.
`REXL3_MTP_K` (default 6), `--window-rows` and `--prefill-chunk` (4,096) are at their defaults, so
they are not set. Stateless MTP prefill and parallel planning are unconditional on main, so they are
not set.

**Why 16 slots.** Measured on one GB10 with the 3.05 bpw pack, against the earlier 2-slot line:
aggregate throughput at 8 concurrent streams went from 61 tok/s to 105 (MTP) and 133 (DFlash2), and
the time to first token at 16 concurrent streams from 58 s to 0.6 s. Those measurements left room
for about 57.5 GiB of device weights above a 10 GiB MemAvailable reserve; this pack plans 57.48 GiB
at boot. That room is a memory-safety ceiling, not speed-neutral: this pack's n-gram table is
48.28 GiB (30.40 GiB on the 3.05 bpw pack), which leaves less page cache for the host-mapped table.
The figures are from the 3.05 bpw pack: the gate run on this pack measures memory, cold prefill and
decode at depth again.

**Why DFlash2 is the default.** It drafts every ready stream in one batched call, while the MTP head
drafts only when one stream decodes. With the 3.05 bpw pack at 16 slots, DFlash2 was 27-70% faster
in aggregate than MTP at 2 to 8 concurrent streams, and level with it at 16.

## Why the runtime variables are set

- `REXL3_NGRAM_WARM=0`: the pack's 8-bit n-gram table is 48.28 GiB (51,840,275,584 bytes). A warm
  boot holds it resident, and 57.48 GiB of weights + 48.28 GiB of table + the 27.17 GiB prefix cache
  already come to about 132.9 GiB, more than the GB10's 121 GiB before the 16-slot KV pool. `=0` keeps
  the table cold (mmap pages are reclaimable file cache, not a second
  anonymous allocation) and leaves the memory to the KV pool and the prefix cache. This is the
  documented choice for a recipe that reserves memory for cache entries (the same choice is
  documented for the family in `docs/QWEN_FLASH_NEXT_SERVER_QUALIFICATION.md`).
- The grouped MoE prefill is the engine default (no env needed), and the HCG pre-mix is the
  declared prefill contract (unconditional, no switch). See the prefill contract section below for
  the measurements and the exactness statement.

## Shared KV pool, FIFO admission and the queue timeout

The Flash-Next KV pool is **one shared budget capped at the window** (262,144 tokens;
`crates/model/src/families/qwen_flash_next/engine.rs:227`). A request reserves prompt plus
max output when it is admitted, and the server admits requests in strict FIFO order
(`crates/server/src/runtime.rs`, `admit` around line 1040): the front request is admitted
while a slot is free and the pool fits prompt plus max_new; a request that does not fit
holds the line (later, smaller requests never overtake it). When the server is busy the
front request waits; when idle and still no room, it fails. `--queue-depth` stays at the
default 64: past it the next request gets 429 (backpressure), and because admission is
head-of-line, a deeper queue only delays failures — it does not increase throughput.

`--queue-timeout` counts from arrival (`Queued::since`, `expire_queue`), and a request
queued behind a full-window request can wait for the whole front request's service. With
the 300 s default, a request queued behind one cold ~260K prefill (~245–276 s on the
GB10) plus decode would be failed with `the request waited 300s for a free slot` (503,
`rexl3_queue_timeouts_total`) — the bug this recipe fixes. The recipe pins
`--queue-timeout 1500`:

- Worst-case full-window service: cold ~260K prefill ~276 s + decode of the profile's
  largest output (8,192 tokens) at the 55 tok/s decode floor (~149 s) ≈ 425 s.
- 2–3 full-window requests ahead ≈ 850–1,275 s; 1,500 s covers 3 with ~18% headroom.
- 1,500 s stays 300 s under the 1,800 s `--request-timeout` (raised to 14,400 s only
  when `--max-model-len` > 524,288, which does not apply here), so a queued request is
  failed by the queue timeout before its end-to-end deadline — the documented
  interaction, and the queue-timeout 503/counter stays the observable failure mode.

The stability campaign's QUEUE stage exercises exactly this: while a full ~260K request
runs, a second request that cannot fit must wait (no 429/503/queue timeout), then
complete byte-identical to its serial reference, with the wait time recorded.

## Prefix pool capacity and eviction

With no `--prefix-cache-mib`, the window rule sizes the prefix pool from the 262,144-token window and
the 16 slots: **64 entries / 3,072 pages / 786,432 tokens of reach (27.17 GiB)**, as printed by a
16-slot boot on one GB10 with the 3.05 bpw pack (the same architecture), to be confirmed in the gate
run on this pack.

One full-window request is about 260K prompt tokens, so the pool holds about three full-window
documents. A further full-length insert evicts the least recently used entry, and a follow-up on an
evicted document runs as a cold prefill (about 4 to 5 minutes at 260K on the 3.05 bpw pack). With
the 3.05 bpw pack, one live agent session missed at its second turn while 64 snapshots were held (1
of 72 cached turns). Output is byte-identical (not corrupt); only latency is affected.

## Pack identity and validation

- Pack: `r0b0tlab/Qwen3.8-Flash-Next-EXL3-3.67bpw-SAGE-REXL3`, REXL3's 3.67 bpw quantization of
  `Qwen/Qwen3.8-Flash-Next` at revision `812d96e1`. Eight weight shards +
  `model.safetensors.index.json` + the MTP mixer sidecar and the 8-bit n-gram sidecar; no vision
  tensors. `architectures` = `Qwen4ExpForConditionalGeneration`, `model_type` = `qwen4_exp`.
  Device weights at boot: 57.48 GiB (`flash_next_plan_weights`, MTP boot).
- Published 2026-11-30 as `r0b0tlab/Qwen3.8-Flash-Next-EXL3-3.67bpw-SAGE-REXL3` at revision
  `8bb1b4d966de862ef52c783e42b35a97c74b51eb`; the locked file hashes match the uploaded files.
- Fingerprint `sha256:62ecf4e03140257f7bfde6b691710a12dfdf6d45ffaa01c6a4f490d3304339cc` is
  registered in `crates/model/src/fingerprint.rs` `VALIDATED_TEXT` (`QFN367` / `QFN367_FP`), its
  eight shards are pinned (SHA-256 and CRC-32) in `VALIDATED_SHARDS`, and the pair with the DFlash2
  draft is listed in `VALIDATED_FLASH_NEXT_DRAFT`. With those entries, `serve::check_packs` accepts the
  pack and the pair without `--allow-unvalidated-pack`; the flag is never passed and stays forbidden
  (it would disable the identity gate).
- Served KL divergence to the BF16 model (REXL3 `prompt_logprobs` top-20 against the source model's
  fp32 logits): 0.0695 on 58 held-out rows of 2,048 tokens, and 0.058 on the 30 of them with no 32-token
  overlap with the calibration rows. Paired against the 3.05 bpw pack on the 58 rows (row bootstrap, 2,000
  draws): −0.052 [−0.066, −0.040], top-1 agreement 92.2% vs 89.8%.
- Every routed expert's gate and up projections share one width, so the grouped MoE prefill serves all
  48 layers. A cold 41,623-token prompt prefilled at 1,189 tok/s on one GB10 (fresh boot, default choice).
- Licence: the Qwen Community License 1.0 of the source model, carried in the pack (`LICENSE`).

## The prefill contract

The declared prefill contract for Flash-Next is the **compensated-fp16 tensor-core hyper-connection
pre-mix** (`hcg`): the same math as the fp32 `hcx::pre` reference, run as cuBLAS tensor-core GEMMs
whose fp16 operands are an **fp16 hi+lo split** (Dekker pairing) of the fp32 values, accumulating in
fp32. It applies to **prefill rows only** (tiled prefill chunks); decode and GEMV prefill always keep
the fp32 reference. It is **unconditional**: there is no switch (the environment reader was removed),
and the boot log names the active contract on the family's plan line
(`prefill_contract=hcg-compensated-fp16`), which the gate recipe asserts.

### Accuracy vs the fp32 reference and fp64 truth

Measured against a float64 ground truth on real 32K activations (shipped bf16 output resolution):

- fp32 reference path: **>= 99.996 %** bf16-equal per call, worst **<= 1** bf16 ulp;
- compensated HCG: **>= 99.93 %** bf16-equal per call, worst **<= 2** bf16 ulps;
- both are the same accuracy class; the compensation residual is the ~2^-22 split, not the ~2^-11
  of a single fp16 rounding (the original fp16-only pre-mix measured ~1e-3 relative vs the reference).

Row behavior:

- **single-row calls are bit-identical** to the fp32 reference;
- multi-row: mean_abs ~5–7e-8, rmse ~1.3–1.7e-5 vs the reference (the gate's 0.025 tolerance),
  with bit-exact determinism and chunk independence (tiled chunks equal the whole prefill).

### One deterministic near-tie behavior difference

The prompt `add 2 and 3 + call lookup on step 5` with parallel tools returns **two tool calls**
under the contract vs **one** under the fp32 reference path (deterministic, 3/3 runs each). The
fp64 study finds both arms numerically equivalent at bf16 resolution; the flip is a near-tie logit
margin (~5 bf16 units), not an accuracy regression. The pre-mix arithmetic order can differ by up to
2 ulp and can flip a decision only where the decision margin is smaller than the logit delta (rare).

### The gate's stage-3 probe sits on a measured near-tie

Measured at the declared contract (`prefill_contract=hcg-compensated-fp16`, temperature 0, on the
gate's own stage-3 parallel tool-call request, which asks for two add calls): the decision to emit
the second tool call or stop is made at generated position 34, where main's top-2 logit margin is
**0.375 bf16 logit units** (continuation wins). For comparison, the earlier fp32
pre-mix path has a 2.125 margin there, and an experimental batched variant of the same compensated
pre-mix, more accurate against fp64, flips the decision to stop, returning one tool call instead of
two (stage 3 fails).

Inter-arm full-vocab |logit delta| at that token is 2.95, about 8x main's margin. Under the MTP
spec, main itself shows exact 0.000 ties in the same generation (draft rows 92 and 99). All arms
share the same runner-up token, so this is the model's own near-tie, not an artifact of one
arithmetic.

Consequence: any numeric change in Flash-Next prefill, even a more accurate one, can flip the
stage-3 result. A stage-3 flip (one tool call returned instead of two) after such a change should
be read as this near-tie first, not automatically as an accuracy regression. The disclosure above
(the `add 2 and 3 + call lookup on step 5` prompt flipping between one and two calls) is the same
phenomenon on a different prompt; this gate probe is it on the gate's own request.

### Verification

- `crates/cuda/tests/fn_mhc.rs` (GPU): hcg vs hcx within 2e-4 relative on non-square shapes at the
  family's dims; bit-exact determinism and chunk independence; the poisoned-neighbor test proves no
  read escapes a declared operand (an out-of-bounds read would feed NaN into the GEMMs and flip bits).
- Model unit tests pin that the path is unconditional (no env reader, no registry entry for
  `REXL3_FLASH_NEXT_HCG_PREFILL`).
- The gate recipe asserts `prefill_contract=hcg-compensated-fp16` in the boot log and runs the
  stage-3 parallel tool-call probe (passes 3/3 with the contract on).
- GB10 prefill speed with the contract on, measured on the 3.05 bpw pack: 1,137 tok/s at the 131K
  fill and 1,086 tok/s at the ~260K fill (the gate's own method), ~1.88x the grouped-only
  configuration at 32K; decode unchanged. The gate run on this pack measures prefill again.

There is no opt-out: the contract is always on for qualifying shapes (H % 4 == 0, hc >= 1, rank >= 1
— true of this family).

## Experimental multi-GPU tensor parallelism (no shipped TP profile)

The family can boot with `--tp-ranks 2` through `8` together with `--spec auto --draft`.
This is **experimental**, not a qualified serving configuration: no TP profile, recipe,
throughput claim or GB10-GATE receipt is shipped. The shipped single-GB10 profiles above
remain unchanged.

TP uses whole-expert ownership and a canonical rank-ordered reduction. On a compact synthetic
16-expert model over the device-memory loopback communicator, the GPU gate runs TP=2 through TP=8,
including uneven expert ownership at TP=3, 5, 6 and 7. It verifies that chunked prefill equals
whole-prompt prefill bit for bit (hidden states and logits), and that three post-prefill
decode-window steps produce identical **argmax token IDs** across ranks and chunkings. Decode
logits are not compared bit for bit. **TP output is not promised to equal TP=1 output:** owned-slot
combining followed by the cross-rank sum re-associates floating-point terms. Do not compare TP
generations with a single-node digest.

Sequence-parallel (SP) prefill splits a tiled prefill chunk across ranks only when the chunk's row
count is a multiple of `64 x ranks` and at least `64 x ranks` (the fast, HCG and partial-prefill
conditions in `sp_prefill_partition` must also hold). Every other chunk takes the replicated prefill
path. The gate's prompts (512 and 273 tokens) use the tiled path. In the gate's chunk shapes, SP
applies at TP=2 and TP=4 (the 512- and 256-row chunks) and at TP=8 (the 512-row chunk). TP=3, 5, 6
and 7 have no qualifying chunk, so every case at those ranks runs the replicated prefill path. The
unaligned chunks (300, 212, 273 and 17 rows) take the replicated path at every rank count.

The `crates/model/tests/flash_next_tp.rs` GPU gate covers repeated-run determinism,
`512 = 256 + 256 = 300 + 212`, plus `273 = 256 + 17`, and three decode-window steps per case
(compared as argmax token IDs). A multi-GPU configuration must run that gate on its exact head before
being described as validated.

## The two choices

- **The default, `qwen38-flash-next-single-262k`.** `--draft @DRAFT_DIR@ --spec auto`.
  - Runtime id: `qwen38-flash-next-sage-rexl3-3.67` (the entry's).
  - Gate recipe: `scripts/gates/recipes/qwen38-flash-next-sage-rexl3-3.67.json`.
  - Release requirements: `evals/releases/qwen38-flash-next-sage-rexl3-3.67-v1`.
  - **The draft.** It is the lock's `draft` role, `r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw` at `846786415744bf40a70f6c274d1ff3a7c1fe64ee`: REXL3's 4.00 bpw quantization of `incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0), the engine's validated pair. The launcher fetches it with the target. With a draft, the MTP head is not loaded, and its attention layer leaves the KV plan.
  - **No `--site model_dir`.** Its `site_fields` carry no model directory: an existing local copy maps the target role only, and this choice needs the draft role too. It is served from the packs the launcher manages.
- **The opt-in MTP choice, `qwen38-flash-next-single-262k-mtp`.** `--spec mtp`, no draft, `--slots 2` (the MTP head drafts only with one active sequence; 16 slots return with batched MTP, gap X219). Every other flag, the environment and the capabilities are the default's.
  - Runtime id: `qwen38-flash-next-mtp-sage-rexl3-3.67` (a choice-level override).
  - Gate recipe: `scripts/gates/recipes/qwen38-flash-next-mtp-sage-rexl3-3.67.json`.
  - Release requirements: `evals/releases/qwen38-flash-next-mtp-sage-rexl3-3.67-v1`.
  - The launcher downloads only the target for it, and `--site model_dir` can point it at an existing local copy.
- **Outputs.** Both choices give the same tokens. A draft only decides how many rows a verify window carries, never which token is committed: drafted == serial and cached == cold are the exactness gate's full-window cases.
- **Where MTP can be faster.** With the 3.05 bpw pack at 2 slots, single-stream long English prose was about 8% slower with DFlash2 (59.7 vs 65.0 tok/s on a 2,048-token greedy essay), because the draft accepts fewer of its tokens there than the MTP head (0.72/0.64/0.56 vs 0.77/0.79/0.68 at depths 1-3). Use the MTP choice for that workload. The gate run on this pack measures both choices again.

## Vision (declared off: tower not built)

REXL3 does not build the Flash-Next vision tower (`unbuilt_vision()`, `crates/server/src/main.rs`),
and this pack carries no vision tensors (its `config.json` still declares `vision_config`).
The profile runs `--no-vision`, and both gate recipes
(`scripts/gates/recipes/qwen38-flash-next-sage-rexl3-3.67.json` and
`qwen38-flash-next-mtp-sage-rexl3-3.67.json`) declare vision off with that reason
(`declared_off.vision`). Images are refused with HTTP 400, and the gate's vision stage checks that
refusal. Vision comes back on when the tower is built and the gate's vision stage passes.

## Open gaps at the configuration freeze

1. **GB10 gate run on this pack.** The `speed_floors` in both gate recipes are carried from the
   3.05 bpw pack (decode 55, prefill 860/860). The gate run on this pack, through
   `scripts/gates/pre_pr.sh` on the exact release head, sets the new performance baseline for it;
   memory at 16 slots, prefix-cache engagement at the real contract and the speculative decoding
   counters under concurrent slots are measured in the same run.
2. **Concurrent-slot MTP drafting.** The MTP head drafts only while one stream decodes
   (`backend.rs`); with 2 or more streams the engine's copy drafter fills in. The default DFlash2
   choice drafts every ready stream in one call.
3. **Hugging Face upload.** Done: the pack is published at revision `8bb1b4d9`, which the lock pins;
   every locked file's size and SHA-256 match the published files.
4. **Nine gates on the freeze build.** doctor, lifecycle, capability, vision, context,
   exactness, prefix_cache, performance, quality on the release binary.
5. **Seal and prod PRs.** `tools/approve_release.sh` seal on the GB10, then the prod promotion chain.
