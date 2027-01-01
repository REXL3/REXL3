# Pack sheet: `dsv41-flash-1017-sage-rexl3-1.55`

**Release v0.1.7 ships version `v5` of this model**, on the engine of every other model. The [release notes](https://github.com/REXL3/REXL3/releases/tag/v0.1.7) list what changed; the rest of this sheet describes the version named next.

Checked against model version `v3` in release `v0.1.4` (source commit `5dc1d10c4cee`, engine release `engine-v0.1.4-5dc1d10c`, bundle asset `dsv41-flash-1017-sage-rexl3-1.55-v3-bundle.tar.gz`, sealed approval sha256 `b7f27e0b7622e6d29bdf3453e1ca0c369a8f4adde548ad9148d80fc5b9351f5a`). Version 3 serves the same pack (revision `c40cf25c`) and profile as version 2. It declares structured output (`json_schema`), and its recipe declares vision off with a reason instead of carrying a dated exception (section 3).

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `dsv41-flash-1017-sage-rexl3-1.55` | `profile.json` |
| Versions | `v1` (v0.1.1, v0.1.2), `v2` (v0.1.3), `v3` (latest, v0.1.4) | `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1017-tp2/LATEST` |
| Release tag | version 3 ships in `v0.1.4` (there is no per-runtime tag) | `releases/v0.1.4/manifest.json` |
| Release assets (version 3) | `dsv41-flash-1017-sage-rexl3-1.55-v3-approval.json`, `dsv41-flash-1017-sage-rexl3-1.55-v3-bundle.tar.gz`. The qualification evidence archive `dsv41-flash-1017-sage-rexl3-1.55-v3-evidence.tar.gz` is not a release asset: it is held on the development release, and the sealed approval pins its sha256 (`b1ef259b…`) and every file in it | the release page; `approval.json` (`evidence_asset`) |
| What it serves | DeepSeek-V4.1-Flash-1017 (`DeepseekV41ForCausalLM`, engine family `deepseek_v41`), EXL3 1.55 bits per weight quantized with SAGE, on two GB10 nodes (tensor parallel, 2 ranks). SAGE is our own mixed-precision quantization method for EXL3. The method is not published. | `MODEL.json`, `model.lock.json` |
| Model repository and revision | `vcruz305/DSV4.1-Flash-1017-SAGE-REXL3-1.55bpw` at `c40cf25cc3148bae95ac27483505c883840bf8a7` | `model.lock.json` |
| Draft or second model | none (speculative decoding uses the pack's own MTP layer) | `model.lock.json` |
| Model licence | see the upstream model card and the LICENSE in the pack | `model.lock.json` |
| Download size | 24 files, 320,275,894,170 bytes (298.3 GiB); both nodes need their own copy; free space needed: the remaining bytes plus a reserve | `model.lock.json`, `docs/SETUP.md` |

This is the same pack as the single-node entry `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1017/` (runtime `dsv41-flash-1017-sage-1.55`, profile `dsv41-single-262k`, [its sheet](deepseek-v4.1-flash-1017.md)). The two entries are separate runtime units with their own approvals; this sheet covers the two-node entry only.

### Model download

The two-node profile does not download: each node needs its own complete copy of the locked files. Download revision `c40cf25cc3148bae95ac27483505c883840bf8a7` on the leader and on the follower, or copy the directory (any Hugging Face client works; the runtime's own one is under `~/.local/share/rexl3/dsv41-flash-1017-sage-rexl3-1.55/`), then set `nodes.leader.model_dir` and `nodes.follower.model_dir` in your two-node site file to those paths (`docs/SETUP.md`, "Required two-node site and pre-staged ranks"). `setup` and `verify` check both copies over SSH.

Versions 2 and 3 pin `c40cf25c`. Version 1 pins `cba79c67582950ea44a4a449b3bb85b800748a35`, a revision that is no longer on Hugging Face (the repository's history was rewritten). `c40cf25c` holds byte-identical files (every one of the 24 locked files has the same size and SHA-256), so the same copy serves version 1, which verifies every file against its sealed lock before it serves. Reported by @Blackwellboy in #128. Downloads without a Hugging Face token are rate-limited; the client reads `HF_TOKEN` from the environment.

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `dsv41-tp2-1m` (default, and the only profile) | two nodes, tensor parallel (2 ranks) | 1,048,576 tokens | 1 | 8940 | the leader's management `address` from the site file (the profile's `127.0.0.1` default is not used for two nodes; `KNOWN_ISSUES.md`, "TP=2 adapter") | at most 900 s (`readiness_timeout_s`, a ceiling) after model verification |

Source: `profile.json`. Served model name `DSV4.1-Flash-1017-SAGE-REXL3-1.55bpw`. Arguments of the profile: `--slots 1`, `--max-model-len 1048576`, `--kv-dtype q4`, `--spec auto`, `--prefix-cache on`, `--no-vision`, `--no-video`, with the tensor-parallel arguments (`--tp-ranks 2`, `--tp-connect-timeout 300`, `--tp-ready-timeout 900`, `--tp-peer-timeout 60`, `--shutdown-grace 5`). Environment: `REXL3_DSV41_KV=q4`, `REXL3_DSV41_FAST_MOE=1`, `REXL3_DSV41_SPEC_LEARN=1`, `REXL3_DSV41_MOE_TOPP=1.0`, `NCCL_MAX_NCHANNELS=4`, and the site's fabric interface and HCAs.

The profile needs two GB10s joined by a RoCE link and a site file (user guide section 4.6): the site supplies `nodes` (exactly `leader` and `follower`, each with its address, fabric address, user, model and binary directories), `http_port`, `tp_port`, `fabric_interface` and the `hca` rail list; the sealed `config/cluster.tp2-1m.json` example network is never used as a default (`KNOWN_ISSUES.md`, "TP=2 adapter"). The expert weights and the KV cache are split across the two ranks, about half on each.

**An API key is required from v0.1.4.** The leader listens on its address from the site file, and the v0.1.4 `rexl3-serve` does not start on a network address without a key. Make a key file (one line of 16 to 512 visible characters, `chmod 600`) on the controller and on the leader, and name both in the site file as `api_key_file` and `nodes.leader.api_key_file`. Clients then send `Authorization: Bearer <key>`; the health routes stay open. See the v0.1.4 release notes, "Breaking changes".

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | Default when a request names no setting: **off** (`GET /v1/models` reports `thinks: false`). Effort names, as a top-level `reasoning_effort` or in `chat_template_kwargs.reasoning_effort`: `none` and `off` turn thinking off; `minimal`, `low`, `medium`, `high`, `max` and `xhigh` turn it on; any other name, an integer included, is refused with HTTP 400. With thinking on and no effort given, the effort is `high` (75) (`KNOWN_ISSUES.md`, "Reasoning-effort names and sampling defaults") |
| Tools | yes | `tool_choice` `auto` and `none` only; at most 64 tools |
| Images | **no** | Refused with HTTP 400. The recipe declares vision off with its reason: on this quantized pack the tower answered 0 of 6 solid colours correctly in a two-node probe. The profile carries `--no-vision`, `capabilities.images` is false, and the gate's vision stage checks that the refusal is clean. Vision returns when the pack passes that probe (`KNOWN_ISSUES.md`) |
| Constrained JSON (`response_format`) | yes | `json_object` and `json_schema` (`GET /v1/models` lists `text`, `json_object`, `json_schema`; capability `json_schema: true`). The qualification evidence holds one `json_schema` request, answered with HTTP 200 and the schema's object (`{"x": "ready"}`) |
| Sampling penalties and `logit_bias` | yes | `GET /v1/models` lists `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` under `sampling`, so the server applies them |
| Prefix cache | yes | Automatic (the profile pins no size) |
| Speculative decoding | yes | Automatic (`--spec auto`) |
| Video, audio | no | Refused by the server |

Source: `profile.json` `capabilities`, `KNOWN_ISSUES.md`, the receipt `tp2/qualification/summary.json`, and the `GET /v1/models` and boundary records in the qualification evidence. Everything not listed as supported is refused (user guide section 5.10).

## 4. Sampling and output defaults

A request that leaves out `temperature`, `top_p` or `top_k` gets temperature 1.0 and top_p 0.95 from the pack's `generation_config.json` (the file the model lock pins), and `top_k` 20, the server's fallback; neither the pack nor the upstream model sets `top_k`. `GET /v1/models` reports the same values under `sampling_defaults` for thinking, non-thinking and completions requests, with no penalty. Requests can set these fields explicitly. Source: `KNOWN_ISSUES.md`, "Reasoning-effort names and sampling defaults". For long reasoning use these defaults rather than temperature 0, and set `max_tokens` to bound a reply (section 5).

## 5. Behaviour to expect

- **Greedy decoding can loop.** At temperature 0 the model sometimes repeats a short phrase until `max_tokens` (`KNOWN_ISSUES.md`, "Greedy decoding can loop"). In this version's quality run (greedy, thinking off, 32,768-token budget) 7 of 180 text prompts ran to the budget and were counted incorrect: two gsm8k, one ifeval and four hard_reasoning (section 6).
- **A full-window prompt is slow to its first token.** A cold prompt of about 1,048,000 tokens took about 32 minutes to prefill in the baseline gate (section 6). One slot: a request sent meanwhile waits behind it. A shorter prompt costs nothing extra.
- **Long timeouts at this window.** Because `--max-model-len` is above 524,288, the server raises its request, prefill, decision and queue timeouts and the TP peer timeout to 14,400 s, so the profile's `--tp-peer-timeout 60` becomes 14,400 s: a stalled peer is declared lost only after that long (`KNOWN_ISSUES.md`).
- Image input is refused by design in this version (section 3).
- Model files are verified in full on every start and the model tree is read-only (`KNOWN_ISSUES.md`, "Existing model copies"). All ranks must pass payload, binary, native-version and dependency identity checks before the group starts, and readiness requires an actual smoke reply, not a health 200 alone (`KNOWN_ISSUES.md`, "TP=2 adapter").
- Frames between the two nodes after the rank rendezvous are not encrypted or authenticated: keep the link between them private (v0.1.4 release notes, "Known issues").
- The sealed `profile.json` still records `qualification.state: unverified`, and the sealed `KNOWN_ISSUES.md` describes the frozen configuration before qualification (it says so itself: where it says "pending", it describes the entry before its release qualification). The qualification of this version is the evidence archive (section 6); where the two differ, the evidence is the record of what was measured.

## 6. Measured behaviour

All figures are from this version's evidence archive `dsv41-flash-1017-sage-rexl3-1.55-v3-evidence.tar.gz` (named in the sealed approval) unless stated: two GB10 nodes, tensor parallel (2 ranks), profile `dsv41-tp2-1m` (1 slot, window 1,048,576, KV cache q4, speculative decoding on, vision off). Every gate ran fresh on the release binaries (engine `0.1.4`, commit `5dc1d10c4cee`, `rexl3-serve` `bdb996b3…`, `rexl3-cluster` `ea7502f7…`) in one full chain; none was carried from an earlier build or pack.

Realistic workload first. During the Q200 text run (180 requests, one at a time, thinking off, greedy, `max_tokens` 32,768; client on a host remote from the leader), the 173 requests that finished with `stop` generated a median of 55.9 tok/s each, measured as completion tokens over the client's wall time for that request including its prompt (40,906 completion tokens in 848 s of request time, 48.2 tok/s in aggregate). The 7 requests that ran to the budget are left out of this figure because their repeated text would inflate it (`tp2/quality/q200/summary.json`, `text180.e2e_throughput.stopped_rows_only`). These are different prompts and replies from the 256-token gate replies below, so the two speeds are not comparable.

Baseline gate on the release binaries (three runs, each a fresh server; each figure is the median of the three run results; `tp2/performance/performance-cases.json`, per-run detail in `tp2/performance/runs/run-0N-RESULT.json`):

| Quantity | Method | Value |
| --- | --- | --- |
| Generation speed, one stream | 5 streamed replies of 256 tokens per run, speculative decoding on, short context; per-run median of the 5 | 37.6 tok/s (37.5 to 37.7); floor 18 |
| Prompt speed at 50% window fill | one cold prompt of 524,292 tokens (a needle-in-a-haystack fill) per run, about 589 s | 891 tok/s (890 to 892); floor 700 |
| Prompt speed at full window fill | one cold prompt of 1,048,396 tokens (needle fill plus a tool call) per run, about 1,900 s | 550 tok/s (548 to 552); floor 400 |
| Lowest free memory during the baseline runs | minimum `MemAvailable` the gate sampled on the leader node (rank 0) in each run | 47.1 GiB in each run, no swap |

Draft acceptance over each baseline run was 0.60 (581 accepted of 969 drafted tokens, `spec` in the run results). The follower's memory is not sampled by the gate.

Other gates (`tp2/qualification/summary.json`, all 11 gates PASS):

| Gate | Result | Recorded in |
| --- | --- | --- |
| Doctor | 9 of 9 | `tp2/doctor/doctor-cases.json` |
| Lifecycle | 10 of 10 (boot, serve, stop and leak checks on both ranks, then a restart in new processes with the same reply; boot to ready took 18.3 s and 17.6 s, stop 3.8 s and 4.6 s) | `tp2/lifecycle/lifecycle-cases.json` |
| Capability, boundary | 5 of 5 each (boundary includes the `json_schema` request answered above) | `tp2/qualification/summary.json` |
| Vision | 2 of 2 under the declaration in section 3: an image is refused with HTTP 400, and a text request after the refused image is answered. No image is understood in this version | `tp2/qualification/summary.json` |
| Context | 16 of 16 (needles at 10%, 50%, 90% and 33/66/90% depth in windows of 131,072, 262,144, 524,288 and 1,048,576 tokens) | `tp2/qualification/summary.json` |
| Exactness | 68 of 68 cases (27 drafted equals serial: 24 cases, 6 prompts each greedy and with three seeds, plus speculation, seed and coverage checks; 6 chunked prefill equals whole prefill at chunk sizes 128 and 256 and the default, the longest a 1,047,526-token prompt; 33 reply captures byte-identical to the pinned baseline; 2 prefix cache) | `tp2/exactness/exactness-cases.json` |
| Prefix cache | gate passes; a shared prefix is served from the cache and the reply is identical to the same request without the cache (84 checks, 0 failures, 25 hits) | `tp2/exactness/prefix-cache/check_prefix_cache.log` |
| Performance, performance smoke | 4 of 4, 3 of 3 | `tp2/performance/performance-cases.json` |
| Quality | 5 of 5 suites at or above their floors | `tp2/quality/quality-cases.json` |

A separate check outside the sealed receipt, on the same binaries and servers at the full window of 1,048,576 tokens, found drafted output equal to serial output and cached output equal to cold output. Its record is not part of the evidence archive.

Quality: the Q200 suite, reasoning effort off (`chat_template_kwargs: {"reasoning_effort": "off"}`), text suites greedy (temperature 0) with `max_tokens` 32,768; the tool-calling suite with `max_tokens` 32,768 and one thread; two GB10s, one slot, one client worker on a host remote from the leader. Q200 total 182 of 200 (91.0%). A reply that ran to the budget counts as incorrect, whatever the grader said of the partial answer; 7 text rows did (section 5). Recorded in `tp2/quality/q200/summary.json` and `tp2/quality/quality-cases.json`. These are this pack's own regression baseline, not a claim of absolute quality:

| Suite | Correct | Accuracy | Floor |
| --- | --- | --- | --- |
| gsm8k | 78 of 80 (the two misses ran to the budget) | 97.5% | 95% |
| humaneval | 40 of 40 | 100% | 95% |
| ifeval | 35 of 40 (one miss ran to the budget) | 87.5% | 82.5% |
| hard_reasoning | 16 of 20 (graded by an independent manual review, blind to the run; the four misses ran to the budget) | 80.0% | 70% |
| BFCL tool calling (20 hard cases) | 13 of 20 | 65.0% | 55% |

No figure from an earlier version, build or pack is carried here.

## 7. Limits of this release

- Two GB10 nodes only, tensor parallel; the single-node profile of this pack is a separate entry (section 1).
- One slot; concurrent requests queue, and a full-window prompt holds the slot for about half an hour (section 5).
- Image input, video and audio are refused (section 3).
- Q200 was run with reasoning effort off only; quality with thinking on is not measured.
- The gates in section 6 are the qualification of this version; no 24-hour soak is part of them. The follower node's memory is not sampled by the gate.
- The quality figures are one run on one cluster; a later version is held to them with a stated noise allowance, not to a fixed target.
- The engine was qualified for this exact commit and binaries; a different engine build is not covered by this sheet.
- NVIDIA driver: version 3 accepts any 580-branch build from 580.142. A build after 580.178.04 (the highest this release was qualified on) prints the warning `DRIVER_NOT_YET_QUALIFIED` and continues, and is not covered by the qualification evidence. Both driver packages must be the same build on every node. NCCL: `libnccl2` 2.30.7 or later on major version 2, the same version on both nodes (`dependencies.lock.json`). See section 4.5 of the [user guide](../USER_GUIDE.md). Version 1 pins one exact driver build; see "Known issues" in the [v0.1.1 release notes](../../releases/v0.1.1/NOTES.md).

## 8. Where to look next

- This version's `KNOWN_ISSUES.md`: `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1017-tp2/v3/KNOWN_ISSUES.md`
- The v0.1.4 release notes, "Known issues" and "Breaking changes"
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
- Reporting a problem: user guide section 11
