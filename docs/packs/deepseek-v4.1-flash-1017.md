# Pack sheet: `dsv41-flash-1017-sage-1.55`

**Release v0.1.7 ships version `v5` of this model**, on the engine of every other model. The [release notes](https://github.com/REXL3/REXL3/releases/tag/v0.1.7) list what changed; the rest of this sheet describes the version named next.

Checked against model version `v4` in release `v0.1.5` (source commit `5b710c61554e`, engine release `engine-v0.1.5-5b710c61`, bundle `dsv41-flash-1017-sage-1.55-v4-bundle.tar.gz` inside the release archive `rexl3-runtimes-v0.1.5.tar.gz`, sealed approval sha256 `c3a21d48a8cc713b56d1307f9e0c38ce3ff0707039f6527ab2719e34e8d62145`). Version 4 serves the same pack (revision `c40cf25c`), model lock and server arguments as version 3. Its profile no longer sets `REXL3_DSV41_FAST_MOE`, because the v0.1.5 engine runs the grouped MoE path by default (section 2). Replies differ from version 3 for the same request and seed (v0.1.5 release notes, "Breaking changes"). The approval covers the single-node profile `dsv41-single-262k`; the two-node profile of this pack is its own runtime entry, `deepseek-v4.1-flash-1017-tp2`, with its own sheet ([deepseek-v4.1-flash-1017-tp2](deepseek-v4.1-flash-1017-tp2.md)).

## 1. Identity

| Field | Value | Source |
| --- | --- | --- |
| Runtime id | `dsv41-flash-1017-sage-1.55` | `profile.json` |
| Versions | `v1` (v0.1.0), `v2` (v0.1.3), `v3` (v0.1.4), `v4` (latest, v0.1.5) | `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1017/LATEST` |
| Release tag | version 4 ships in `v0.1.5` (there is no per-runtime tag) | `releases/v0.1.5/manifest.json` |
| Release assets (version 4) | One archive for every runtime of the release, `rexl3-runtimes-v0.1.5.tar.gz`; version 4's sealed approval and its bundle `dsv41-flash-1017-sage-1.55-v4-bundle.tar.gz` are members of it. The qualification evidence archive `dsv41-flash-1017-sage-1.55-v4-evidence.tar.gz` is not a release asset: it is held on the development release, and the sealed approval pins its sha256 (`dc2091d3…`) and every file in it | the release page; `releases/v0.1.5/manifest.json` (`runtime_assets`); `approval.json` (`bundle`, `evidence_asset`) |
| What it serves | DeepSeek-V4.1-Flash-1017 (`DeepseekV41ForCausalLM`, engine family `deepseek_v41`), EXL3 1.55 bits per weight | `MODEL.json`, `model.lock.json` |
| Model repository and revision | `vcruz305/DSV4.1-Flash-1017-SAGE-REXL3-1.55bpw` at `c40cf25cc3148bae95ac27483505c883840bf8a7` | `model.lock.json` |
| Draft or second model | none (speculative decoding uses the pack's own MTP layer) | `model.lock.json` |
| Model licence | see the upstream model card and the LICENSE in the pack | `model.lock.json` |
| Download size | 24 files, 320,275,894,170 bytes (298.3 GiB); free space needed: the remaining bytes plus a reserve | `model.lock.json` |

### Model download

Versions 2 to 4 pin revision `c40cf25c` directly, so the managed download (`./launch.sh --yes setup --accept-model-download`) works. The steps below are needed only for **version 1**, whose lock pins `cba79c67582950ea44a4a449b3bb85b800748a35`. That revision is no longer on Hugging Face (the repository's history was rewritten). The current revision, `c40cf25cc3148bae95ac27483505c883840bf8a7`, holds byte-identical files: every one of the 24 locked files has the same size and SHA-256. Download that revision and point the runtime at it; the runtime verifies every file against the sealed lock before it serves, as it does for a managed download. Reported by @Blackwellboy in #128.

**Version 1, single node (`dsv41-single-262k`)**, from the extracted bundle directory, after `./launch.sh --yes install-deps`:

Downloads without a Hugging Face token are rate-limited (in our run about 12 MB/s unauthenticated against about 86 MB/s with `HF_TOKEN` set); the client reads `HF_TOKEN` from the environment.

```bash
REV=c40cf25cc3148bae95ac27483505c883840bf8a7
MODEL_DIR=$HOME/models/DSV4.1-Flash-1017-SAGE-REXL3-1.55bpw-c40cf25c   # any absolute path you own
# the runtime's private environment already has the Hugging Face client
HF=$(python3 -c 'import json,os;p=os.path.expanduser("~/.local/share/rexl3/dsv41-flash-1017-sage-1.55/python-environment.json");print(json.load(open(p))["hf"])')
"$HF" download vcruz305/DSV4.1-Flash-1017-SAGE-REXL3-1.55bpw --revision "$REV" --local-dir "$MODEL_DIR"
SITE=$HOME/dsv41-site.json
python3 -c 'import json,os,sys;f=os.open(sys.argv[1],os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.write(f,json.dumps({"model_dir":sys.argv[2]}).encode());os.close(f)' "$SITE" "$MODEL_DIR"
./launch.sh --yes setup --site "$SITE"      # verifies the copy; downloads nothing
./launch.sh verify --site "$SITE"
./launch.sh --yes start --site "$SITE"
```

Keep the same `--site` for `status`, `logs` and `stop`. If `$XDG_DATA_HOME` is set, the environment file is under `$XDG_DATA_HOME/rexl3/` instead. The same site file also works for versions 3 and 4, if you already hold a verified copy.

## 2. Profiles

| Profile | Topology | Context window | Slots | Port | Binds | Ready within |
| --- | --- | --- | --- | --- | --- | --- |
| `dsv41-single-262k` (default, the only choice) | single node | 262,144 tokens | 1 | 8940 | `127.0.0.1` | at most 900 s (`readiness_timeout_s`, a ceiling) after model verification |

Source: `profile.json`. Served model name `DSV4.1-Flash-1017-SAGE-REXL3-1.55bpw`. Arguments of the profile: `--slots 1`, `--max-model-len 262144`, `--kv-dtype q4`, `--spec auto`, `--prefix-cache on`, `--no-vision`, `--no-video`. Environment: `REXL3_DSV41_KV=q4`, `REXL3_DSV41_SPEC_LEARN=1`, `REXL3_DSV41_MOE_TOPP=1.0`. Site file: optional; `site_fields` lists `http_host`, `http_port`, `model_dir` and `binary_dir`.

The profile does not set `REXL3_DSV41_FAST_MOE`. The engine runs the grouped MoE path by default for every layer whose experts are all resident; an unset or empty value means on. Only `0`, `off`, `false` or `no` turns it off, and with it the single-node decode graphs, which run only on this path (v0.1.5 release notes, "New features"). Earlier versions set `REXL3_DSV41_FAST_MOE=1`. The sealed version 4 `KNOWN_ISSUES.md` still mentions "the approved FAST_MOE/SPEC_LEARN switches"; that text predates the change.

## 3. What the server accepts

| Capability | Supported | Notes |
| --- | --- | --- |
| Text and streaming | yes | |
| Thinking (reasoning) | yes | Default when a request names no setting: **off** (`GET /v1/models` reports `thinks: false`). Effort names, as a top-level `reasoning_effort` or in `chat_template_kwargs.reasoning_effort`: `none` and `off` turn thinking off; `minimal`, `low`, `medium`, `high`, `max` and `xhigh` turn it on; any other name, an integer included, is refused with HTTP 400. With thinking on and no effort given, the effort is `high` (75) (`KNOWN_ISSUES.md`, "Reasoning-effort names and sampling defaults") |
| Tools | yes | `tool_choice` `auto` and `none` only; at most 64 tools |
| Images | **no** | Refused. The recipe declares vision off with its reason: the tower is implemented and its image features match the upstream reference, but this quantized pack answers solid-colour images wrongly (3 of 10 correct on the single-node probe; 0 of 6 on the two-node probe). The profile carries `--no-vision`, `capabilities.images` is false, and the gate's vision stage checks that the refusal is clean. Vision returns when the pack passes the colour probe (`KNOWN_ISSUES.md`) |
| Constrained JSON (`response_format`) | yes | `json_object` and `json_schema` (`GET /v1/models` lists `text`, `json_object`, `json_schema`; capability `json_schema: true`). Version 3's qualification evidence holds one `json_schema` request, answered with HTTP 200 and the schema's object (`{"x": "ready"}`) |
| Sampling penalties and `logit_bias` | yes | `GET /v1/models` lists `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` under `sampling`, so the server applies them |
| Prefix cache | yes | Automatic (the profile pins no size) |
| Speculative decoding | yes | Automatic (`--spec auto`) |
| Video, audio | no | Refused by the server |

Source: `profile.json` `capabilities`, `KNOWN_ISSUES.md`, and version 3's receipt `qualification/summary.json` with the `GET /v1/models` and boundary records in its evidence. Version 4's receipt is `qualification_allpass/summary.json` (section 6). Everything not listed as supported is refused (user guide section 5.10).

## 4. Sampling and output defaults

A request that leaves out `temperature`, `top_p` or `top_k` gets temperature 1.0 and top_p 0.95 from the pack's `generation_config.json` (the file the model lock pins), and `top_k` 20, the server's fallback; neither the pack nor the upstream model sets `top_k`. `GET /v1/models` reports the same values under `sampling_defaults` for thinking, non-thinking and completions requests, with no penalty (`presence_penalty` and `frequency_penalty` 0.0, `repetition_penalty` 1.0). Requests can set these fields explicitly. Source: `KNOWN_ISSUES.md`, "Reasoning-effort names and sampling defaults". For long reasoning use these defaults rather than temperature 0, and set `max_tokens` to bound a reply (section 5).

## 5. Behaviour to expect

- **Greedy decoding can loop.** At temperature 0 the model sometimes repeats a short phrase until `max_tokens` (`KNOWN_ISSUES.md`). In version 3's quality run (greedy, thinking off, 8,192-token budget) 7 of 180 text prompts ran to the budget and were counted incorrect: two gsm8k, one ifeval and four hard_reasoning (section 6).
- Image input is refused by design in this version (section 3).
- **Free memory is tight at this window.** On version 3, the lowest `MemAvailable` the baseline gate sampled was 1.32 to 1.40 GiB per run (section 6). Keep other work off the host.
- **Version 4 (v0.1.5): free memory can fall below 1 GiB at a full-window request.** On a stock GB10 with this profile, a multi-needle request that fills the 262,144-token window can take `MemAvailable` below 1 GiB. The version 4 qualification run recorded a minimum of 830.5 MiB over the run, during the full-window context requests. An independent run with the v0.1.5 release binary and the shipped arguments was stopped by its own 1 GiB guard while `MemAvailable` was below 0.97 GiB and still falling, so its lowest point was not observed. Every gate passed; this is about the margin, not a failed gate. The sealed `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1017/v4/KNOWN_ISSUES.md` gives 2.605 GiB as the minimum over the whole run: that figure is out of date, and the sealed file cannot be edited. Expect less than 1 GiB of headroom near the full window (v0.1.5 release notes, "Known issues").
- Model files are verified in full on every start and the model tree is read-only (`KNOWN_ISSUES.md`, "Existing model copies").
- The sealed `profile.json` still records `qualification.state: unverified`, and the sealed `KNOWN_ISSUES.md` still calls this entry a frozen configuration whose GB10 receipt is pending, with reference figures from an earlier head. The sealed files cannot be edited. The qualification of this version is its evidence archive (section 6); where the two differ, the evidence is the record of what was measured.

## 6. Measured behaviour

Version 4's qualification is its evidence archive `dsv41-flash-1017-sage-1.55-v4-evidence.tar.gz`, with the receipt `qualification_allpass/summary.json`. Both are pinned by the sealed version 4 approval, whose receipt identity names the v0.1.5 release binary (engine `0.1.5`, commit `5b710c61554e`, `rexl3-serve` `438ecd86…`). This sheet does not yet restate version 4's figures. The figures below are **version 3's**, on the v0.1.4 binary. Version 4 changes the engine and its replies (v0.1.5 release notes, "Breaking changes"), so they describe the previous version, not this one. For version 4's free memory at the full window, see section 5.

Version 3's figures are from its evidence archive `dsv41-flash-1017-sage-1.55-v3-evidence.tar.gz` (named in the version 3 approval): one GB10, profile `dsv41-single-262k` (1 slot, window 262,144, KV cache q4, speculative decoding on, vision off). Every gate ran fresh on the release binary (engine `0.1.4`, commit `5dc1d10c4cee`, `rexl3-serve` `bdb996b3…`) in one full chain; none was carried from an earlier build.

Realistic workload first. During the Q200 text run (180 requests, one at a time, thinking off, greedy, `max_tokens` 8,192; client on the same host as the server), the 173 requests that finished with `stop` generated a median of 43.1 tok/s each, measured as completion tokens over the client's wall time for that request including its prompt (40,906 completion tokens in 1,077 s of request time). The 7 requests that ran to the budget are left out of this figure because their repeated text would inflate it (`q200/summary.json`, `text180.e2e_throughput.stopped_rows_only`). These are different prompts and replies from the 256-token gate replies below, so the two speeds are not comparable.

Baseline gate on the release binary (three runs, each a fresh server; each figure is the median of the three run results; `performance/performance-cases.json`, per-run detail in `gb10/runN/RESULT.json`):

| Quantity | Method | Value |
| --- | --- | --- |
| Generation speed, one stream | 5 streamed replies of 256 tokens per run, speculative decoding on, short context; per-run median of the 5 | 30.4 tok/s (29.9 to 30.4); floor 18 |
| Prompt speed at 50% window fill | one cold prompt of 131,092 tokens (a needle-in-a-haystack fill) per run, about 102 s | 1,283 tok/s (1,282 to 1,293); floor 700 |
| Prompt speed at full window fill | one cold prompt of 261,976 tokens (needle fill plus a tool call) per run, about 252 s | 1,038 tok/s (1,035 to 1,041); floor 400 |
| Lowest free memory during the baseline runs | minimum `MemAvailable` the gate sampled in each run | 1.32 to 1.40 GiB; swap use under 0.01 GiB |

Draft acceptance over each baseline run was 0.60 (581 accepted of 969 drafted tokens, `spec` in the run results).

Other gates (`qualification/summary.json`, all 11 gates PASS):

| Gate | Result | Recorded in |
| --- | --- | --- |
| Doctor | 9 of 9 | `doctor/doctor-cases.json` |
| Lifecycle | 10 of 10 (boot, serve, stop and leak checks, then a restart in a new process with the same reply; boot to ready took 49.9 s and 36.7 s, stop 2.9 s and 1.4 s) | `lifecycle/lifecycle-cases.json` |
| Capability, boundary | 5 of 5 each (boundary includes the `json_schema` request answered above) | `qualification/summary.json` |
| Vision | 2 of 2 under the declaration in section 3: an image is refused, and a text request after the refused image is answered. No image is understood in this version | `qualification/summary.json` |
| Context | 8 of 8 (needles at 10%, 50%, 90% and 33/66/90% depth in windows of 131,072 and 262,144 tokens) | `qualification/summary.json` |
| Exactness | 69 of 69 cases (28 drafted equals serial, including one at the full 262,144-token window; 5 chunked prefill equals whole prefill at 512-token chunks and the default, the longest a prompt of about 60,000 tokens; 33 reply captures byte-identical to the pinned baseline; 3 prefix cache, including cached equals cold at the full window) | `exactness/exactness-cases.json` |
| Prefix cache | gate passes; a shared prefix is served from the cache and the reply is identical to the same request without the cache (84 checks, 0 failures, 25 hits) | `exactness/prefix-cache.log` |
| Performance, performance smoke | 4 of 4, 3 of 3 | `performance/performance-cases.json` |
| Quality | 5 of 5 suites at or above their floors | `quality/quality-cases.json` |

Quality: the Q200 suite, reasoning effort off (`chat_template_kwargs: {"reasoning_effort": "off"}`), text suites greedy (temperature 0) with `max_tokens` 8,192; the tool-calling suite with `max_tokens` 8,192 and one thread; one GB10, one slot, one client worker on the same host. Q200 total 182 of 200 (91.0%). A reply that ran to the budget counts as incorrect, whatever the grader said of the partial answer; 7 text rows did (section 5). Recorded in `q200/summary.json` and `quality/quality-cases.json`. These are this pack's own regression baseline, not a claim of absolute quality:

| Suite | Correct | Accuracy | Floor |
| --- | --- | --- | --- |
| gsm8k | 78 of 80 (the two misses ran to the budget) | 97.5% | 96.25% |
| humaneval | 40 of 40 | 100% | 95% |
| ifeval | 35 of 40 (one miss ran to the budget) | 87.5% | 82.5% |
| hard_reasoning | 16 of 20 (graded by an independent manual review, blind to the run; the four misses ran to the budget) | 80.0% | 80% |
| BFCL tool calling (20 hard cases) | 13 of 20 | 65.0% | 55% |

hard_reasoning is exactly at its floor. Every figure in this section is version 3's; none is carried from another version, build or pack.

## 7. Limits of this release

- One GB10 only; one slot; window 262,144 tokens. For the 1,048,576-token window on two GB10s, use the separate two-node entry (`deepseek-v4.1-flash-1017-tp2`).
- Image input, video and audio are refused (section 3).
- Version 3's Q200 was run with reasoning effort off only; quality with thinking on is not measured.
- The gates in section 6 are version 3's qualification; no 24-hour soak is part of them. Version 4's qualification is its own evidence archive (section 6).
- The quality figures are one run on one GB10; a later version is held to them with a stated noise allowance, not to a fixed target.
- The engine was qualified for this exact commit and binary; a different engine build is not covered by this sheet.
- NVIDIA driver: versions 3 and 4 accept any 580-branch build from 580.142. A build after 580.178.04 (the highest this release was qualified on) prints the warning `DRIVER_NOT_YET_QUALIFIED` and continues, and is not covered by the qualification evidence. Both driver packages (`libnvidia-compute-580` and `nvidia-utils-580`) must be the same build (`dependencies.lock.json`). See section 4.5 of the [user guide](../USER_GUIDE.md). Version 1 pins one exact build; see "Known issues" in the [v0.1.1 release notes](../../releases/v0.1.1/NOTES.md).

## 8. Where to look next

- This version's `KNOWN_ISSUES.md`: `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1017/v4/KNOWN_ISSUES.md`. Its free-memory figure is out of date (section 5).
- The [v0.1.5 release notes](../../releases/v0.1.5/NOTES.md), "Known issues" and "Breaking changes"
- The user guide: [USER_GUIDE](../USER_GUIDE.md)
- Reporting a problem: user guide section 11
