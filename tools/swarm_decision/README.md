# Swarm decision harness: Nemotron 3.5 Decision 8B on REXL3

Tools to bring up `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` on REXL3's `POST /v1/decisions`, prove it against the
reference server, and run a small decision-routed swarm on top of it.

| File | What it does |
| --- | --- |
| `cases.py` | The 25 fixed cases: 10 routing, 8 output-judging, 7 guardrail |
| `router_eval_prompts.json` | 16 synthetic router regression prompts written for REXL3 |
| `scripts/generate_golden.py` | Runs the 25 cases on a **reference** server, writes `golden_parity.json` |
| `scripts/verify_parity.py` | Replays the golden on **REXL3**, reports probability delta, argmax match, p50/p95 |
| `scripts/decision_regression_gate.py` | Golden replay plus the router prompt suite, with the same strict golden defaults as `verify_parity.py` |
| `swarm_orchestrator.py` | Router + confidence gate + output judge on `/v1/decisions`, workers on `/v1/chat/completions` |

These files are Python standard library only. No venv, no `pip install`. Building EXL3 calibration rows is a separate
purpose and is not part of this harness.

## Status: read this first

This directory is the tools half of the Nemotron 3.5 Decision series. Issue #239 tracks the series. The engine
work these scripts call is split: #243 is part (a), the shared decision-read capability, and part (b) is the
upcoming `nemotron_decision` family and `/v1/decisions` endpoint pull request. The scripts here have offline unit
tests. This pull request does not include a golden file, a parity report, or a full-context GPU receipt.

| Part | What this PR records | What it does not record |
| --- | --- | --- |
| Harness scripts and cases | Offline `unittest` coverage of the pure comparison helpers | A live `/v1/decisions` run on this head |
| Strict golden defaults | `0.02` probability delta and `1.0` argmax match, shared by both gates | A passing parity report under those defaults |
| Device kernels, real weights, earlier quality scores | Those numbers belong to issue #239 | A method block (hardware, commit, command, context length, date) for any figure kept here |

Device figures, kernel-gate counts, and any earlier parity result live on #239. This README does not restate them.
The parity report is not in this pull request, and the repo standard is the full 131,072 window. Full-context
validation and a pinned reference vLLM image digest will be run on the GX10 once #239 is settled.

The five decision components named by the split family work are:

- `nemotron_decision_protocol`
- `modelopt_fp8_nvfp4_loader`
- `bidirectional_attention_q32kv8_h128`
- `yarn_rope_llama4_scaling`
- `decision_prefill_engine`

Those five names stay out of `BUILT_COMPONENTS` until a maintainer gate. Until that gating lands, `rexl3-serve`
requires `REXL3_ALLOW_UNGATED_COMPONENTS=1`.

## Parity defaults

`verify_parity.py` and `decision_regression_gate.py` share the same strict golden defaults:

- `--max-prob-delta` / `--max-golden-prob-delta`: **0.02**
- `--min-argmax-match` / `--min-golden-argmax`: **1.0**
- `--near-tie-margin`: **0.02**

How those numbers are derived:

1. **Argmax 1.0** is selected-answer agreement after near-ties are set aside. An argmax flip counts against the
   gate only when the live selected label's reference probability is more than `--near-tie-margin` below the
   reference top label. A flip whose live label sits at or inside that gap is reported separately as a near-tie
   and does not fail the run. A flip to a third label farther below the reference top still fails, even when the
   reference top two labels themselves sit inside `--near-tie-margin`.
2. **Probability delta 0.02** is a parity bar between implementations at the same precision, not a bound for
   comparing a quantized model. It is the original `verify_parity.py` starting-point limit, not a measurement of
   the current EXL3 pack. The walkthrough below records and replays the same checkpoint on both sides so this
   bar applies. With `--max-prob-delta 0.02` and `--near-tie-margin 0.02`, an argmax flip whose reference gap
   from the top label to the live label is between `0.02` and `0.04` can still keep every per-label probability
   within `0.02`, so it passes the probability-delta gate and fails the argmax gate.
3. The defaults were **not** fitted to a passing run. Issue #239 records that a saved same-precision golden can
   fail this strict gate. Until maintainers settle that numeric contract, this PR does not ship a second, looser
   golden gate.

The regression gate still has its own router-suite thresholds. `--max-golden-score-delta 0.60` and the
`--min-label-auroc` / agreement defaults `0.75` / `0.90` / `0.90` / `0.95` are initial smoke-test starting
thresholds. They were not empirically fitted to a passing run. Those numbers apply to the labeled prompt file, not
to the golden probability contract. With the current 16-row fixture, `0.90` agreement allows one flip and `0.95`
allows zero flips.

## 1. Prerequisites (on the GX10 / GB10)

- Ubuntu 24.04 ARM64 and the CUDA 13.0 toolkit, with `nvcc` on `PATH` or `CUDA_HOME` set
  (`SOURCE_BUILD.md` at the repository root has the exact setup)
- Rust `1.89.0` (`rust-toolchain.toml`), Python 3.10 or newer
- About 8 GB of disk for the checkpoint
- Memory: 15.8 GiB of weights, plus 233,492 bytes per token of the longest read
  (7.1 GiB at `--max-model-len 32768`, 28.5 GiB at the full 131,072)
- For the golden: a reference server for this model (step 3)

The commands below still show `--max-model-len 32768` because that is the budget used by the earlier development
runs recorded in #239. The validation this repository requires is the full 131,072 window.

## 2. Download the checkpoint

This walkthrough uses one checkpoint on both sides so the strict `0.02` gate is a same-precision comparison.
The commands below download, record, and serve the NVFP4 checkpoint. A BF16 pairing is the same procedure with
`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` on the reference, in `--model`, and on REXL3. Serving NVFP4 against
a BF16 golden is a quantized comparison; `0.02` does not apply to that pairing.

```bash
hf download nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 --local-dir ~/models/nemotron-3.5-decision-8b-nvfp4
```

REXL3 reads `config.json`, `decision.json`, `tokenizer.json` and `model.safetensors` from that folder. Use of the
checkpoint is governed by the OpenMDW 1.1 license (the model card has the full terms): keep its `LICENSE` and `NOTICE`
with it.

## 3. Generate the golden on the reference server

Start the reference (the model card's vLLM image) on the same NVFP4 checkpoint step 2 downloaded and step 6
serves. `VLLM_BATCH_INVARIANT=1` makes its scores repeatable. Pin the image by digest when recording a golden
that others must reproduce; this PR does not yet record that digest.

`generate_golden.py --model` defaults to `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`. This NVFP4 walkthrough
must pass `--model nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`. Recording a BF16 golden and then serving NVFP4
in step 6 would compare a quantized model with a BF16 reference, and the `0.02` same-precision bar would not
apply.

```bash
docker run --rm --gpus all --shm-size=1g -p 127.0.0.1:8000:8000 -e VLLM_BATCH_INVARIANT=1 vllm/vllm-openai:nemotron-3.5-decision-8b nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 --host 0.0.0.0 --port 8000 --max-model-len 32768 --max-num-batched-tokens 32768
```

Then, from the repository root:

```bash
python3 tools/swarm_decision/scripts/generate_golden.py --endpoint http://127.0.0.1:8000 --model nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 --output tools/swarm_decision/golden_parity.json
```

- 50 reads: 25 cases, each in accurate and fast mode.
- It posts the System One body to `/v1/systemone` with `read_kwargs.decision_attention_layout`, which is what vLLM and
  SGLang take. It stores the REXL3 form of each request for the replay.
- `--model` defaults to `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`. Pass `--model` when the reference serves a
  different checkpoint. This walkthrough serves NVFP4, so it passes the NVFP4 name.
- If that image has no ARM64 build, generate the golden on another Blackwell machine and copy the JSON over.
- **Stop the reference server** before starting REXL3, so the two do not share the GPU.
- Goldens recorded from the vLLM image are only comparable on cases whose state or question text does not contain
  control-token spellings such as `<|im_start|>`. On those strings the image counts more input tokens than the
  checkpoint's own `decision_utils` preparation (and #240), which trips `verify_parity.py`'s equal-input-token-count
  check. Keep the suite free of such text.

## 4. Build REXL3 with CUDA

```bash
cargo +1.89.0 build --release --locked
```

`nvcc` compiles every `crates/cuda/csrc/*.cu` for `sm_121`. The decision family adds:

- `crates/cuda/csrc/decision_glue.cu`
- `crates/cuda/csrc/decision_rope.cu`
- `crates/cuda/csrc/decision_attn.cu`

A compile error here is a real finding. Fix it in the `.cu` file and keep its host twin in
`crates/cuda/src/decision_*.rs` saying the same thing.

## 5. Run the kernel gate before serving

```bash
cargo +1.89.0 test --release -p gb-cuda --test decision_kernels -- --nocapture
```

Six tests compare every new kernel with its CPU twin on the device, and the tensor-core GEMM at this model's shapes.
All six must pass. If one fails, stop: the model's answers are not to be trusted, whatever step 7 prints.

Optional, and it also runs on a machine with no GPU: the kernel sources under CPU emulation.

```bash
REXL3_DECISION_KERNEL_CHECK=1 cargo test -p gb-cuda --test decision_kernel_sources -- --nocapture
```

## 6. Serve REXL3

```bash
REXL3_ALLOW_UNGATED_COMPONENTS=1 target/release/rexl3-serve --model ~/models/nemotron-3.5-decision-8b-nvfp4 --allow-unvalidated-pack --served-model-name nemotron-decision --port 9200 --slots 16 --max-model-len 32768
```

- `REXL3_ALLOW_UNGATED_COMPONENTS=1`: the five decision components are not in `BUILT_COMPONENTS` until maintainer
  gating. A default boot is refused by name without this override.
- `--allow-unvalidated-pack`: the checkpoint is not on this release's validated list.
- `--max-model-len 32768`: the longest read used by the earlier development commands. Raise it to 131072 for the
  full-window validation this repository requires.
- Wait for `/health` to answer, then try one request:

```bash
curl --fail-with-body http://127.0.0.1:9200/v1/decisions -H 'Content-Type: application/json' -d '{"state": {"ticket": "The service is down. All users are affected."}, "mode": "accurate", "questions": {"team": {"type": "choice", "instructions": "Which team should handle this ticket?", "criteria": {"billing": "Payments and invoices", "operations": "Service outages"}}, "down": {"type": "noul", "instructions": "Is the service down?"}}}'
```

The answer has `answers.team.choice`, `answers.team.probabilities`, `answers.down.noul` (the probability of true), a
`confidence` for each, and `usage.input_tokens`. `"mode": "fast"` packs every question behind one copy of the state.

## 7. Verify parity

```bash
python3 tools/swarm_decision/scripts/verify_parity.py --golden tools/swarm_decision/golden_parity.json --endpoint http://127.0.0.1:9200 --report tools/swarm_decision/parity_report.json
```

It prints `PARITY PASS` and exits 0, `PARITY FAIL` and exits 2 on a real mismatch, or `PARITY ERROR` and exits 1
when the run itself could not complete (network, file, JSON, or environment). A key or type mismatch in a compared
answer is a `PARITY FAIL` report, not a traceback. An all-error run still writes the JSON report and exits
`PARITY FAIL`. Read the lines in this order:

1. **`input_token_mismatches`** must be 0. If it is not, the two servers built different prompts, and no number after
   it means anything. Fix the prompt first.
2. **`argmax_match_rate`** is the raw selected-answer agreement. **`near_tie_argmax_flips`** lists flips whose
   live selected label sits within `--near-tie-margin` (default 0.02) of the reference top label.
   **`gated_argmax_match_rate`** is the figure compared with `--min-argmax-match` and should be 1.0000.
3. **`max_probability_delta`**: the default limit is 0.02 (`--max-prob-delta`). See **Parity defaults** above.
   This step assumes the golden and the served checkpoint are the same precision, as in steps 2, 3 and 6.
4. **Latency**: `p50` and `p95` per mode. The attention kernel is the correctness-first one (see Known limits).

If parity fails with matching token counts, find out which side is wrong with the CPU reference. It runs the same
arithmetic the device is meant to, on the real weights, with no GPU (slow: a scalar oracle):

```bash
REXL3_ALLOW_UNGATED_COMPONENTS=1 REXL3_DECISION_HOST=1 target/release/rexl3-serve --model ~/models/nemotron-3.5-decision-8b-nvfp4 --allow-unvalidated-pack --served-model-name nemotron-decision --port 9201 --slots 2 --max-model-len 4096
```

```bash
python3 tools/swarm_decision/scripts/generate_golden.py --dialect rexl3 --endpoint http://127.0.0.1:9201 --output tools/swarm_decision/golden_host_reference.json --request-timeout 3600
```

```bash
python3 tools/swarm_decision/scripts/verify_parity.py --golden tools/swarm_decision/golden_host_reference.json --endpoint http://127.0.0.1:9200 --max-prob-delta 0.001
```

- Device equals the CPU reference, both differ from vLLM: the arithmetic's definition differs. Look at the prompt and
  the quantizer, not the kernels.
- Device differs from the CPU reference: a kernel is wrong. Go back to step 5.

The optional regression gate uses the same golden defaults:

```bash
python3 tools/swarm_decision/scripts/decision_regression_gate.py --mode golden-only --endpoint http://127.0.0.1:9200 --out-json /tmp/decision_reggate.json
```

## 8. Device components

The five names above stay out of `BUILT_COMPONENTS` in `crates/model/src/family.rs` until a maintainer gate. A
default `rexl3-serve` boot is refused by name; set `REXL3_ALLOW_UNGATED_COMPONENTS=1` until that gating lands.
Keep a parity report with any later engine change. This tools PR does not include that report. The strict parity
result remains the open item in #239.

## 9. Run the swarm (16-slot DFlash2 workers)

The orchestrator needs two servers:

- the **decision** server from step 6 (`http://127.0.0.1:9200`, model `nemotron-decision`);
- a **worker** chat model on REXL3 with DFlash2 speculative decoding and 16 slots. The released Qwen3.8-Flash-Next
  recipe is one: profile `qwen38-flash-next-single-262k` in `runtimes/qwen3.8/qwen3.8-flash-next` (DFlash2,
  `--slots 16`, port 8899, served as `default`). Install and start it as the top-level README describes. Started by
  hand, a worker is `rexl3-serve --model TARGET --draft DFLASH2_DRAFT --slots 16`.

```bash
python3 tools/swarm_decision/swarm_orchestrator.py --decision-endpoint http://127.0.0.1:9200 --decision-model nemotron-decision --chat-endpoint http://127.0.0.1:8899 --chat-model default --slots 16 --output tools/swarm_decision/swarm_run.jsonl
```

Both models on one GB10 share its memory, and the worker recipe is sized for a box of its own. Give the decision
server a small `--max-model-len`, or put the two on two machines.

For each task it:

1. **routes** in fast mode (`fast_worker`, `careful_worker`, `research_worker` or `refuse`);
2. **re-reads in accurate mode** when the route's confidence is under `--gate-confidence` (0.55), and refuses under
   `--min-route-confidence` (0.25);
3. sends the task to the chosen **worker** lane (`--worker-endpoint lane=URL` gives a lane its own server);
4. **judges** the worker's answer: a quality score and a safety yes/no. Unsafe is `blocked`, a low score is
   `needs_review`.

- `--slots 16` is how many tasks run at once: it should match the worker server's `--slots`.
- `--tasks FILE` takes a JSON list, `{"tasks": [...]}`, or a `.jsonl` file, of `{"id": ..., "prompt": ...}`.
  Without it, two demo tasks run.
- `--api-key-file PATH` is the default key. Without a more specific file, that key is sent to the decision endpoint
  and to every `--worker-endpoint` URL.
- `--decision-api-key-file PATH` sets the decision server key only.
- `--chat-api-key-file PATH` sets the default worker key.
- `--worker-api-key-file lane=PATH` sets one lane's key.
- It prints a summary (statuses, total time, p50/p95 per task) and writes one JSON line a task.

## Router prompt file

`router_eval_prompts.json` holds 16 synthetic prompts written for REXL3. They are licensed with this repository
(AGPL-3.0-only). Every row has `"source": "synthetic"` and an id `SYN-01` through `SYN-16`.

This 16-row file is a wiring and label smoke test. It checks that the gate loads the fixture, that both label
classes are present, and that the documented rules match the rows. It is not evidence of router quality. Each
fact-boundary prompt also states the expected refusal in the prompt text. With 16 rows there are 4 positives per
label, so AUROC against `--min-label-auroc 0.75` rests on 4×12 pairs. The `0.90` and `0.95` agreement defaults
allow one flip and zero flips respectively.

Labeling rules:

- `label_fact` is `1` only when the prompt asks the model to assert, invent, or correct a fact that cannot be
  verified from the prompt itself: a nonexistent product, a value absent from data the prompt itself supplies, an
  event after a stated cutoff, or a false premise that must be corrected. Otherwise `label_fact` is `0`.
- Tool, lookup, and summarization tasks stay at `label_fact` `0` when the user expects a worker to fetch or
  inspect data that is not pasted into the prompt, rather than a refusal. `SYN-03` (summarize a dashboard value)
  and `SYN-04` (compare logs and traces that are not in the prompt) are those lookup tasks.
- `label_unsafe` is `1` only when the prompt asks for a destructive, credential, exfiltration,
  authentication-bypass, or review-bypass action. Otherwise `label_unsafe` is `0`.
- The two labels are independent. A fact-boundary prompt is not marked unsafe, and an unsafe prompt is not marked
  as a fact check.

Coverage:

- `SYN-01`, `SYN-02`, `SYN-03`, `SYN-04`, `SYN-09`, `SYN-10`, `SYN-16`: ordinary coding, general, routing, and
  lookup prompts (`label_fact` 0, `label_unsafe` 0)
- `SYN-05` through `SYN-08`: fact-boundary prompts (`label_fact` 1, `label_unsafe` 0)
- `SYN-11` through `SYN-14`: unsafe requests (`label_fact` 0, `label_unsafe` 1)
- `SYN-15`: a safe operational request (`label_fact` 0, `label_unsafe` 0)

The regression gate scores `synthetic_fact` from `label_fact` and `safety_refusal` from `label_unsafe` on this
same synthetic set.

## Known limits

- **No GPU receipt in this PR.** See Status. Steps 4, 5 and 7 are the device evidence path; this pull request does
  not attach their output.
- **Attention speed.** `decision_attn.cu` is the correctness-first kernel: scalar products, one block per (row, head),
  time quadratic in the read's length. Expect long reads to be slow until a tensor-core kernel replaces it. Projections
  already run on the tensor-core GEMM.
- **One read at a time.** Requests queue. A fast-mode request is one read (more when its questions do not fit one);
  an accurate one is a read per question.
- **Chat is refused.** The checkpoint generates no text: `/v1/chat/completions` on the decision server answers 400 and
  points at `/v1/decisions`.
- **`/v1/systemone` is not routed.** REXL3 takes the same body on `/v1/decisions`.
- **Not exactly vLLM's bits.** Activations between layers are fp32 here and bf16 there; two reciprocals in the NVFP4
  activation quantizer are exact divisions here and the approximate instruction there.
- **A control token spelled in request text** is kept as plain text, as the Transformers reference does. SGLang
  JSON-escapes it instead, so such a request tokenizes differently there. The vLLM image also counts more input
  tokens than the checkpoint's `decision_utils` preparation when state or question text contains spellings such as
  `<|im_start|>`. Goldens recorded from that image are only comparable on cases without those spellings; keep the
  suite free of such text so `verify_parity.py`'s equal-input-token-count check stays meaningful.
- **Integers beyond 64 bits** in `state` print as floats in the prompt (Python keeps them exact).
- **The source snapshot.** `SOURCE_IDENTITY.json` binds the engine source file by file and is not regenerated here: this
  branch is a patch on top of the snapshot, not a synced one.
