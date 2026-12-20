# Swarm decision harness: Nemotron 3.5 Decision 8B on REXL3

Tools to bring up `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` on REXL3's `POST /v1/decisions`, prove it against the
reference server, and run a small decision-routed swarm on top of it.

| File | What it does |
| --- | --- |
| `cases.py` | The 25 fixed cases: 10 routing, 8 output-judging, 7 guardrail |
| `scripts/generate_golden.py` | Runs the 25 cases on a **reference** server, writes `golden_parity.json` |
| `scripts/verify_parity.py` | Replays the golden on **REXL3**, reports probability delta, argmax match, p50/p95 |
| `swarm_orchestrator.py` | Router + confidence gate + output judge on `/v1/decisions`, workers on `/v1/chat/completions` |

All four are Python standard library only. No venv, no `pip install`.

## Status: read this first

**Nothing in this branch has run on a GPU.** It was written on a CPU-only Mac with no `nvcc`.

| Part | Checked how | Where |
| --- | --- | --- |
| Decision protocol (prompt, layouts, readout, answers) | Unit tests against the checkpoint's own files and the reference implementation's rules | CPU |
| Checkpoint loader (FP8 / NVFP4 / BF16) | Layout check against the published `model.safetensors` header; decoders exact by construction; a file round trip | CPU |
| The forward (34 layers) | CPU reference forward, through the real backend and engine, on small synthetic weights | CPU |
| The three new CUDA kernel files | Their source text run on the CPU under emulation, equal to the reference **bit for bit** | CPU |
| The CUDA build, the kernels on a device, real weights, parity, speed | Kernel gate **6/6**, prefill crossover **1/1**, parity report recorded; strict parity still **PARITY FAIL** (open item) | GB10, steps below |

The three device components are now in `family::BUILT_COMPONENTS` after the GB10 kernel gate:

- `bidirectional_attention_q32kv8_h128`
- `yarn_rope_llama4_scaling`
- `decision_prefill_engine`

A plain `rexl3-serve` boots the model; `REXL3_ALLOW_UNGATED_COMPONENTS=1` is no longer needed. The recorded parity
numbers remain below the strict `verify_parity.py` defaults: on the EXL3 pack `argmax_match_rate` 0.9688 (fast 1.0000,
accurate 0.9375) and `max_probability_delta` 0.1363–0.1831 vs the vLLM bf16 reference, because REXL3 keeps activations in
fp32 between layers. That strict-gate result is still an open item.

## 1. Prerequisites (on the GX10 / GB10)

- Ubuntu 24.04 ARM64 and the CUDA 13.0 toolkit, with `nvcc` on `PATH` or `CUDA_HOME` set
  (`SOURCE_BUILD.md` at the repository root has the exact setup)
- Rust `1.89.0` (`rust-toolchain.toml`), Python 3.10 or newer
- About 8 GB of disk for the checkpoint
- Memory: 15.8 GiB of weights, plus 233,492 bytes per token of the longest read
  (7.1 GiB at `--max-model-len 32768`, 28.5 GiB at the full 131,072)
- For the golden: a reference server for this model (step 3)

## 2. Download the checkpoint

```bash
hf download nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 --local-dir ~/models/nemotron-3.5-decision-8b-nvfp4
```

REXL3 reads `config.json`, `decision.json`, `tokenizer.json` and `model.safetensors` from that folder. Use of the
checkpoint is governed by the OpenMDW 1.1 license (the model card has the full terms): keep its `LICENSE` and `NOTICE`
with it.

## 3. Generate the golden on the reference server

Start the reference (the model card's vLLM image). `VLLM_BATCH_INVARIANT=1` makes its scores repeatable:

```bash
docker run --rm --gpus all --shm-size=1g -p 127.0.0.1:8000:8000 -e VLLM_BATCH_INVARIANT=1 vllm/vllm-openai:nemotron-3.5-decision-8b nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 --host 0.0.0.0 --port 8000 --max-model-len 32768 --max-num-batched-tokens 32768
```

Then, from the repository root:

```bash
python3 tools/swarm_decision/scripts/generate_golden.py --endpoint http://127.0.0.1:8000 --output tools/swarm_decision/golden_parity.json
```

- 50 reads: 25 cases, each in accurate and fast mode.
- It posts the System One body to `/v1/systemone` with `read_kwargs.decision_attention_layout`, which is what vLLM and
  SGLang take. It stores the REXL3 form of each request for the replay.
- If that image has no ARM64 build, generate the golden on another Blackwell machine and copy the JSON over.
- **Stop the reference server** before starting REXL3, so the two do not share the GPU.

## 4. Build REXL3 with CUDA

```bash
cargo +1.89.0 build --release --locked
```

`nvcc` compiles every `crates/cuda/csrc/*.cu` for `sm_121`. This is the first time the three new files meet `nvcc`:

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
target/release/rexl3-serve --model ~/models/nemotron-3.5-decision-8b-nvfp4 --allow-unvalidated-pack --served-model-name nemotron-decision --port 9200 --slots 16 --max-model-len 32768
```

- No `REXL3_ALLOW_UNGATED_COMPONENTS=1`: the three device components are listed in `BUILT_COMPONENTS` (see Status).
- `--allow-unvalidated-pack`: the checkpoint is not on this release's validated list.
- `--max-model-len 32768`: the longest read. Raise it up to 131072 when the memory is there.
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

It prints `PARITY PASS` or `PARITY FAIL` and exits 0 or 2. Read the lines in this order:

1. **`input_token_mismatches`** must be 0. If it is not, the two servers built different prompts, and no number after
   it means anything. Fix the prompt first.
2. **`argmax_match_rate`** should be 1.0000: the same selected answer on every question.
3. **`max_probability_delta`**: the default limit is 0.02 (`--max-prob-delta`). REXL3 keeps activations in fp32
   between layers where vLLM keeps bf16, so a small delta is expected. The limit is a starting point, not a measured
   bound: record what you see.
4. **Latency**: `p50` and `p95` per mode. The attention kernel is the correctness-first one (see Known limits).

If parity fails with matching token counts, find out which side is wrong with the CPU reference. It runs the same
arithmetic the device is meant to, on the real weights, with no GPU (slow: a scalar oracle):

```bash
REXL3_DECISION_HOST=1 target/release/rexl3-serve --model ~/models/nemotron-3.5-decision-8b-nvfp4 --allow-unvalidated-pack --served-model-name nemotron-decision --port 9201 --slots 2 --max-model-len 4096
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

## 8. Device components: gated on the GB10

The three names are now in `BUILT_COMPONENTS` in `crates/model/src/family.rs`, and the probe test in
`crates/model/src/families/nemotron_decision/mod.rs` (`all_nemotron_decision_components_are_built`) asserts every
required component is listed. Keep the parity report with the change; the strict parity result is still an open item
(see Status). `REXL3_ALLOW_UNGATED_COMPONENTS=1` is no longer needed for this family.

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
- `--api-key-file PATH` when the servers require a key.
- It prints a summary (statuses, total time, p50/p95 per task) and writes one JSON line a task.

## Known limits

- **Not run on a GPU.** See Status. Steps 4, 5 and 7 are the first device evidence.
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
  JSON-escapes it instead, so such a request tokenizes differently there.
- **Integers beyond 64 bits** in `state` print as floats in the prompt (Python keeps them exact).
- **The source snapshot.** `SOURCE_IDENTITY.json` binds the engine source file by file and is not regenerated here: this
  branch is a patch on top of the snapshot, not a synced one.
