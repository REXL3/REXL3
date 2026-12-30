# Ling-3.3-Flash

Ling-3.3-Flash support in the `bailing_moe_v3` engine family, with its bundled DSpark
sliding-window speculative drafter.

## Sources

- Base model: `inclusionAI/Ling-3.3-flash` at revision
  `074dfaeb977591ddd9a86e813f3426e76ac070cc` (MIT). Its `config.json` and
  `chat_template.jinja` are committed unchanged under `testdata/ling33/`.
- Draft model: `inclusionAI/Ling-3.3-flash-DSpark` at revision
  `75169994ab632375fed7c84011b090390ab04abc` (MIT). Its configuration is
  `testdata/ling33/dspark_config.json`.

## Architecture

The trunk has 72 layers: 63 KDA linear-attention layers and 9 CSA sparse-attention
layers with an indexer. Each MoE layer routes to 256 experts, top-8, plus a shared
expert, with hidden size `H=4096` and intermediate size `I=1024`. Multimodal vision
support binds the 333 BF16 vision tower tensors alongside MRoPE and OpenAI
`image_url` ingress (enabled by default at `--slots 1` 262,144-token context on
one GB10; pass `--no-vision` for text-only multi-slot serving). The DSpark
sliding-window drafter is bundled with the pack (`ling_dspark_swa.cu`,
`ling_dspark_swa.rs`, `dspark.rs`).

## Serving

- **Context and prefill:** 262,144 native context tokens. `--prefill-chunk` accepts
  up to 8192. Prefill uses FP8 kernels for the prefill MoE, KDA and CSA paths.
- **Opt-in NVFP4 prefill:** set `REXL3_LING_FMOE_PREFILL_NVFP4=1` for the
  Direct LUT NVFP4 prefill MoE, and `REXL3_EXL3_PREFILL_NVFP4=1` for the NVFP4
  dense EXL3 prefill arm. Both are opt-in; FP8 / E4M3 is the default, so the
  other `bailing_moe_v3` siblings stay bit-exact on their pre-PR prefill.
- **Row-invariant router:** the row-invariant MMA router is the default; the
  cuBLAS wide-chunk router (`REXL3_LING_ROUTER_CUBLAS=1`) is opt-in because it is
  not row-count invariant across the 256-row cut.
- **Speculative decoding:** `--spec auto` uses the bundled DSpark draft. With
  `REXL3_DSPARK_TREE` enabled, speculative tree verification runs with no extra
  VRAM; it is off by default.
- **Batching:** CUDA-graphed decode and multi-slot batched DSpark support
  `--slots 1` to `4`.

## Measured on one GB10

All figures below use one GB10 (`sm_121a`, stock clocks, 262,144-token context) and
the pack `vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw` (105.63 GiB of GPU weights,
including the 2.09 GiB bundled DSpark draft).

Greedy decode with FP8 defaults and `--spec auto`:

| Workload | Throughput | Acceptance length |
| --- | --- | --- |
| Code | 60.8 tok/s | 5.88 (exact parity) |
| Thinking | 49.2 tok/s | 4.55 |
| Prose | 35.6 tok/s | 2.94 |
| `T=1`, no draft | 16.6 tok/s | — |

Prefill at 262,144-token context, with exact needle recall at 4K, 11K and 22K:

| Mode | 4K | 11K | 22K |
| --- | --- | --- | --- |
| FP8 default | 1,277–1,360 tok/s | 1,284–1,287 tok/s | 1,278–1,355 tok/s |
| NVFP4 LUT (`REXL3_LING_FMOE_PREFILL_NVFP4=1`) | 1,324–1,388 tok/s | 1,369 tok/s | 1,392–1,434 tok/s |

Multi-slot concurrency (`t=1.0`, `top_p=0.95`, `top_k=20`, thinking on):

| Slots | Throughput |
| --- | --- |
| 1 | 30.6 tok/s |
| 2 | 37.7 tok/s |
| 3 | 41.2 tok/s |
| 4 | 47.8 tok/s (knee) |

A full 120-item SixCat `v0.9.0` `challenge-v2` 64K run at 4 slots (262,144-token
context, 286,720-token KV pool, text only, prefix cache on) scored 80.83%
(97 of 120), 987,460 tokens in 230.5 minutes, 71.4 tok/s sustained aggregate, with
zero step errors and zero prefix-cache restore failures.

## Related files

- Contract tests: `crates/model/tests/ling33_contract.rs`
- Fixtures: `testdata/ling33/`
