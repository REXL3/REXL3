# Model families

A model family is the engine code for one model architecture: its configuration, how a pack is loaded, its layers, its
memory model, its drafters and its chat format. Each runtime (one model, one or more profiles) is served by one family.
This page describes the families that runtimes use. The values per profile (window, slots, drafter, image input,
thinking default) are generated into the models reference page from each runtime's `profile.json`; this page explains
them.

The registry also holds a family for MiMo-V2.6 (`mimo_v2`), which no runtime uses.

## Summary

| Family id | Runtimes | Layers, in short | Drafters | KV formats (`--kv-dtype`) | Images |
| --- | --- | --- | --- | --- | --- |
| `qwen3_5` | Qwen3.8-27B | Grouped-query attention interleaved with a gated delta net; dense feed-forward | DFlash2 draft pack, copy | `bf16` only | Yes |
| `qwen_flash_next` | Qwen3.8-Flash-Next, CYBER-FROST-3.8 | Grouped-query attention and gated delta net; mixture-of-experts | MTP head, DFlash2 draft pack, copy | `bf16` only | Per pack: CYBER-FROST-3.8 yes; the Flash-Next pack has no tower |
| `glm5_next` | GLM-5.3-Flash, RED-SNOW-5.3-Flash | Kimi delta attention and latent attention with a sparse indexer; mixture-of-experts | MTP (NextN layer), DFlash2 draft pack, copy | `fp16` only | Per profile |
| `nemotron_h_omni` | Nemotron-3.5-Super-VL | Mamba2 state-space blocks, attention without rotary position, latent mixture-of-experts | MTP head, copy | `fp16` (default) or `int8` | Yes |
| `minicpmv4_7` | MiniCPM-V-4.7-35B-A3B | Grouped-query attention and gated delta net; mixture-of-experts | DSpark draft pack, copy | `bf16` only | Yes |
| `deepseek_v41` | DeepSeek-V4.1-Flash-1017 and -1214 | Latent attention with a sparse indexer and compressed cache; mixture-of-experts | NextN layers (MTP), copy | `q4` (default) or `fp16` | No |
| `bailing_moe_v3` | Ling-3.1-Flash-1019 | Kimi delta attention with gated latent attention every eighth layer; mixture-of-experts | MTP (NextN layer) | `bf16` only | No |
| `qwen4_moe` | Qwen4-35B-A3B | The Flash-Next recipe at this model's widths (its engine is `qwen_flash_next`'s); mixture-of-experts | MTP head, DFlash2 draft pack, copy | `bf16` only | Yes |
| `inkling2_loop` | Inkling-2-Mini | Looped transformer with shared-weight depth and sliding-window attention; mixture-of-experts | DSpark sidecar in the pack, DFlash2 draft pack, copy | `bf16` only | Yes |
| `lfm3` | LFM3-1.7B, LFM3-VL-2B | Short convolutions with full and sliding-window attention; dense feed-forward | DFlash2 draft pack, copy | `bf16` only | LFM3-VL-2B only |
| `minicpm5_moe` | MiniCPM5-15B-A2.5B | Grouped-query attention with a gate per head; mixture-of-experts | DSpark draft pack, copy | `bf16` only | No |
| `nemochonk` | NemoChonk-Nano-95B-A7B, NemoChonk-Flash-422B-A24B | Recurrent mixers and sparse attention over three streams; mixture-of-experts | MTP head, copy | `fp8` only, the format the model was trained with | Per profile |

`--kv-dtype` is checked against the serving family. A value the family does not implement is refused at start with the
values it accepts. A family with one format accepts that one value as a statement that changes nothing. Only
DeepSeek-V4.1 (`q4`) and Nemotron (`int8`) add the format to `system_fingerprint`. Of the shipped profiles only
DeepSeek-V4.1's pass the flag.

"Drafters" lists what the family offers. Which one a profile uses is set by its `--spec` (`auto`, `mtp`, `copy` or
`none`) and `--draft DIR` flags; see the speculation and exactness page.

Every family on this page supports the prefix cache. Nemotron supports it when the build provides state snapshots for
its layers.

## Qwen3.8 dense (`qwen3_5`)

Accepts `Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM` and their MoE variants. Full-attention layers keep a
paged key and value cache; gated delta net layers keep a fixed-size recurrent state per sequence. The feed-forward
layers are dense. A vision tower encodes images.

- **Drafting.** A separate DFlash2 draft pack, given with `--draft`, or the copy drafter.
- **Runtime.** Qwen3.8-27B: one single-node profile at a 262,144-token window, images on. Its default reasoning effort
  is `low`.

## Qwen3.8 Flash-Next (`qwen_flash_next`)

Accepts `Qwen4ExpForConditionalGeneration` and `Qwen4ExpForCausalLM`. Full-attention and gated delta net layers with
mixture-of-experts feed-forward. The vision tower is Qwen3.8-27B's at this model's width. It loads when the pack has
one: CYBER-FROST-3.8's does, Qwen3.8-Flash-Next's does not, so there images are refused while text serves.

- **Drafting.** The model's MTP head (`--spec mtp`), or a DFlash2 draft pack with `--draft`, or the copy drafter.
- **Runtimes.** Qwen3.8-Flash-Next: a profile with the MTP head and a profile with the DFlash2 draft, both at 262,144
  tokens. It thinks by default, with effort `xhigh`. CYBER-FROST-3.8 (same family): an MTP profile and a DFlash2
  profile at 262,144 tokens; it uses the template's own thinking default with effort `low`.

## GLM-5.3 (`glm5_next`)

Accepts `Glm5NextForConditionalGeneration`. Most layers are Kimi delta attention (a delta rule with a per-channel decay
and a fixed-size state); every fourth layer is latent attention with a sparse indexer, whose cache holds a compressed
latent per token plus a pooled key plane. The first layers are dense; the rest are mixture-of-experts. The pack's NextN
layer is the MTP drafter.

- **Drafting.** The NextN layer (`--spec mtp`, or `auto`), a DFlash2 draft pack with `--draft`, or the copy drafter.
- **Thinking.** The chat template always thinks: `enable_thinking: false` has no effect, and the response says so in
  the `X-Rexl3-Note` header.
- **Runtimes.** GLM-5.3-Flash: single node at 262,144 tokens (one pack with the NextN layer, one with a DFlash2 draft) and
  two nodes at 1,048,576 tokens, images on.
  RED-SNOW-5.3-Flash (same family, another pack): two nodes at 524,288 tokens with images; a single-node profile with
  images off.

## Nemotron-3.5 (`nemotron_h_omni`)

Nemotron 3.5 Super VL. A hybrid stack of Mamba2 state-space blocks, attention blocks without rotary position, and
latent mixture-of-experts blocks. A RADIO vision tower and projector encode images; their features are placed into the
prompt during prefill, and the MTP head also covers image positions. `--no-vision` serves text and loads no tower.

- **Drafting.** The MTP head, or the copy drafter.
- **KV formats.** `fp16` (default, the qualified one) or `int8` (experimental).
- **Runtime.** One single-node profile at a 1,048,576-token window, 16 slots, images on. It thinks by
  default, with effort `xhigh`.

## MiniCPM-V-4.7 (`minicpmv4_7`)

Accepts `MiniCPMV4_7ForConditionalGeneration`. Grouped-query attention and gated delta net layers with
mixture-of-experts feed-forward, and a vision tower.

- **Drafting.** A DSpark draft pack given with `--draft`, or the copy drafter.
- **Runtime.** One single-node profile at 262,144 tokens, 4 slots, images on. It does not think unless the request
  asks; its template has no effort level.

## DeepSeek-V4.1 (`deepseek_v41`)

DeepSeek-V4.1-Flash. Latent attention with a sparse indexer over a compressed cache, mixture-of-experts feed-forward,
and NextN layers used as the drafter. Draft trees are written for this family but refused at start, because their
replies were not exact. The configuration is checked field by field at load, and the
pack's tensor list is generated from it and compared with the pack (a missing, extra or misshapen tensor is refused by
name). Tensors are classified as resident, expert-cached or read from a memory-mapped sidecar.

- **Drafting.** The NextN layers (`--spec auto` or `mtp`), or the copy drafter.
- **KV formats.** `q4` (default: a 4-bit compressed plane and indexer keys) or `fp16`.
- **Prompt mode.** Every profile reads prompts exactly. A second choice of each, named `-fp8-prompts`, reads them in
  FP8 as the publisher's own configuration does: faster, with other rounding.
- **Runtimes.** The 1017 and the 1214 release: single-node profiles at 262,144 tokens and two-node profiles at 1,048,576
  tokens, one slot each, images off.

## Ling-3.1 (`bailing_moe_v3`)

Accepts `BailingMoeV3ForCausalLM` (`model_type` `bailing_hybrid` or `bailing_moe_v3`). 72 trunk layers: Kimi delta
attention, except every eighth layer, which is gated latent attention; the first four layers are dense and the rest are
mixture-of-experts. Layer 72 is a NextN layer used as the MTP drafter.

- **Drafting.** The NextN layer (`--spec mtp`).
- **Thinking.** The profile's default effort is `on`: a request that names no thinking control thinks.
- **Runtime.** One single-node profile at 262,144 tokens, images off.

## Qwen4 (`qwen4_moe`)

Accepts `Qwen4MoeForConditionalGeneration`. The Flash-Next recipe at other widths, run by that family's engine, with a
vision tower.

- **Drafting.** The model's MTP head (`--spec mtp`), or a DFlash2 draft pack with `--draft`, or the copy drafter.
- **Runtime.** Qwen4-35B-A3B: a profile with the DFlash2 draft and one with the MTP head, both at 262,144 tokens with 16
  slots, images on. Both think by default, with effort `high`.

## Inkling-2 (`inkling2_loop`)

Accepts `Inkling2LoopForConditionalGeneration`. A transformer that runs its layers several times with the same weights,
with sliding-window attention, mixture-of-experts feed-forward and a vision tower.

- **Drafting.** The DSpark sidecar in the pack, a DFlash2 draft pack with `--draft`, or the copy drafter.
- **Images.** An image is shrunk to at most 256 tokens; see the runtime's known issues.
- **Runtimes.** Inkling-2-Mini: one profile at 262,144 tokens on a GB10, and two profiles at 65,536 tokens for a
  discrete 24 GiB card. One slot each, images on. The model always thinks.

## LFM3 (`lfm3`)

Accepts `Lfm3ForCausalLM` and `Lfm3VlForConditionalGeneration`. 24 layers: 13 short convolutions, 6 with full attention
and 5 with sliding-window attention; the feed-forward layers are dense. LFM3-VL-2B adds a vision tower.

- **Drafting.** A DFlash2 draft pack with `--draft`, with draft trees, or the copy drafter.
- **Runtimes.** LFM3-1.7B at 262,144 tokens (text only) and LFM3-VL-2B at 128,000 tokens (images on), 4 slots each. Both
  think by default.

## MiniCPM5 (`minicpm5_moe`)

Accepts `MiniCPM5MoEForCausalLM`. Grouped-query attention with a gate on every head, and mixture-of-experts feed-forward.
Text only.

- **Drafting.** A DSpark draft pack with `--draft`, or the copy drafter.
- **Runtime.** MiniCPM5-15B-A2.5B: one profile at 262,144 tokens, 4 slots.

## NemoChonk (`nemochonk`)

Reads the publisher's own layout (`params.json` and a Tekken tokenizer). Three streams of hidden states run through 40
blocks: 32 recurrent mixers and 8 with sparse attention, with a mixture of experts on most of them. A vision tower
encodes images.

- **Drafting.** The MTP head, or the copy drafter.
- **Runtimes.** NemoChonk-Nano-95B-A7B: one node, 262,144 tokens, 8 slots, images on. NemoChonk-Flash-422B-A24B: two nodes,
  262,144 tokens with 4 slots and images, or 1,048,576 tokens with 2 slots and no images. All think by default, with
  effort `high`.

## Adding a family

The architecture page describes the family seam. The process for a new model, from snapshot to a sealed profile, is in
the repository's contributing guide and onboarding document.
