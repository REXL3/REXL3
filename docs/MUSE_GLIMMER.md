# Muse-Glimmer-1.5-30B: the `muse_glimmer` family, its memory plan and kernel ceilings

**Status: the family's configuration, pack checks, weight binding, memory model, allocation plan, DFlash-2 draft checks, custom
CUDA ops, 52-layer forward pass, serving profile, prefix cache and chat format are implemented and verified on both an
`sm_121` GB10 and an `sm_89` 24 GB RTX 4090.**
`crates/model/src/families/muse_glimmer` holds `config.rs`, `inventory.rs`, `weights.rs`, `memory.rs`, `alloc.rs`,
`dflash2.rs`, `model.rs`, `backend.rs`, `engine.rs` and `mod.rs`. The CUDA ops are `crates/cuda/csrc/muse_glimmer.cu`, with
the host mirror in `crates/cuda/src/muse_glimmer.rs` and the GPU differential test
`crates/cuda/tests/muse_glimmer_exact.rs`; the chat format is `crates/server/src/formats/muse_glimmer.rs`. The arithmetic
tables below are the family's paper ceiling; the **Verification and measurements** sections
report the measured `sm_121` GB10 and `sm_89` RTX 4090 receipts.

## What the model is

`meta-models/Muse-Glimmer-1.5-30B` (`MuseGlimmerForConditionalGeneration`; the text model type is `muse_glimmer_text`), with the
companion DFlash-2 draft `meta-models/Muse-Glimmer-1.5-30B-assistant`. The config the family is built for is committed at
`testdata/muse_glimmer/config.json` (multimodal form, facts under `text_config` and `quantization_config`); a text-only
`MuseGlimmerForCausalLM` pack may carry the same facts at the top level and either model type is accepted.

- **Trunk.** 52 dense layers, width 6,656, SwiGLU feed-forward 19,968, vocabulary 202,048 (bos 200,000, eos 200,001, eom
  200,007, eot 200,008, pad 200,018), context 1,048,576. The LM head is stored padded to a multiple of 128 columns: 202,112.
  Counted from the shapes the text model is 27,853,815,808 parameters: trunk 25,163,726,848 (483,917,824 a layer), embedding
  1,344,831,488, head 1,345,257,472. The vision tower of the multimodal config is not in the pack recipe and not in the memory
  model.
- **Attention.** 32 query heads over 2 key/value heads of 128. Layers `L % 4 == 3` (13 of 52) are global NoPE attention
  (`layer_rope_theta[L] == 0`); the other 39 are sliding-window attention of **2,048 tokens** (`SLIDING_WINDOW = 2048`,
  matching the upstream config's `sliding_window: 2048` and `UPSTREAM_SLIDING_WINDOW = 2048`; `config.rs` requires exactly
  2,048) with RoPE at theta 500,000. The SWA ring is **`SWA_RING_PAGES = 9` pages = 2,304 tokens** (`SWA_RING_TOKENS = 2304`):
  the 2,048-token window plus one 256-row attention slice (`ATTN_SLICE_ROWS = 256 = SWA_RING_TOKENS - SLIDING_WINDOW`), with a
  128-row rollback margin (`MAX_ROWS`) left over before the ring wraps onto a live key. Attention is **gated**
  (`self_attn.gate_proj`): the output projection is multiplied by `sigmoid(gate)` at bf16 precision. QK-norm is weightless
  per head (an FP32 ones vector), and the softmax scale is `qk_scale_factor / sqrt(head_dim)` = `3.87 / sqrt(128)` =
  0.3420629.
- **Norms.** Four sandwich norms a layer, each `(1 + w) * rms(x)`: the two pre-norms (`input_layernorm`,
  `pre_feedforward_layernorm`) at `rms_norm_eps = 1e-5`, the two post-norms (`post_attention_layernorm`,
  `post_feedforward_layernorm`) at `post_norm_eps = 1e-8`. The final `model.language_model.norm` is the raw gamma (no `+ 1`) at
  1e-5. The embedding is followed by a **weightless `embed_norm`**: `rms(x)` with an FP32 ones vector at 1e-5. The loader
  widens the BF16 gammas to FP32 and folds `+ 1.0` into the sandwich vectors, so the kernels take one vector.
- **Logits.** Scaled by `1 / sqrt(26)` = `output_multiplier` 0.19611613513818404, then softcapped at 20.0:
  `20 * tanh(x / 20)` over the 202,048 valid columns; the 64 padded columns are masked to `-inf`.
- **Draft.** `DraftGeom::MUSE_GLIMMER` (`crates/model/src/draft.rs`): 5 bidirectional layers of 6,656 / 19,968, 32 query over
  8 key/value heads of 128, context window 2,048, mask token 201,818, `rms_norm_eps` 1e-5, RoPE theta 500,000,
  `block_size = 16`. Its fc reads the target's five DFlash-2 taps, completed layers 1, 13, 25, 37 and 49, each 6,656 wide in
  bf16 (`5 x 6,656 = 33,280` a row). A round's block rows are the target's **raw `embed_tokens`** rows (upstream DFlash-2 reads
  `get_input_embeddings()` without the trunk's `embed_norm`); rows `1..` go through the target's 202,112-column unembed
  (202,048 sampled) and the selector walk. Upstream DFlash-2 parity uses `unary_scale = 1.0` and no pre-selector or selector
  softcap (`unary_softcap = 0.0`, `select_softcap = 0.0`). The draft only proposes: the verify window decides every committed
  token and the draft's context is written from the target's taps only.
- **Chat format** (`crates/server/src/formats/muse_glimmer.rs`). A leading `<|start|>system<|message|>...<|eot|>` turn (the
  template's preamble, first system/developer message, tool definitions, reasoning strength line and valid recipients); turns
  `<|start|>{role}<|message|>BODY<|eot|>` for `user`, `system`, `developer`, `tool {name}`; assistant blocks
  `<|start|>assistant to=self<|message|>{reasoning}<|eom|>`, `to=commentary<|message|>{update}<|eom|>`,
  `to={function}<|message|><atem:function_calls>...<|eom|>` and `to=user<|message|>{answer}<|eot|>`. A tool call is one
  `<atem:function_calls>` block holding one `<atem:invoke name="...">` with `<atem:parameter name="...">` values. The generation
  prompt is `<|start|>assistant`; `reasoning_effort` takes `low|medium|high|xhigh` (default `xhigh`); `enable_thinking: false`
  prefills `to=user<|message|>` so the reply opens as the answer. The reply is read from its token ids.

## Pack layout and weight binding

The inventory (`inventory.rs`) is closed-world: a tensor the recipe does not claim is an error, and so is a claimed tensor that
is missing, of the wrong dtype or of the wrong shape; every error names its tensor.

- **210 plain BF16 tensors:** the embedding `model.language_model.embed_tokens.weight` (`[202048, 6656]`, first in the first
  shard at byte 0), the final norm `model.language_model.norm.weight` (`[6656]`) and the four sandwich norms of each of the 52
  layers (`[6656]` each).
- **417 EXL3 groups:** 8 a layer (`self_attn.{q,k,v,gate,o}_proj`, `mlp.{gate,up,down}_proj`) plus `lm_head`
  (`[k = 6656, n = 202112]`). Every group is four tensors: `.trellis` (`I16` `[k/16, n/16, 8 x twice]`), `.suh` (`F16` `[k]`),
  `.svh` (`F16` `[n]`) and the `.mul1` scalar whose bytes are checked against the marker `0x83DCD12D`.
- Every data section starts on a 64-byte boundary; the pack is one shard or several named by `model.safetensors.index.json`.
- Every width `{1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8}` with the `mul1` codebook is accepted (`Bits::ALL_TWICE`); the head's
  width is read from its trellis at load. The committed config declares `head_bits: 6`.
- Weight loading (`weights.rs`): the sandwich norms are widened to FP32 with `+1.0` folded, the final norm widened without; the
  embedding is kept BF16 `[202048, 6656]`; the head is one EXL3 group of the padded width; two computed FP32 ones buffers
  (hidden 6,656 and head dim 128) serve the weightless norms.

## Memory pricing

Exact integers throughout (`memory.rs`, `alloc.rs`), so the planner's page arithmetic and admission agree. Page 256 tokens
(a page shared with the engine's KV tables); `MAX_ROWS` 128; the sliding ring 9 pages = 2,304 tokens.

| Item | Bytes | Basis |
|---|---:|---|
| Global paged KV a token, BF16 | 13,312 | 13 global NoPE layers x 2 planes x 2 kv heads x 128 x 2 B |
| Global paged KV a token, Q4 | 3,536 | 13 x 2 planes x 2 kv heads x 68 B (64 nibble + 4 E8M0 scale bytes) |
| KV page, BF16 / Q4 | 3,407,872 / 905,216 | 256 tokens x the row above |
| KV of a 262,144-token context, BF16 / Q4 | 3,489,660,928 / 926,941,184 (3.25 / 0.86 GiB) | the four upper rows |
| KV of a 1,048,576-token context, BF16 / Q4 | 13,958,643,712 / 3,707,764,736 (13.0 / 3.45 GiB) | the same, at the model's whole context |
| Sliding-window ring, one pass (2,304 tokens) | 2,359,296 | 2,304 tokens x 2 planes x 2 kv heads x 128 x 2 B, BF16 always |
| Sliding-window rings a slot (the 39 sliding layers) | 92,012,544 (87.75 MiB) | 39 passes x the row above; the family's recurrent state |
| Window record a row | 39,936 | 39 layers x 2 planes x 2 kv heads x 128 x 2 B (what a verify window rolls back) |
| Draft context ring | 41,943,040 (40 MiB) | 5 layers x 2 planes x 2,048 positions x 8 kv heads x 128 x 2 B |
| Drafter allowance a slot (`--draft`) | 52,428,800 (50 MiB) | the draft's ring plus its weights metadata |
| Activation reserve | 5 GiB | the blanket every family holds back |
| Scratch a row | 2,179,084 | the per-row buffers of `alloc::Scratch`, of which the attention split scratch is 1,064,960 (32 heads x 64 slices x 130 x 4 B) |
| Scratch planned at 128 rows | 278,922,752 + the EXL3 workspace | `alloc::scratch_planned_bytes`: the widest EXL3 linear at 128 rows (or the prefill scratch, at least 1 MiB) |

**Q4 KV.** One `(token, kv head)` record is 68 bytes: 64 nibble bytes (dim `i` in byte `i/2`, low nibble for even `i`; sign bit
3, E2M1 magnitude code bits 0..2) and 4 E8M0 group scales (one per 32 dims, value `2^(b - 127)`). A group's exponent is the
smallest `e` with `2^e >= max(amax, 1e-4) / 6`; a magnitude on a rounding midpoint takes the lower code. `KvDtype` has two
modes, `bf16` (default, the large-memory one) and `q4`; the sliding-window rings stay BF16 in either mode.

**Prefix caching.** `prefix_snapshot_bytes` prices one snapshot of a prefix of up to 1,048,576 tokens: the global KV pages of
the prefix, the whole SWA ring of every sliding layer (the rings are copied whole, whatever the prefix length) and, with a
draft, its context ring. At 4,096 tokens that is 146,538,496 B in BF16 (global 54,525,952 + ring 92,012,544) and 106,496,000 B
in Q4 (global 14,483,456 + ring); Q4 shrinks only the global pages. The ring is the snapshot's floor at every prefix shorter
than its own 87.75 MiB, so the cache's cost a snapshot is dominated by the rings, not by the prefix.

**Weights a decode step.** A step reads every trunk linear and the whole head once; the embedding is one row (13,312 B). The
pack's bits per weight is the recipe's choice and is not fixed yet, so the table brackets it (head at the config's 6 bits =
1,008,943,104 B):

| Trunk bpw | Trunk read | Head read | Step weights | GB10 273 GB/s nominal | Discrete 24 GB 1,008 GB/s |
|---:|---:|---:|---:|---:|---:|
| 4.0 | 12.58 GB | 1.01 GB | 13.59 GB | 20.1 tok/s | 74.2 tok/s |
| 4.5 | 14.15 GB | 1.01 GB | 15.16 GB | 18.0 tok/s | 66.5 tok/s |
| 5.0 | 15.73 GB | 1.01 GB | 16.74 GB | 16.3 tok/s | 60.2 tok/s |
| 6.0 | 18.87 GB | 1.01 GB | 19.88 GB | 13.7 tok/s | 50.7 tok/s |

The tables in the next section add the attention kernels' own bytes, the softcap row and the embedding row; at 4.0 bpw a
decode step's arithmetic is the same order throughout. On the measured `sm_121` GB10 the cold-DRAM read floor is
**233.37 GB/s** (27.1 % under the 273 GB/s nominal), so every nominal GB10 ceiling below scales by `233.37 / 273 = 0.855`.

## Kernel ceiling and reuse

`crates/cuda/csrc/muse_glimmer.cu` is one translation unit compiled with `// gb-nvcc: --fmad=false`, exporting six wrappers
(`gb_mg_kv_write`, `gb_mg_attn_split`, `gb_mg_attn_reduce`, `gb_mg_scale_softcap`, `gb_mg_postnorm_add_prenorm`,
`gb_mg_swiglu_rot_in`) over six `__global__` kernels:

- `mg_kv_write_k` — the KV write, one warp per `(row, kv head)`, over bf16 or Q4 records, into absolute pages or a sliding
  ring, for a slots array or one slot.
- `mg_attn_split_k` — the attention split pass. For `heads / kv_heads == 16` (Muse's 32Q/2KV) it runs a **BF16 Tensor-Core
  path** (`mma.sync.aligned.m16n8k16`): a 4-warp CTA serves a 4-row block of one `(kv head, slice)`, each warp owns one row
  and all 16 query heads of the kv group as the 16 rows of the mma tile, and the four warps share each absolute 32-key K/V
  tile staged once into shared memory (bf16 via `cp.async`; Q4 decoded once to exact bf16). The path is 4-row row-invariant
  and compiles with **0 register spills**. The general GQA path keeps one warp per `(row, head, slice)`, an online-softmax
  scan of keys `[j0, j1)` in 32-key blocks; both paths write `(m, l, acc[128])` a slice.
- `mg_attn_reduce_k` — the attention reduce pass, one warp per `(row, head)`: the exact log-sum-exp merge of the row's slices,
  the single bf16 rounding and the optional sigmoid output gate.
- `mg_scale_softcap_k` — the in-place scaled softcap over f32 `[rows, stride]` with the padded tail masked to `-inf`.
- `mg_postnorm_add_prenorm_k` — fuses the `post_norm + residual_add + next_prenorm` pair into one CTA per row (256 threads),
  bit-identical to `glue::rmsnorm` followed by `glue::add_rmsnorm`. It caches the bf16 residual in shared memory (13,312 B at
  hidden 6,656), fusing **104 pairs a round** and saving **`-22 MB`** DRAM traffic a round.
- `mg_swiglu_rot_in_k` — fuses `gb_swiglu` + the 128-point Hadamard `rot_in` (one warp per `(row, 128-wide block)`) for
  `down_proj`, bit-identical to `glue::swiglu` then `gb_exl3_rotate_in`. It fuses **52 pairs a round** and eliminates the
  **`66.5 MB/round`** `mlp_act` DRAM traffic.

**Roofs.** Arithmetic, not a measurement. Memory roofs use the nominal 273 GB/s of a GB10 (the measured `sm_121` cold-DRAM
floor is 233.37 GB/s) and the measured 1,008 GB/s read of a discrete 24 GB card. Arithmetic roofs below use the scalar FP32
FMA peaks of the general/legacy path: 14.5 TFMA/s = 29 TFLOP/s on a GB10, and on the
24 GB card about 82.6 TFLOP/s from its 128 SMs x 128 FMA a cycle at 2.52 GHz. A stage's ceiling is the larger of the two
limits; the 32Q/2KV tensor-core path removes the scalar arithmetic limit and its measured timings are in the receipts.

| Kernel | Work unit | Bytes | GB10 273 GB/s | 24 GB 1,008 GB/s | Arithmetic roof |
|---|---|---:|---:|---:|---|
| `mg_kv_write_k`, BF16 | one row (2 kv heads) | 2,064 B: 1,024 read + 1,024 write + 16 metadata | 7.6 ns a row (132 M rows/s) | 2.0 ns a row (488 M rows/s) | a copy: no arithmetic. The launch is the floor (a 2-warp launch, and a decode step launches it 52 times) |
| `mg_kv_write_k`, Q4 | one row | 1,312 B: 1,024 read + 272 write + 16 | 4.8 ns a row (208 M rows/s) | 1.3 ns a row (768 M rows/s) | about 6 kFLOP a row: 0.21 ns / 0.07 ns. Launch again |
| `mg_attn_split_k`, BF16 | one token, depth 0 | 2.15 MB | 7.9 us | 2.1 us | under 1 us |
| `mg_attn_split_k`, Q4 | one token, depth 0 | 1.52 MB | 5.6 us | 1.5 us | under 1 us |
| `mg_attn_split_k`, BF16 | one token, depth 262,144 | 56.95 GB | 208.7 ms (4.8 tok/s) | 56.5 ms (17.7 tok/s) | 57.6 GFLOP: 1.99 ms / 0.70 ms |
| `mg_attn_split_k`, Q4 | one token, depth 262,144 | 15.46 GB | 56.7 ms (17.6 tok/s) | 15.35 ms (65.1 tok/s) | the same 57.6 GFLOP: 1.99 ms / 0.70 ms |
| `mg_attn_reduce_k` | one token, depth 0 to 262,144 | 1.72 MB to 16.0 MB (slices cap at 64) | 6.3 us to 58.6 us | 1.70 us to 15.9 us | up to 8.7 MFLOP at depth 262,144: 0.30 us / 0.11 us |
| `mg_scale_softcap_k` | one f32 row of 202,112 columns | 1.617 MB (read and write) | 5.92 us | 1.60 us | 0.81 MFLOP (4 FLOP an element): 28 ns / 10 ns, plus one `tanh` an element, which is not a FLOP and is not priced here |
| `mg_scale_softcap_k` | 128 rows | 207.0 MB | 0.758 ms | 0.205 ms | 104 MFLOP: 3.6 us / 1.3 us |

Every kernel is bandwidth-bound where it is not launch-bound: the attention scans do 512 FLOP a key a head (a 128-dim dot and
a 128-dim value accumulate) plus about 10 FLOP of softmax, which is 1.0 FLOP/byte on BF16 records and 3.7 FLOP/byte on Q4,
far under the GB10 ridge of 528 FLOP/byte. The arithmetic roof is never the binding one. The two small kernels
(`mg_kv_write_k`, `mg_scale_softcap_k`) never reach their bandwidth roofs at decode sizes: one row is 2 KB or 1.6 MB, so what a
decode step pays for them is launch latency (a row-level write and a 202,112-column pass a layer, or once for the softcap).

**Attention cost by depth, per token** (`mg_attn_split_k` + `mg_attn_reduce_k`, both the 39 sliding layers at
`min(depth + 1, 2048)` keys and the 13 global layers at `depth + 1`; split reads the query 256 B a head, each key's K and V
record and the 4-byte block-table entry, and writes 520 B a slice a head; reduce reads the slice planes, the gate and writes
the bf16 output). The shared-load rows below price the 16x KV-group tensor-core path's one read of each cached key per layer:

| Depth | BF16 bytes | BF16 ceiling, GB10 / 24 GB | Q4 bytes | Q4 ceiling, GB10 / 24 GB |
|---:|---:|---|---:|---|
| 0 | 3.87 MB | 14.2 us / 3.84 us | 3.24 MB | 11.9 us / 3.22 us |
| 1,024 | 0.884 GB | 3.24 ms (309 tok/s) / 0.877 ms (1,140 tok/s) | 0.243 GB | 0.891 ms (1,122 tok/s) / 0.241 ms (4,143 tok/s) |
| 32,768 | 7.72 GB | 28.3 ms (35.3 tok/s) / 7.66 ms (131 tok/s) | 2.12 GB | 7.76 ms (129 tok/s) / 2.10 ms (476 tok/s) |
| 262,144 | 56.96 GB | 208.7 ms (4.8 tok/s) / 56.5 ms (17.7 tok/s) | 15.48 GB | 56.7 ms (17.6 tok/s) / 15.35 ms (65.1 tok/s) |

The general GQA path gives every `(row, head, slice)` warp its own scan, so the 16 query heads of a kv group each read the
same record (16 reads of every cached key per layer). For Muse's 32Q/2KV shape the tensor-core path stages the K/V tile once
per 4-row block and serves all 16 query heads from it (read-only sharing changes no arithmetic). Its shared-load ceiling:

| Depth | BF16, shared load, GB10 / 24 GB | Q4, shared load, GB10 / 24 GB |
|---:|---|---|
| 1,024 | 59.7 MB: 0.219 ms (4,574 tok/s) / 0.059 ms (16,887 tok/s) | 19.6 MB: 0.072 ms (13,894 tok/s) / 0.019 ms (51,302 tok/s) |
| 262,144 | 3.59 GB: 13.1 ms (76.1 tok/s) / 3.56 ms (280.8 tok/s) | 0.997 GB: 3.65 ms (273.8 tok/s) / 0.989 ms (1,011 tok/s) |

The measured tensor-core attention timings in the receipts close the old 16x over-read gap for the 32Q/2KV shape; the
general path remains the fallback for other GQA ratios.

**Step ceiling at 4.00 bpw** (trunk 12.58 GB + head 1.01 GB + the embedding row + the attention kernels' own bytes + the
softcap row; the attention bytes are 6 % of the step at depth 1,024 and 81 % BF16 / 53 % Q4 at depth 262,144):

| Depth | BF16 step, GB10 / 24 GB | Q4 step, GB10 / 24 GB |
|---:|---|---|
| 0 | 13.60 GB: 20.1 tok/s / 74.1 tok/s | 13.60 GB: 20.1 tok/s / 74.1 tok/s |
| 1,024 | 14.48 GB: 18.9 tok/s / 69.6 tok/s | 13.84 GB: 19.7 tok/s / 72.9 tok/s |
| 32,768 | 21.32 GB: 12.8 tok/s / 47.3 tok/s | 15.71 GB: 17.4 tok/s / 64.2 tok/s |
| 262,144 | 70.55 GB: 3.87 tok/s / 14.3 tok/s | 29.07 GB: 9.39 tok/s / 34.7 tok/s |

**Prefill ceiling.** 2 FLOP a weight on the path: 2 x 26.51 B = 53.0 GFLOP a token. At the GB10's 124 TFLOP/s tensor peak
that is 0.428 ms a token, 2,339 tok/s. At 4.00 bpw a 128-row chunk reads the 13.59 GB of weights once, 106 MB a token: 0.389 ms
a token at 273 GB/s (0.455 ms at the measured 233.37 GB/s cold-DRAM floor). The two roofs cross at a 128-row chunk (499
FLOP/byte against the 528 FLOP/byte ridge), so the prefill chunk is the point where the family stops being memory-bound. The
serving path takes the 512-row E4M3 tensor-core prefill arm (`forward_prefill_pinned_fp8`) when the device and chunk size
allow it.

### Reuse: what stays in the shared library

- **`crates/cuda/csrc/glue.cu`** (rung 1, the component library): `gb_embed` for the BF16 embedding row, `gb_rmsnorm` for the
  four folded sandwich norms, the raw final norm and the weightless `embed_norm` (an FP32 ones vector), **`glue::add_rmsnorm`**
  for the fused residual-add + next pre-norm, `gb_attn_prep` for the weightless per-head QK-norm and RoPE (`rotary_dim` 0 on
  the 13 NoPE layers, theta 500,000 on the 39 sliding ones), `gb_swiglu` for the 19,968-wide MLP, `gb_add` for the residual
  adds and `gb_topk_valid` for the 64-candidate top-k over the 202,048 valid logits (the 64 dead head columns excluded). Every
  one is width-general; a Muse-specific copy would only duplicate it. The decode/verify loop fuses `glue::rmsnorm` +
  `glue::add_rmsnorm` into `mg_postnorm_add_prenorm_k` and `glue::swiglu` + rotate-in into `mg_swiglu_rot_in_k`, while
  prefill and other families keep the shared unfused ops. The draft's block rows use raw `glue::embed` from the
  target's embedding table, and its head is the target's unembed.
- **`crates/cuda/csrc/exl3_linear.cu`** (rung 1): every EXL3 group — the 416 trunk linears in layer order
  (`prefill_linears`) and the `lm_head` group — as decode GEMV and prefill GEMM, over the eleven widths and the `mul1`
  codebook. Reused unchanged: the pack format is the shared one and no Muse constant is baked into those kernels. The
  **5-bit path uses `K2 = 10` coalesced warp shuffle-load** (one coalesced 32-lane row a step, `24 -> 10` LDGs/lane,
  `reg 220 -> 197`). The attention-projection `k/v` codepath uses the measured `(26, 4)` `KV_DECODE_PLAN` decode plan for
  `K=6,656, N=256` (`kt = 416 = 4 x (26 x 4)`, 52 CTAs on the 48-SM GB10, `16.3 us` vs `20.4 us` for `plan_for`'s `(8, 4)`).
  The 512-row prefill chunk uses the shared pinned E4M3 tensor-core arm (`forward_prefill_pinned_fp8`).
- **`crates/cuda/csrc/exl3_big.cu` / `crates/cuda/csrc/exl3_grouped.cuh` / `crates/cuda/src/exl3_split.rs`** (rung 1):
  grouped two-layer decode through `exl3_split::forward_batch` on `mlp.gate_proj + mlp.up_proj` and
  `q_proj + attn.gate_proj`, one launch for the pair, eliminating the wave tail of two sequential launches on the 48-SM
  GB10. **`forward_pre`** finishes a pre-rotated input (`mg_swiglu_rot_in_k` -> `down_proj`) without a separate rotation
  launch, and **`forward_batch_plan`** runs an explicit `(sk, wk)` plan through `gb_exl3_linear_ex_pre`. Both use the
  GB10 `m = 15`-measured cold-DRAM plans (`model.rs`): **`down_proj_5b (2, 4)`** hitting **`228.4 GB/s` = `97.9%` of the
  cold-DRAM peak**, **`q/gate (4, 4)`** saving **`204 MB`** of `Z` partials a round, and **`k/v (26, 4)`**.
  `batch_workspace_bytes` prices each layer's `z` partials even when `sk == 1` (the grouped/pre-rotated decode path always
  writes `z` for `rotate_out_sk_n`), fixing the `sk == 1` workspace under-count; the grouped arithmetic is bit-exact with
  the single-layer decode kernel.
- **`crates/cuda/csrc/dflash2.cu`** (rung 1): the draft block (dynamic convolution, context KV write, draft attention, the
  selector walk) shared through `DraftGeom` with the GLM, Flash-Next and Inkling drafts. **`draft.rs` / `dflash2.cu`**
  add in-memory **FP8 E4M3 `ConvPair`** projections (**`1.605 -> 0.813 ms/r`**), `wants`-invariant draft CUDA graphs,
  batched draft `mlp.gate+up`, and a **Hadamard-space coalesced `mma.sync.m16n8k16` FP16 Tensor-Core `Q4` draft-only
  `lm_head`**: reconstructed at boot in **`175 ms`** on the GPU, **`78` registers / `0` spills**, **`3.017 ms` @
  `229.9 GB/s` = `98.5%` of the cold-DRAM peak**, **`3/3` `dflash2` GPU tests PASS** with `cos=1.000000`. The packed head
  is auto-enabled post-KV allocation when **`>= 1.5 GiB` free VRAM headroom** remains (allowing `262K Q4 KV + DFlash-2 + Q4`
  draft `lm_head` to fit comfortably in `22.48 / 24.56 GiB` on a 24 GB RTX 4090). The family's
  engine selects `BudgetPolicy::Legacy` (a flat C1 full-`k=15` curve), and `dflash2.rs` checks the companion pack against
  `DraftGeom::MUSE_GLIMMER` (hidden, intermediate, head shapes, 52-layer tap space, `unary_scale = 1.0`, softcap 0.0,
  eps 1e-5, theta 500,000, 202,112 head columns) and refuses a mismatch by name.
- **CUDA graphs (`crates/cuda/src/graph.rs`)**: trunk verify and DFlash-2 draft (`absorb` and `propose`) shapes are captured
  and replayed (unless `REXL3_GRAPHS=0`), with bounded LRU eviction and `GraphCounters` telemetry.

### What each new kernel adds (and why a shared kernel does not fit)

| Kernel | Adds | Why not the shared kernel |
|---|---|---|
| `mg_kv_write_k` | the 68-byte Q4 record (4 E8M0 group scales a head, E2M1 nibbles, midpoint ties down) beside the BF16 record; the ring page index `(pos / 256) % ring_pages`; a per-row slots array or a single slot; pages past `max_pages` or with `block_table < 0` skipped | `gb_kv_write` (`crates/cuda/csrc/attention.cu`) writes BF16 256-dim heads (`[n_blocks][256][NKV][256]`) into absolute pages only, with no ring and no q4 record |
| `mg_attn_split_k` | the two record formats and the ring at 128-dim heads with 32 query over 2 kv heads; the **Tensor-Core 16x KV-group path** for `heads / kv_heads == 16` (`mma.sync.aligned.m16n8k16` BF16+Q4, 4-row row-invariant, shared 32-key K/V staging, 0 register spills) beside the general scalar path; slices cut by the row's own length (`nsplit = min(ceil(len / 512), 64)`), so a row's bits do not depend on the other rows, the batch size or the chunking (decode and prefill run this same kernel; prefill passes `slots == nullptr` and `slot0`) | `gb_attn_decode` / `gb_attn_prefill` are BF16 only, 256-dim heads, fixed to the 24/4, 24/2, 16/2 and 8/2 head shapes, full causal, with a chunk-in-order merge; they have no ring and no q4 record |
| `mg_attn_reduce_k` | the exact log-sum-exp merge of the split kernel's planes with the single bf16 rounding, and the sigmoid output gate folded into the epilogue (`bf16(bf16(attn) * sigmoid(bf16(gate)))`) in the same kernel; a zero write for a row with no visible allocated key | the shared decode merges inside its own kernel over its own partial layout; `gb_gate_mul` would be a second launch over `rows x heads x 128` values, and the merge itself has no exported op |
| `mg_scale_softcap_k` | `cap * tanh((x * scale) / cap)` in place over f32 `[rows, stride]`, with the padded tail `[valid, stride)` masked to `-inf`, in one pass | the closest shared op is `gb_inkling2_logit_softcap` (same layout and mask, `cap * tanh(x / cap)`), which has no inner scale; a second pass for the `1 / sqrt(26)` multiply would read and write the row again, doubling the 1.6 MB of traffic and the 5.92 us roof to 11.8 us |
| `mg_postnorm_add_prenorm_k` | fuses `glue::rmsnorm(post_norm)` + `glue::add_rmsnorm` + `next_prenorm` into one CTA per row with the bf16 residual cached in shared memory; 104 pairs/round, `-22 MB` DRAM | `glue::rmsnorm` and `glue::add_rmsnorm` are two launches with a global bf16 round trip between them; the shared pair has no `post_norm_eps = 1e-8` sandwich-norm fusion |
| `mg_swiglu_rot_in_k` | fuses `gb_swiglu` + the 128-point Hadamard `rot_in` in registers (one warp per row/128-block); 52 pairs/round, removes `66.5 MB/round` `mlp_act` traffic | `glue::swiglu` and `gb_exl3_rotate_in` are two launches that write and re-read the full `[rows, 19968]` bf16 activation |

The softcap and the write are launch-limited, the attention pair is band-limited, and the new kernels exist only where the
record layout, the ring and the arithmetic order are Muse's own.

## Exactness and tests

- `// gb-nvcc: --fmad=false` is the first line: every `a * b + c` is two separately rounded operations, so the host mirror in
  `crates/cuda/src/muse_glimmer.rs` reproduces the bits with the same order.
- **Row invariance.** One warp owns each `(row, kv head)` of the write. For the tensor-core split path each warp owns one row
  of a 4-row block and the 16 query heads of its kv group as the mma tile; a K/V tile staged for another row that holds no
  key of this row is masked to `-inf` and is an exact no-op. The general path keeps one warp per `(row, head, slice)` /
  `(row, head)`. Every reduction runs in a fixed order: the xor butterfly 16..1 inside a warp, keys walked in ascending
  absolute position in 32-key blocks. A row's visible key range `[lo, p]` (window 0 means full causal) is cut by a rule of
  the row's own length (`nsplit = min(ceil(len / 512), 64)`), so a row's bits depend only on its `(q, gate, pos, slot)` and
  its slot's K/V pages. A NaN in any score is kept and propagated (`nan_max` keeps it where `fmaxf` would drop it); a row
  with no visible allocated key writes zeros.
- **Q4 write.** The scale is one a group of 32 dims (lanes 8g..8g+7, an xor reduction over lanes 2, 4, 8), the E8M0 byte
  comes from the bits of the group's amax with no logarithm, and a magnitude on a midpoint takes the lower code. The
  tensor-core split path decodes each Q4 record once to exact bf16 in shared memory before the mma tile.
- **Tensor-core parity.** The 32Q/2KV path rounds P to bf16 for the PV mma (like the shared attention kernels), so its
  differential tolerance covers that single rounding; decode and prefill run the same split/reduce kernels.
- **Misses.** A row with a negative position, an invalid slot, a page index past `max_pages` or an unallocated page writes
  nothing (in the write) and contributes nothing (in the scan).
- `crates/cuda/tests/muse_glimmer_exact.rs` runs the differential tests against the device and skips without one; the host
  unit tests run anywhere. The wrappers refuse a bad shape with error 1 and launch on the given stream without synchronising.

## Verification and measurements (`sm_121`, GB10)

Verified on an `sm_121` GB10 host (`nvcc 13.0`, `rustc 1.89.0`, `REXL3_CUDA_ARCH=sm_121`, `pdl_mask=7`) with the public
packs `vcruz305/Muse-Glimmer-1.5-30B-SAGE-REXL3-4.38bpw` (`4.38 bpw` EXL3 target, `16.28 GiB`) and
`vcruz305/Muse-Glimmer-1.5-30B-DFlash2-SAGE-REXL3-4.00bpw` (`4.00 bpw` EXL3 `DFlash2DraftModel`, `1.62 GiB`,
`block_size = 16`, taps `[1, 13, 25, 37, 49]`), with the measured `233.37 GB/s` cold-DRAM floor:

- **GPU verification (Wave-3):** `sm_121` (`nvcc 13.0.88`): `muse_glimmer_exact` **15/15**, `exl3_split` **17/17**,
  `dflash2` **5/5**, and **0 register spills** across `muse_glimmer.cu` and `dflash2.cu`; `sm_89` (`nvcc 12.8.93`): clean
  release compile of `rexl3-serve` and all three CUDA test binaries. `muse_glimmer_exact` covers BF16 and Q4 KV writes,
  SWA-2048 ring wraparound, global multi-chunk
  merge, fused sigmoid gate, tensor-core 32Q/2KV row invariance across multiple slots/ring/pages, `scale_softcap` tail
  masking and NaN propagation, decode == prefill parity, and the fused `postnorm_add_prenorm` and `swiglu_rot_in`
  bit-identity tests.
- **Tensor-Core `mg_attn_split_k` (`mma.sync.m16n8k16` BF16+Q4, 32Q/2KV, 4-row row-invariant, 0 register spills):**
  measured legacy -> tensor-core latency:
  - 200-token context: **`59.4 -> 16.2 us`**
  - 1K context: **`140.8 -> 30.7 us`**
  - 8K context: **`182.4 -> 30.7 us`** (`273 GB/s` effective)
  - 64K context, verify `rows = 12`: **`5,364 -> 375 us`** (**`14.3x`**)
  - **`0.406 ms/round`** in steady-state speculative decode.
- **Serving path upgrades (Wave-6b):**
  - `exl3_linear.cu`: `K2 = 10` 5-bit coalesced warp shuffle-load (`24 -> 10` LDGs/lane, `reg 220 -> 197`).
  - `muse_glimmer.cu`: fused `mg_postnorm_add_prenorm_k` (104 pairs/round, `-22 MB` DRAM) and `mg_swiglu_rot_in_k`
    (52 pairs/round, removes `66.5 MB/round` `mlp_act` traffic), plus the Tensor-Core `mg_attn_split_k`.
  - `model.rs` / `exl3_split.rs`: `forward_pre` + `forward_batch_plan` with GB10 `m = 15`-measured cold-DRAM plans:
    `down_proj_5b (2, 4)` hitting `228.4 GB/s` (`97.9%` of peak), `q/gate (4, 4)` saving `204 MB` `Z` partials/round, and
    `k/v (26, 4)`.
  - `draft.rs` / `dflash2.cu`: in-memory FP8 E4M3 `ConvPair` projections (`1.605 -> 0.813 ms/r`), `wants`-invariant draft
    CUDA graphs, batched draft `mlp.gate+up`, `BudgetPolicy::Legacy` flat C1 full-`k=15` curve, and the Hadamard-space
    coalesced `mma.sync.m16n8k16` FP16 Tensor-Core `Q4` draft-only `lm_head` (`175 ms` GPU pack at boot, `78` registers,
    `0` spills, `3.017 ms` @ `229.9 GB/s` = `98.5%` cold-DRAM peak, auto-enabled post-KV when `>= 1.5 GiB` free VRAM
    headroom remains).
  - Trunk verify and DFlash-2 draft CUDA graph capture (100% graphed in steady-state rounds); 512-row FP8 tensor-core prefill
    (`forward_prefill_pinned_fp8`); upstream raw `embed_tokens` + `unary_scale = 1.0` DFlash-2 parity fix.
- **Final Wave-6b measured GB10 speculative decode (`4.38 bpw` EXL3 target + `4.00 bpw` DFlash-2, `temp = 0`, bit-exact
  greedy parity verified):**
  - **Steady-state 15-row round: `85.21 ms/round`** (`73.89 ms` trunk + `11.32 ms` draft, 100% graphed) = **`85.0%`** of the
    **`72.44 ms`** true cold-DRAM weight floor (`63.38 ms` trunk + `9.06 ms` draft, excluding the non-scanned
    `embed_tokens` table); down **`-16.9 ms/r`** from `102.10 ms` at Wave 0 while verifying **`2.1x`** more rows.
  - **Prose (`B+tree`):** `43.67 tok/s` e2e (`45.72 tok/s` node-traced `nsys`, `~51.8 tok/s` pure decode, `3.98-4.41 tok/r`).
  - **CodeEdit (`320 tok`):** `69.29 tok/s` e2e (`6.51 tok/r`).
  - **Math (`180 tok`):** `90.53 tok/s` e2e (`8.95 tok/r`, `~99 tok/s` pure decode).
  - **SQL (`320 tok`):** `87.19 tok/s` e2e (`8.18 tok/r`, `~92 tok/s` pure decode).
  - **JSON (`320 tok`):** `62.55 tok/s` e2e (`5.60 tok/r`).
  - **ToolCall (`tools` schema, `260 tok`):** `88.65 tok/s` e2e including a `774`-tok prefill (**`11.26 tok/r`, `132.1 tok/s`
    pure decode**).
- **Wave-3 measured GB10 speculative decode (`4.38 bpw` EXL3 target + `DFlash-2` `4.00 bpw`, `q4` KV, `262K` context,
  `pdl_mask=7`):**
  - **Single-stream short decode (`t=0`, bit-exact greedy parity):** **`82.28-83.52 ms/round`** (down **`-0.93%` to
    `-1.31%`** vs `83.05-84.51 ms/r`): B+tree **`41.51 tok/s`**, Math **`66.64 tok/s`**, Python **`35.57 tok/s`**,
    ToolCall **`104.33 tok/s`**; sampled (`t=1.0`, `top_p=0.95`, `top_k=64`, `seed=1`): Math **`55.52 tok/s`**,
    Python **`47.63 tok/s`**.
  - **Long-context `q4` KV decode:** `32K` **`89.03 ms/r`** (`-3.05%` vs `91.84 ms/r`), `64K` **`93.94 ms/r`**.
  - **Cold prefill (`q4` KV, fused `rotate_in_quant_e4m3` + `swiglu_rot_in_quant_e4m3` + adaptive 4/8/16-row shared-KV
    TC attention + tail-2048 draft absorb skip):** `2K` **`1,081 tok/s`** (`+7.2%`), `8K` **`1,366 tok/s`**
    (`+10.5%`, `6.63s -> 6.00s`), `32K` **`1,227 tok/s`** (`+13.5%`, `30.29s -> 26.69s`), `64K` **`1,073 tok/s`**
    (`+17.1%`, `71.56s -> 61.09s`), `128K` **`894 tok/s`**.
- **Wave-3 + Multi-Stream Concurrency V3 (`--slots 4 --max-model-len 262144 --kv-dtype q4`, batched `draft_batch` +
  `qhead_gemm_kernel<BITS, RT=1/2/4>` + `BATCH_MAX_ROWS=64` grouped `NT=2..4` + `PRE_ROT_MAX_ROWS=16` +
  `MG_GRAPH_LIMIT=128`):**
  - **Greedy (`t=0`, 4 prompts, 4/4 bit-exact parity vs `C=1`, `0` trunk evictions, `0` step errors):**
    - `C = 2`: **`69.06 -> 73.48 tok/s`** aggregate (`+6.4%`, `43.54 tok/s`/stream mean, `90.50 ms/r` = `10.94` draft /
      `79.56` verify vs `103.32 ms/r` before).
    - `C = 4`: **`94.32 -> 129.12 tok/s`** aggregate (**`+36.9%`**, `35.74 tok/s`/stream mean, `110.28 ms/r` = `14.41`
      draft / `95.87` verify vs `126.10 ms/r` before).
  - **Sampled (`t=1.0`, `top_p=0.95`, `top_k=64`, `seed=1`):**
    - `C = 2`: **`71.02 -> 81.45 tok/s`** aggregate (**`+14.7%`**, `51.00 tok/s`/stream mean, `89.98 ms/r` = `11.26`
      draft / `78.72` verify vs `104.47 ms/r` before).
    - `C = 4`: **`90.90 -> 105.62 tok/s`** aggregate (**`+16.2%`**, `32.26 tok/s`/stream mean, `104.20 ms/r` = `14.30`
      draft / `89.90` verify vs `133.63 ms/r` before).
- **Prefix cache:** snapshots copy the global KV pages, the whole 87.75 MiB SWA rings and, with a draft, its context ring;
  cold == warm restore produces bit-exact greedy outputs.

## Verification and measurements (`sm_89`, RTX 4090 24 GB)

Verified on a discrete `sm_89` 24 GB NVIDIA RTX 4090 (`nvcc 12.8`, `rustc 1.89.0`, `REXL3_CUDA_ARCH=sm_89`, 128 SMs) with
full **`262,144`-token Q4 global KV + DFlash-2 (`4.00 bpw`) + Q4 Tensor-Core draft `lm_head`** resident in **`22,478 / 24,564 MiB`**
(`1,665 MiB` free headroom):

- **Ada `sm_89` serving path upgrades:**
  - `exl3_linear.cu`: native Ada `sm_89` TN `E4M3` FP8 prefill (`unpack_e4m3_kernel<K2, CB, TRANSPOSE=true>` + `TRANSA=OP_T`
    + 32 MiB cuBLASLt workspace + `CUBLASLT_MATMUL_DESC_FAST_ACCUM=1`) unlocking Ada FP8 tensor cores without altering the
    `sm_121` NN path; graphed power-of-two FP8 prefill chunks (`2048 -> 1024 -> 512 -> 128` ladder via `prefill_take`).
  - `exl3_linear.cu` / `exl3_split.rs`: explicit-plan grouped EXL3 decode (`gb_exl3_linear_grouped_plan_pre`) supporting both
    `sk == 1` (`ZM=0` in-kernel finish, removing `530 MB/round` of `Z` partial traffic and 104 launches/round on `gate+up`)
    and `sk > 1` (`ZM=1` grouped `k+v (52, 4)`), with explicit IEEE rounding (`__fmul_rn` / `__fmaf_rn` / `__fadd_rn`) for
    bit-identical single-vs-grouped parity across `sm_89` and `sm_121`, and `3 blk/SM` `__launch_bounds__` for `WK=4`.
  - `muse_glimmer.cu` / `draft.rs`: `SWA_SPLIT_TOKENS = 128` (filling all 128 SMs on the 39 SWA layers), dynamic global
    attention `max_kv_len` split cap, and occupancy-aware 128-SM `draft_plan`.
  - `alloc.rs`: removed unused `2.7 GiB` `lm_head` prefill scratch reservation so full `262K Q4 KV + DFlash-2 + Q4` draft
    `lm_head` fits on 24 GB GPUs.
- **GPU tests (`sm_89`):** `cargo test --release --locked -p gb-cuda --test exl3_split` — bit-identical grouped vs
  single-layer parity on both `sm_89` and `sm_121` (single-layer and grouped `forward_batch` / `forward_batch_plan`,
  explicit-plan `sk == 1` and `sk > 1`, and `batch_workspace_bytes` covering `z` partials at `sk == 1`) — and
  `--test muse_glimmer_exact` (**13/13 passed**).
- **Sustained sampled speculative decode & quality (SixCat `v0.9.0` `challenge-v2`, 64K thinking budget, `temperature=1.0`,
  `top_p=0.95`, `top_k=64`, `seed=1`, `vcruz305/Muse-Glimmer-1.5-30B-SAGE-REXL3-4.38bpw` + `vcruz305/Muse-Glimmer-1.5-30B-DFlash2-SAGE-REXL3-4.00bpw`):**
  - **`120 / 120` scored (`0` errors, `0` engine step errors)** across **`520,930`** completion tokens (`55.1 min` wall time):
    **`80.83%`** overall (Knowledge `60`, Math `95`, Truth `50`, Instruct `100`, Code `95`, Tools `85`).
  - **Engine decode throughput (sampled `temp=1.0`, `127,811` speculative rounds, `521,877` generated tokens):**
    **`160.23 tok/s`** engine decode (**`157.62 tok/s`** wall e2e), **`25.48 ms/round`** mean (`21.95 ms` trunk verify +
    `3.54 ms` DFlash-2 draft, **`4.08 tok/round`** mean sampled acceptance across 120 items up to 64K context).

## Remaining work

- **Vision tower:** the GPU-native BF16 vision tower, Lanczos preprocessing, pixel shuffle/adapter and multimodal prefill are implemented and match the PyTorch oracle (`cos=1.00000000` on all four fixtures); text-only packs continue to serve with `--no-vision` or when the pack has no vision weights.
- **General attention shapes:** the tensor-core shared-KV path covers `heads / kv_heads == 16` (Muse's 32Q/2KV); other GQA
  ratios keep the scalar one-warp-per-head path.
- **Multi-node TP and validated fingerprint pins:** single-GPU serving is supported in this PR; pack fingerprint pins
  (`crates/model/src/fingerprint.rs`) and runtime profiles will follow once published release packs are finalized.
