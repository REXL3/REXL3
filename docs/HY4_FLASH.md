# Hy4 flash (`hy_v4_flash`)

What the engine knows about Tencent's Hy4 flash family (both `Hy4-flash` and `Hy4.1-flash`), what was checked and how, and
what is not built. Written with the first change that registers the family; each later change adds its own section.

**Status: the family is registered and both variants are implemented, with the component gate still closed.** `Hy4-flash`
(DFly2.0) and `Hy4.1-flash` (DFly2.1) are detected, their configs parsed and checked, and their forward, speculative
drafter, CUDA graphs and prefix cache are built in this tree. The components named by `families::hy_v4_flash::REQUIRED` are
not yet listed in `BUILT_COMPONENTS` until their GPU gates are recorded, so `build` refuses naming each one. The decode,
graph, prefill and Engram paths below are the shipped ones, all always on.

## Sources

- Checkpoints: `tencent/Hy4-flash` on the Hugging Face Hub, revision `d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959` (bf16, 148
  shards, 1,964 tensors, 220,251,201,958 parameters), and its Hy4.1 configuration (`config_hy41.json` in the fixture).
  Licence: Tencent Hy License 1.0. Fixtures and their provenance: `testdata/hy_v4_flash/README.md`.
- Reference implementation: transformers pull request 50903 at commit `c2ec850510a37978ea83df226589623d5f2be776`, read as a
  reference. No code of it is in this repository.

## The model, from its config and tensor list

| | |
|---|---|
| Decoder | 42 layers, hidden 3,072, vocabulary 120,832, window 1,048,576 |
| Attention | Gated multi-head latent attention on every layer; the cached row is 576 values (a 512-wide latent and one 64-wide rotated key shared by all heads) |
| Sparse layers (12: 0, 1, 5, 9, ..., 41) | 32 heads; every earlier token up to 2,048 keys, then the 4-token groups a compressed indexer selects (511 groups and the query's own) |
| Sliding layers (30) | 64 heads; the current token and the 511 before it |
| Per head | 192 key dims without position, 64 rotary key dims, 256 value dims. The key and value widths differ, so `kv_b_proj` splits 192 / 256 per head |
| MLP | Layer 0: dense, 13,824 wide. Layers 1-41: 512 routed experts (16 per token) in a 1,536-wide latent space between a down- and an up-projection, plus one full-width shared expert |
| Residual | 4 hyper-connection streams, read and written through learned per-stream weights, with no stream-to-stream mixing |
| Engram | Hashed bigram and trigram tables before layers 1, 11, 21 and 31 (the config's ids 2, 12, 22, 32 are one-based); 16 heads a layer, 96-wide rows, about 165 million rows a table |
| Vision | 27 layers, hidden 1,152, patches of 16, a 2 x 2 convolutional merger to 3,072 |
| Drafter | 5 layers that read the cache and the indexer's selection of layers 25, 29, 33, 37 and 41 |

Parameters by role (`families::hy_v4_flash::roles`, counted by `inventory`'s tests):

| Role | Parameters |
|---|---|
| Routed experts, stacked `[512, ...]` per layer | 148,579,024,896 |
| Engram tables | 63,360,615,936 |
| Drafter | 845,686,433 |
| Vision tower and projector | 466,629,360 |

## The two variants

| | `Hy4-flash` | `Hy4.1-flash` |
|---|---|---|
| Config fixture | `testdata/hy_v4_flash/config.json` | `testdata/hy_v4_flash/config_hy41.json` |
| Drafter | DFly2.0 | DFly2.1 |
| Predictions | 5 | 7 |
| Block size | 6 | 8 |
| Trunk query slots | 6 | 7 (`sample_from_anchor = true`) |
| MTP fusion | `slot0` | `fuse012` (gates `gate`, `gate1`, `gate2` on slots 0, 1, 2) |
| Output correction | `hidden_correction` | low-rank `logit_correction` (`rank 128`, `intermediate 3072`, 7 slot scales) |
| Confidence head | reads the 3,072-wide hidden row | reads the 3,200-wide `[hidden, low-rank]` row |
| Inventory | 1,601 plain tensors + 63,253 compressed linear groups + 8 Engram sidecar tensors | 1,968 plain tensors (stacked MoE expert weights and BF16 Engram tables) |

`Hy4-flash` config uses `speculative_config.num_speculative_tokens = 5`, `dfly_block_size = 6` (predictions + 1),
`dfly_mtp_fusion = "slot0"`, `dfly_enable_hidden_correction = true`, no logit correction, and `query_slots = 6`
(anchor plus five predictions). `Hy4.1-flash` carries no `speculative_config`: `dfly_block_size = 8` derives 7
predictions, `dfly_mtp_fusion = "fuse012"`, `dfly_enable_hidden_correction = false`, `dfly_enable_logit_correction = true`,
`dfly_logit_correction_rank = 128`, `dfly_logit_correction_intermediate_size = 3072`,
`dfly_logit_correction_num_slots = 7`, `dfly_confidence_head_with_lc = true` and `dfly_sample_from_anchor = true`, so
`query_slots = 7` (one per prediction, slot offset 0 instead of 1) and the verify block is 8 rows. Both keep the 42-layer
trunk, the hyper-connection residuals, sparse/sliding gated MLA, and the latent MoE; `Hy4.1-flash` sets
`engram_fp8_embedding = false`, so its Engram tables are BF16.

## Day-0 forward, drafter, graphs and cache

- **Forward** (`model.rs`, `device.rs`, `alloc.rs`): the 42-layer iHC/MLA/SWA/LatentMoE trunk, NVMe-streamed Engram
  tables joined before layers 1, 11, 21 and 31, and the head. One forward implements `Hy4-flash` and `Hy4.1-flash`; the
  variant is selected by `dfly` config fields (5 vs 7 predictions, 6 vs 7 query slots, `fuse012` gates,
  logit correction, and the confidence-head width).
- **DFly2.0 speculative decoding** (`dfly.rs`, `model.rs`): five draft layers, six query rows (anchor + five mask slots),
  `slot0` MTP fusion, and hidden correction of slots 1..=5 in order. Draft budget is 2/3/5 by the accept estimate.
- **DFly2.1 speculative decoding** (`dfly.rs`, `model.rs`): five draft layers, seven query rows, `fuse012` fusion
  (`gate * fused` added to slots 0, 1 and 2; `gate1`/`gate2` required in the weights), low-rank `logit_correction`
  applied to the vocabulary logits per step (`logits += out_proj(slot_scale * down_proj(swiglu(gate_proj(combined)) * up_proj(combined)))`
  over `cat(hidden_norm(h), embed_norm(E(prev)))`), `sample_from_anchor = true` (offset 0), and the confidence head
  reading `cat(hidden, low)` of width `hidden + rank = 3200`. Draft budget is 3/5/7. `apply_fuse012_ref` and
  `apply_logit_correction_ref` are the pure-Rust references tested on CPU.
- **CUDA graphs** (`graphs.rs`): decode and speculative verify run as captured graphs, always on, keyed by rows, verify,
  head, slot, top-k count and split gate; see "Decode CUDA graphs" below for the shape policy and limits.
- **Prefix caching** (`prefix.rs`): a snapshot copies a slot's SWA ring rows, sparse KV, pooled indexer groups and token
  history to host memory; a restore writes them back to the same device addresses and resets host state. The minimum
  warm tail is 64 tokens (`prefix::PREFIX_MIN_TAIL`); the automatic cache is bounded to 2,048 MiB (`DEFAULT_CACHE_MIB`)
  and a forced-on cache is built with at least 128 MiB (`REQUIRED_MIN_MIB`). Copies run between requests, never inside a
  forward or a capture. The registered `REXL3_PREFIX_*` overrides apply (`prefix::prefix_config`): `REXL3_PREFIX_MIN_CUT`,
  `REXL3_PREFIX_TAIL`, `REXL3_PREFIX_GHOST_GAIN` and `REXL3_PREFIX_MIN_GAP` (tokens), plus `REXL3_PREFIX_CHECKPOINT` and
  `REXL3_PREFIX_EVICTION` for the long-prefill policy; unset keeps the Hy4 defaults (`min_cut = window`, `tail = 64`,
  `ghost_min_gain = 256`, `min_gap = 128`).

## What is checked, and how

All on a CPU; there is no GPU code for this family's tests.

- **Config** (`crates/model/src/families/hy_v4_flash/config.rs` and `role_config.rs`). Every `text_config` key of the
  published config is in exactly one of three lists: parsed, pinned to its one supported value, or ignored with a reason.
  A test requires that of the fixture's 110 keys. An unknown key, a pinned key with another value, a missing shape key
  and a contradictory config (a derived key that disagrees with its sources) are each refused naming the key. A geometry
  other than the published one is refused by `check_shapes`. The Hy4.1 fixture is parsed by the same parser:
  `dfly_block_size = 8` must equal `predictions + 1`, `fuse012` and `dfly_use_mtp_fuse012` must agree, hidden and logit
  correction are mutually exclusive, `confidence_head_with_lc` requires logit correction, and `logit_correction` needs
  positive rank, intermediate size and slot count.
- **Tensor recipe** (`crates/model/src/families/hy_v4_flash/inventory.rs`). The recipe generated from the published config
  equals the checkpoint's tensor list, name by name, dtype and shape: all 1,964 tensors, none missing and none extra
  (`the_recipe_of_the_published_config_is_exactly_the_checkpoints_tensor_list`). The list is
  `testdata/hy_v4_flash/source_tensors.tsv`, read from the shard headers. A missing tensor, an extra one, one of another
  shape and one of another dtype are each refused by name. Changing a config field that sets a shape makes the
  checkpoint fail the check; the one field tried that sets no shape (`num_experts_per_tok`) is noted in the test as
  invisible to an inventory. The Hy4.1 recipe (`new_hy41`) emits the 1,968-tensor layout, with
  `model.dfly_layers.logit_correction.*`, `model.dfly_layers.mtp_fusion.gate1`/`gate2` and
  `model.dfly_layers.confidence_head.proj.weight` of shape `[1, 3200]`, and no `hidden_correction.*` names.
- **Serving artifact tensor list** (`inventory.rs`, `check_pack`). An artifact made of the checkpoint's list with every
  expert stack replaced by per-expert compressed linears passes; the bf16 checkpoint itself, a missing part, a block of
  another shape, an expert past the last, a grid linear stored twice, and a compressed group in place of an odd-width or
  kept tensor are each refused by name. Two sizes the config does not carry (the token map's 120,818 entries and the
  drafter MLP's 9,216) are constants checked against the checkpoint's tensor list.
- **Family** (`crates/model/src/families/hy_v4_flash/mod.rs`). The registry routes the architecture here for both
  configs; the plan lists the family's components, the bf16 checkpoint itself is refused as not the serving format, and
  `build` refuses naming each missing component.
- **Drafter contracts** (`dfly.rs`). `TargetReuse` binds the five draft layers to target KV/index layers
  `[25, 29, 33, 37, 41]`; `QueryBlock` builds 6 rows for DFly2.0 and 7 rows for DFly2.1, refusing bad prediction counts
  and slot counts. Pure-Rust references cover `fuse012`, low-rank logit correction and hidden correction.
- **Chat format** (`crates/server/src/formats/hy_v4.rs`). The model's template renders under the server's template
  engine; the three reasoning levels set the mode line and only `no_think` closes the reasoning block; a tool-call
  history renders in the model's tags; a tool-call block parses with schema-typed arguments.
- **Integration test** (`crates/model/tests/hy4_1_dfly21.rs`). Parses both fixtures through `HyV4FlashConfig` and the
  family registry, checks both drafter configurations, both inventories, the `fuse012` and logit-correction reference
  identities, and both memory plans (`DECODE_MOE_ROWS = 16` holds the 8-row Hy4.1 verify and the 6-row Hy4.0 verify).

## The memory model is planned, not measured

`crates/model/src/families/hy_v4_flash/memory.rs` states what the forward must keep, and the plan is exercised by the
integration test rather than compared against a live allocation.

| Item | Bytes | Basis |
|---|---|---|
| Per token | 14,592 | 12 sparse layers x (576 x 2 + 128 x 2 / 4) |
| At 1,048,576 tokens | 13.5 GiB of rows + 0.75 GiB of pooled indexer keys | the line above |
| Per slot | 17,707,016 | 30 sliding rings of 512 rows, 12 open-group key rings, 2 token ids |
| Per window row | 34,560 | the row held aside on each sliding layer |
| Scratch per row, reserve | an itemised estimate and 5 GiB | `memory::chunk_scratch_bytes`, `memory::fixed_scratch_bytes` |

## Decode fast paths (always on)

The verified wave-7 kernel selections are always on: the Hy4 family registers no environment switch for kernel selection
(`model.rs` keeps each selection as a constant). Three GPU paths replace single-block legacy kernels on decode.

- **Two-stage top-k** (`topk_fast_fits`: `k <= 64`, at most 16 rows, vocab 16,384 to 131,072): the logits' top-`k` runs as two launches. Below 16,384 the legacy kernel runs, because a `-inf` tie can pad differently there (D1). Stage 1
  takes the exact top-`k` of each of 64 vocab slices in its own block; stage 2 merges the 64 x `k` candidates. Exact ties resolve
  in the order the legacy tree resolves them. A CPU model of the legacy tree gives the same ids and values on tie-heavy inputs
  (`two_stage_topk_*` tests).
- **Multi-SM iHC** (`ihc_*`): the iHC mix for up to 8 decode rows (`IHC_FAST_MAX_ROWS`) sums its stream statistics over 32 blocks per row, then one block per row
  writes the normalised output. The accumulate runs on 24 blocks per row and is bit-identical to the legacy kernel. The mix differs
  from the legacy kernel only in f32 summation order; the CPU model's worst error is 5.4e-7 relative on the output, inside the 1e-6 test bound.
- **Top-511 emission** (`hy4_idx_top511_radix_kernel`): the 511-group selection runs as 256-thread
  chunks with warp ballots instead of one thread. A CPU model gives the serial selection's indices and order, including all-tie
  and 65,536-group inputs (`ballot_emission_*` tests).

The CPU ports of these kernels live in `families::hy_v4_flash::fast_sim` and check the algorithms against the legacy kernels.

## Wave-4 kernels (tensor-core indexer, split projection, sparse flash)

- **Tensor-core indexer score** (`hy4_idx_score_tc_kernel`): the indexer score for prefill (`rows >= 16`, one slot, contiguous) runs as 16x16x16 bf16 WMMA tiles, 8 rows and 32 groups per block, the query split into bf16 hi and lo parts. It is not bit-identical to
  the scalar score. The CPU model's worst error is about 5e-6 relative, and its top-511 selection matches on every sampled row
  (`tc_score_*` tests).
- **Split index projection**: for decode batches of up to 8 rows, the index projection's 128 columns run over 16 blocks per row, and a
  128-thread finish applies the RMSNorm. The CPU model matches the single-block kernel bit for bit, including the f32 normalised
  values (`proj_split_*` test).
- **Sparse flash MLA** (`hy4_mla_sparse_flash_kernel`): sparse layers run with 16 heads per block, so each decoded key
  is shared by 16 heads. Prefill (`rows >= 16`) uses one key split. Decode (`rows <= 8`, and every
  position >= 511) uses 8 key splits merged by `hy4_mla_sparse_merge_kernel`. The CPU model's worst error is 4.6e-4 relative on the
  fp16 output, inside 1e-3 (`sparse_flash_*` tests).

## Decode CUDA graphs

Always on (`graphs::enabled()`): a window of one request and 1 to 8 rows (`DECODE_GRAPH_MAX_ROWS`; a decode row, or a speculative verify) runs as five graphs instead of about 1,700 kernel launches. Any other shape (more than one request, or rows outside 1..=8) runs eagerly.

- The four Engram tables join on the host before layers 1, 11, 21 and 31, so the forward splits there into five GPU-only segments: embed and layer 0; layers 1 to 10; 11 to 20; 21 to 30; and 31 to 41 with the head and top-k. Each join and its staged copy runs between segments, outside the graphs.
- A graph is keyed by every host value its launches take: rows, verify, the head (none, last row or all rows), the slot, the top-k count, and the split gate (`min_pos >= 511`). Positions and tokens are read from device buffers, so one graph serves every position past the gate.
- A shape runs eagerly on its first sighting, is captured on its second, and replays after that. The cache keeps 16 shapes (`SHAPE_LIMIT`), least recently used out (80 graphs at most). A refused capture runs its shape eagerly for the rest of the process. A replay the runtime refuses with a per-call code (1, 2, 9, 600 or 701) demotes its shape to eager after the stream drains, instead of retrying the broken graph; a sticky device fault is fatal, as for any launch.
- The shape maps are bounded: at most 256 seen or eager entries per cache (`UNREADY_LIMIT`), dropped seen entries first, so the map does not grow with the key space over the uptime.
- **Propose**: one draft cycle runs as two graphs in place of its per-layer and per-draft launches. The trunk (mtp fusion and the five Sparse-MLA layers over the query rows — 6 for DFly2.0, 7 for DFly2.1) is keyed by slot, snapshot row and the split gate (`min_pos >= 511`); the draft loop is keyed by its draft count. The query block and the zeroed carry are uploaded before the trunk, and the confidence gate runs between the two graphs, so the drafts come back in one download. At most 48 trunk graphs (`PROPOSE_TRUNK_LIMIT`) and 5 draft-loop graphs (`DRAFT_MAX`) are held. DFly2.1's logit-correction draft loop runs eagerly per step because it reads the slot-scaled low-rank vector back (`can_graph_propose` is false for a logit correction); its trunk still runs under the graph policy.

`families::hy_v4_flash::graphs` holds the segment plan, the propose keys, the shape policy and the replay-fault policy, each with CPU tests. `Hy4Model::graph_stats()` counts replays, captures, refusals, evictions and demotions for the forward and the propose (`propose_*`), and the server logs them every 100 forwards (`STATS_EVERY`) as `event=hy4_graph_stats` (`captures > 0`, `replays > 0`, `capture_failures == 0`, `demotions == 0` is the healthy line).

## Prefill chunk

The prefill chunk is the widest forward: the SWA rings, the scratch and the memory plan are sized for it. Serving always takes the auto ladder (`alloc::requested_prefill_chunk_of_process` returns `None`): 2048 rows when the chunk's build bytes (its scratch, and one SWA ring per slot) fit above the server's memory floor (`REXL3_MEMORY_FLOOR_GIB`, default 8 GiB), else 1024, else 512. The admitted chunk is logged once as `event=hy4_prefill_chunk_admitted`.

- `alloc::parse_prefill_chunk` also accepts a named tier (512, 1024, 2048 or the opt-in 4096) for tests and plans, and a named tier is never downgraded: it is refused at start-up if its build bytes do not fit above the floor. A value between tiers rounds up, and a value past 4096 is 4096. An unparsable value is the auto ladder.
- The ring and scratch budgets at each tier are in `crates/model/src/families/hy_v4_flash/memory.rs` (`chunk_scratch_bytes`, `swa_ring_bytes`), and the 4096 budget is pinned by a test.

## Wave-5 and wave-6 kernels

- **SWA WMMA** (`hy4_mla_swa_flash_wmma_kernel`): SWA prefill chunks (`rows >= 16`, `window <= 512`, a ring that holds the window and the batch's other rows) run this kernel. It keeps the math and guards of `hy4_mla_swa_flash_kernel` but uses 27,840 B of static
  shared memory instead of 94,400 B: 8 warps split the 36 k-steps of S, Q (hi and lo) and O stay in registers, and the softmax
  is a fused 16-lane shuffle. Occupancy on sm_121 is 3 blocks per SM by shared memory and 2 by registers
  (`__launch_bounds__(256, 2)`). The CPU model (`crates/model/src/families/hy_v4_flash/wave5_sim.rs`) matches an f64
  reference with max absolute error below 6e-6 for F1 ring wraps, `pos < 0`, sinks, and windows of 64, 512 and 2048.
- **Sparse flash v2** (`hy4_mla_sparse_flash_v2_kernel`): sparse flash on prefill chunks and on the decode split runs this kernel. It keeps the wave-4 contract and numerics and takes the wave-5 schedule: 36,544 B of static
  shared memory (27,840 B of tile and softmax state, plus 8,704 B that stages the selection), where wave 4 used 94,400 B of
  dynamic shared memory. Two blocks fit per SM instead of one. Q and O stay in registers. Each thread unpacks one 16-byte nibble
  chunk per tile, and the selection is staged once per block. The CPU model
  (`crates/model/src/families/hy_v4_flash/wave6_sim.rs`) matches an f64 reference with max absolute error at most 3.3e-4 (fp16 output; measured 3.244e-4 at 17 keys, 6.6e-5 at 512, 3.8e-5 at 2048, 4.0e-5 at 2176),
  with dominating, negligible and mixed sinks, `pos < 0` rows, and one or eight key splits.
- **BF16 GEMV** (`gb_cuda::bf16_linear::forward_gemv`): the Hy4 `m <= 8` bf16 linear (`k % 8 == 0`) takes the one-column vectorized warp GEMV `bf16_gemv_vec_k`, the shipped default; the CPU model in `crates/cuda/src/bf16_linear.rs` (`gemv_vec_*` tests) checks its bits against the reference.

## Engram LRU

- Row reads run on one persistent pool of 16 workers (`DEFAULT_ENGRAM_THREADS`) doing positional `pread` on one read-only handle per shard; `mmap` with `MADV_RANDOM` remains as the bit-exact reference transport.
- The row cache is a sharded LRU (`ENGRAM_CACHE_SHARDS = 16`) of whole rows (FP8 bytes plus bf16 scale), 512 MiB by default (`DEFAULT_ENGRAM_CACHE_MB`, clamped to 8192 MiB), inside a 2 GiB plane (`memory::ENGRAM_LRU_BYTES`; the plane is the budget plus 512 MiB slack when a larger budget is set). The plane comes out of the boot budget before admission.

## Not built, and open

- The vision tower, tensor parallelism and video.
- The artifact layout beyond its tensor names. `inventory::check_pack` binds a serving artifact's routed experts to one
  compressed linear per expert and projection (`model.layers.{L}.mlp.experts.{E}.{gate_proj,up_proj,down_proj}`, where
  `gate_proj` is output rows 0..1536 of the checkpoint's `gate_up_proj[e]` and `up_proj` rows 1536..3072);
  `crates/model/src/families/hy_v4_flash/roles.rs` says how each other tensor may be stored; `capability()` lists what is
  runnable. The Engram tables have no serving format yet.
- Differences between the reference implementation and the config that the forward work has to settle: `qk_norm` is true in the
  config and read by nothing in the reference; the reference declares the head tied to the embedding while the config says it is
  not and the checkpoint has both tensors; the reference takes the attention softmax in bf16; the reference does not load the
  drafter at all, so the drafter has no oracle from it.
