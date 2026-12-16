# gb-sage: the advanced quantization module

`rexl3-quant` (the `gb-quant` crate) turns a model into an EXL3 pack by itself. `rexl3-sage` (this crate) is the optional layer for users who want more control over the result: fit a pack to a hardware byte target, choose per component and per expert, see how well the calibration covered each expert, gate a pack on measured quality, and audit a finished pack against its recipe.

It is a separate program. Nothing in the core quantizer or the serving engine depends on it.

This file is the module's design. The module is being filled in; the table in "What is here today" says what exists.

## 1. The boundary

```
            the engine                     gb-quant (core quantizer)
   capability description (JSON)      source reading, capture format,
               |                      per-tensor encoding, pack parts
               v                                   ^
        +----------------------------------------------------+
        |                    gb-sage                         |
        |  units -> allocation -> recipe -> encode ->        |
        |  assemble -> audit                                  |
        +----------------------------------------------------+
```

- **Direction.** `gb-sage` depends on `gb-quant`'s public API and reads a capability description. `gb-quant`, `gb-exl3` and the engine crates have no dependency on `gb-sage`, and must not gain one.
- **The engine is not linked.** The module learns what a family can serve from a JSON capability description (`capability.rs`): the widths each role's kernels decode, whether a role may stay in its stored precision and how fast it runs, whether the family is served at all, its calibration route, and the format's dimension rule. The engine prints this for a family (`rexl3-serve --capabilities`, schema `rexl3.capabilities.v1`). A family the engine does not serve yet has a stand-in description marked `servable: false`, kept beside the module; the module offers no widths for it. Each description is checked on read, including the `sha256` identity, which is recomputed.
- **Optional.** The crate is a workspace member with its own binary. `rexl3-serve` and `rexl3-quant` are built from the same sources whether this crate is present or not, and `cargo build -p gb-server` or `-p gb-quant` does not compile it.
- **Same pack format.** A pack made through this module is an ordinary EXL3 pack with the core quantizer's suffix. The engine cannot tell which program made it, and needs no change to serve it.

## 2. The interfaces

A conversion is assembled from five interfaces (`boundary.rs`). Each stage reaches the next only through them, so one can be replaced or tested with a stand-in without touching the others.

| Interface | It answers | Plain implementation | Advanced implementations (this module) |
|---|---|---|---|
| `CaptureSource` | What did each input look like on the calibration set, and how much calibration did each expert see | A capture folder written by `rexl3-quant capture` | Sharded and resumable capture over several devices and nodes |
| `AllocationPolicy` | What is each linear stored as, within the target's menu and byte budget | `policy::Uniform`: one width, the largest that fits | Allocation to a hardware byte target, per component and per expert, driven by measurements |
| `EncodeBackend` | Turn one linear and its statistic into stored parts | `gb-quant`'s device core | The same core with the module's optional refinement stages around it |
| `PackAssembler` | Put the parts where the engine reads them | `gb-quant`'s pack writer | Model-level assembly with an index and a manifest |
| `Audit` | Is the pack what the recipe said, and may it be released | Recipe-against-pack comparison | Quality gates against the reference model, and a full pack audit |

Around them:
- `units.rs`: a model as three kinds of unit (a group of linears sharing an input, a gated MLP, a routed MLP with one gated MLP per expert). A model adapter lists a model's units and supplies their inputs; it holds no quantization code.
- `recipe.rs`: the plan an allocation produces. It has a stable text form, so its SHA-256 identifies it, and `validate` checks it against the model's units and the target family before anything is encoded.
- `pipeline.rs`: the stages in order. The order of work and every recorded value depend only on the inputs.

The interfaces are defined here for now. As the core quantizer grows the same seams (the Hy4 flash layer conversion proposed for it has an encoder and a statistics-source interface), the shared ones move into `gb-quant` and this crate implements them; the dependency direction does not change.

## 3. Using it

```sh
# what a family can serve, and a model's units, are JSON files
rexl3-sage plan  --units units.json --capabilities family.json --budget-bytes 72000000000 --out recipe.json
rexl3-sage check --units units.json --capabilities family.json --recipe recipe.json
```

- A user who wants the plain path runs `rexl3-quant` and never needs this program.
- A user who wants the advanced path runs `rexl3-sage`. Its commands take the same source folders and capture folders as `rexl3-quant`, and add `--policy <name>` to choose an allocation policy and, later, switches for each optional stage. Every optional stage is off unless asked for, and each one that ran is named in the pack's manifest with its settings and seed.
- A recipe written by hand or by another tool is accepted through `check` and then used as is: the module does not require its own allocation.

## 4. Where the module's features come from

The features are those of SAGE-EXL3, a Python toolkit by vcruz305 (MIT) that produced the large packs REXL3 ships. They are rebuilt here in Rust as parts of this module. What each part does is listed below; how the techniques work is not described in this file or in any public text.

| SAGE-EXL3 capability | Module here | Interface |
|---|---|---|
| Source census from headers; a source-to-pack map per model | `units` plus a model adapter per family | (input to all) |
| Streamed capture, one module at a time, over several devices; row-sharded and resumable | `capture` | `CaptureSource` |
| Expert coverage accounting | `coverage` | `CaptureSource::coverage` |
| Hardware capacity planning: weight ceiling, cache budget, per-node targets | `target` | (input to `AllocationPolicy`) |
| Allocation to a byte target from measured sensitivity, per component and per expert | `policy` | `AllocationPolicy` |
| Measured recipes and their import | `recipe` | `AllocationPolicy` |
| Encoding with REXL3's own encoder | none: it is `gb-quant` | `EncodeBackend` |
| Optional refinement stages after encoding | `refine` | `EncodeBackend` (wrapping the core) |
| Pack compilation, assembly and manifest | `assemble` | `PackAssembler` |
| Quality gates against a reference model | `gate` | `Audit` |
| Pack audit | `audit` | `Audit` |
| Readiness and preflight checks before a long run | `preflight` | (before `pipeline::run`) |

**Not carried over, and why:**

| In SAGE-EXL3 | Why not |
|---|---|
| The bundled ExLlamaV3 conversion code and kernels (`third_party/exllamav3-*`) and the bridge to them | Third-party code. REXL3 uses its own encoder, and ExLlamaV3 only unmodified as a comparison |
| The teacher's measurement procedure that derives from an ExLlamaV3 script | Third-party derived. It is re-expressed from the idea, not ported |
| Hooks and patches for other serving engines (vLLM, SGLang), and the oracle built on them | Third-party interfaces. REXL3's reference is the model's own published implementation run as an oracle |
| The GGUF output backend and GGUF source reader | Another format; outside REXL3 |
| Readers for other vendors' quantized source formats | Added only when a model REXL3 serves ships in one |
| Model code copied from model authors (for example a model's own modelling file) | Third-party code. A model adapter here is written against the reference and holds no copied code |
| The built-in calibration corpora | Text whose redistribution rights are not established. The module takes a calibration set as an input and records its hash |
| The PyTorch forward adapters as code | The forward pass of a family is written once in Rust and shared with the core quantizer's capture |

**Attribution.** Each file ported from vcruz305's own code keeps the SAGE-EXL3 MIT notice in its header, and the port is recorded in `THIRD_PARTY_NOTICES.md` and `docs/UPSTREAMS.md` in the change that adds it. `sage_recipe.rs` reads and writes the toolkit's recipe file layout (no code); `gb-quant`'s `advanced/eval.rs` re-expresses the toolkit's evaluation metrics. Both are recorded in `THIRD_PARTY_NOTICES.md`.

## 5. Order of work

Hy4 flash (`tencent/Hy4-flash`) is the first model through the module, so each step is the smallest that the Hy4 flash conversion needs next.

| # | Step | Needs | Done means |
|---|---|---|---|
| 1 | Skeleton: units, capability description, recipe, the five interfaces, the pipeline, the uniform policy, `plan` and `check` | nothing | **Done** (this change) |
| 2 | Hy4 flash model adapter: the unit list generated from the model's config, and its capability description | `gb-quant`'s Hy4 flash inventory | The unit list names every quantized linear of the checkpoint; `plan` gives a recipe for a byte budget |
| 3 | `CaptureSource` over a capture folder, with coverage; adapters between this crate's interfaces and `gb-quant`'s | `gb-quant`'s capture folder format | One Hy4 flash MoE layer converts through `pipeline::run` with the core encoder on a GB10 |
| 4 | `PackAssembler` at model level: index, manifest, every file's hash; `Audit` of pack against recipe | step 3 | A whole-model pack the engine's scanner reads; the audit passes on it and fails on a pack with one group replaced |
| 5 | Capacity planning (`target`) and the measured allocation policies | a served readout for the family (to measure with) | At equal bytes, a table of the uniform recipe against each policy, scored through the engine |
| 6 | Sharded, resumable capture over two nodes | step 3 | The merged statistics equal a single-node capture bit for bit |
| 7 | Quality gates (`gate`) and the full pack audit | step 5 | A gate report per pack; a failing gate stops a release |
| 8 | Optional refinement stages (`refine`) | step 7 (each must show its gain at equal bytes) | Each stage is off by default, named in the manifest when on |
| 9 | Preflight and readiness checks | steps 3 to 6 | A long run that would fail for a known reason is refused before it starts |

## 6. Rules for code in this crate

- Library code returns typed errors and refuses by name; no silent fallback.
- No `unsafe` in the crate today. Where it becomes necessary (mapped files, direct I/O) it sits behind a small safe API with tests.
- Anything that reaches a file is ordered and seeded: sorted maps, the seed recorded beside the result, and a test that two runs agree.
- Sizes and offsets use checked 64-bit arithmetic.
- A feature that changes what is stored is off by default, has a name on the command line, and appears in the pack's manifest.
- Public text (this file, command help, pack manifests, change notes) says what a feature does for the user. It does not describe the techniques.

## 7. What is here today

| Part | State |
|---|---|
| `units`, `capability`, `recipe`, `boundary`, `pipeline` | Implemented, with tests |
| Capability contract against the engine's export (`tests/capability_contract.rs`): servable, tiers, capture route, schema, `sha256` | Implemented, with tests |
| Drafter acceptance in the plan table (`plan_table::load_quality` on a `drafter` eval) | Implemented, with tests |
| `policy::Uniform` | Implemented, with tests |
| `rexl3-sage info`, `plan`, `check` | Implemented, with tests |
| Hy4 flash model adapter (`hy4_flash`: units, stored tensors, capability description) | Implemented, with tests |
| Measured allocation (`frontier`), pricing at the serving operating point with companion fit (`pricing`), the plan table (`plan_table`): `rexl3-sage allocate` | Implemented, with tests |
| Recipe files in the toolkit's YAML layout (`sage_recipe`): `rexl3-sage recipe import, export, check` | Implemented, with tests |
| Preset tables from receipts (`presets`): `rexl3-sage presets regenerate` | Implemented, with tests |
| Optional encode stages (`refine`, feature `stages`) | Two stages behind the feature: `refine --stage down-correction\|head-refit` runs one over a flash record with the grid (CPU) encoder; the GB10 core encoder is not wired to them |
| Everything else in section 4 | Not started |

Nothing here has run on a GPU, and no pack has been made through this module yet.
