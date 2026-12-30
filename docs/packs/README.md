# Pack sheets

A **pack sheet** is the one-page, tester-facing description of a released runtime: what model it serves,
how big it is, which context window, slots and port it uses, which request switches it honours, and what
behaviour to expect. The [user guide](../USER_GUIDE.md) is the same for every pack; the sheet holds
everything that differs.

There is one sheet per model, named `docs/packs/<model>.md` after the `runtimes/<family>/<model>/`
folder. The
[README](../../README.md)'s released-packs table links to each sheet.

| Model | Prod tree | Sheet |
| --- | --- | --- |
| Qwen3.8-27B | `runtimes/qwen3.8/qwen3.8-27b/` | [qwen3.8-27b.md](qwen3.8-27b.md) |
| Qwen3.8-Flash-Next | `runtimes/qwen3.8/qwen3.8-flash-next/` | [qwen3.8-flash-next.md](qwen3.8-flash-next.md) |
| CYBER-FROST-3.8 | `runtimes/qwen3.8/cyber-frost-3.8/` | [cyber-frost-3.8.md](cyber-frost-3.8.md) |
| GLM-5.3-Flash (single node) | `runtimes/glm-5.3/glm-5.3-flash/` | [glm-5.3-flash.md](glm-5.3-flash.md) |
| GLM-5.3-Flash (two nodes) | `runtimes/glm-5.3/glm-5.3-flash-tp2/` | [glm-5.3-flash-tp2.md](glm-5.3-flash-tp2.md) |
| RED-SNOW-5.3-Flash (two nodes) | `runtimes/glm-5.3/red-snow-5.3-flash-tp2/` | [red-snow-5.3-flash-tp2.md](red-snow-5.3-flash-tp2.md) |
| Nemotron-3.5-Super-VL | `runtimes/nemotron-3.5/nemotron-3.5-super-vl/` | [nemotron-3.5-super-vl.md](nemotron-3.5-super-vl.md) |
| MiniCPM-V-4.7-35B-A3B | `runtimes/minicpm-v-4.7/minicpm-v-4.7-35b-a3b/` | [minicpm-v-4.7-35b-a3b.md](minicpm-v-4.7-35b-a3b.md) |
| Ling-3.1-Flash-1019 | `runtimes/ling-3.1/ling-3.1-flash-1019/` | [ling-3.1-flash-1019.md](ling-3.1-flash-1019.md) |
| DeepSeek-V4.1-Flash-1017 (single node) | `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1017/` | [deepseek-v4.1-flash-1017.md](deepseek-v4.1-flash-1017.md) |
| DeepSeek-V4.1-Flash-1017 (two nodes) | `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1017-tp2/` | [deepseek-v4.1-flash-1017-tp2.md](deepseek-v4.1-flash-1017-tp2.md) |
| Inkling-2-Mini | `runtimes/inkling-2/inkling-2-mini/` | [inkling-2-mini.md](inkling-2-mini.md) |
| Qwen4-35B-A3B | `runtimes/qwen4/qwen4-35b-a3b/` | [qwen4-35b-a3b.md](qwen4-35b-a3b.md) |
| DeepSeek-V4.1-Flash-1214 (single node) | `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1214/` | [deepseek-v4.1-flash-1214.md](deepseek-v4.1-flash-1214.md) |
| DeepSeek-V4.1-Flash-1214-Defused (single node) | `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1214-defused/` | [deepseek-v4.1-flash-1214-defused.md](deepseek-v4.1-flash-1214-defused.md) |
| DeepSeek-V4.1-Flash-1214 (two nodes) | `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1214-tp2/` | [deepseek-v4.1-flash-1214-tp2.md](deepseek-v4.1-flash-1214-tp2.md) |

New models in the build of `main` that [`updates/main.json`](../../updates/main.json) names, not yet in a release:

| Model | Sheet |
| --- | --- |
| NemoChonk-Nano-95B-A7B-Preview | [nemochonk-nano-95b-a7b.md](nemochonk-nano-95b-a7b.md) |
| NemoChonk-Flash-422B-A24B-Preview (two nodes) | [nemochonk-flash-422b-a24b.md](nemochonk-flash-422b-a24b.md) |
| LFM3-1.7B | [lfm3-1.7b.md](lfm3-1.7b.md) |
| LFM3-VL-2B | [lfm3-vl-2b.md](lfm3-vl-2b.md) |
| MiniCPM5-15B-A2.5B | [minicpm5-15b-a2.5b.md](minicpm5-15b-a2.5b.md) |

## Rules for a sheet

1. **A sheet describes a sealed version, never a plan.** It is added in the `model/<model>` pull request
   that brings that version in (`tools/check_model_branch.py` requires `docs/packs/<model>.md`), from the
   sealed files in that pull request. Do not describe a model that has no
   `runtimes/<family>/<model>/v<N>/` tree. One exception: a new model in a build of `main`
   (CONTRIBUTING section 11.3) gets a short sheet from the files inside its bundle, which names that build
   and says the model is in no release. The sheet is completed when a release seals the model.
2. **Every fact has a source.** Copy values from the release itself, not from memory: the sealed
   `profile.json` (window, slots, port, flags, capabilities, readiness timeout), `model.lock.json` (model
   repository, revision, file count, size, licence), the sealed `approval.json` (source commit, bundle
   hash), `releases/v<X.Y.Z>/manifest.json` (release tag), the release asset names
   (`<runtime-id>-v<N>-approval.json`, `<runtime-id>-v<N>-bundle.tar.gz`) and `KNOWN_ISSUES.md`
   (behaviour, limits, measurements). The sheet says which file each table
   comes from. Where the release does not state something, the sheet says "not stated", it does not guess.
3. **The release wins.** The sealed files and the bundle's own documents are authoritative. If a sheet and
   the release disagree, the release is right and the sheet is a bug to fix with a new DOCS pull request.
4. **No measured number without its context.** A speed or memory figure names the hardware, the release it
   was measured on and where it is recorded. Do not carry a figure from one version to another.
5. **One version history.** A new promoted version updates the sheet's version row and any value that
   changed, in that version's `model/<model>` pull request; the old version stays listed with its
   differences until it is withdrawn (`docs/PROMOTION.md`).
6. **No internal project names, personal email addresses, credentials or quantization-method internals.**
   These rules are in [CONTRIBUTING](../../CONTRIBUTING.md) section 1.

## Adding a sheet

1. Copy [`TEMPLATE.md`](TEMPLATE.md) to `docs/packs/<model>.md`.
2. Fill every section from the sealed files, as rule 2 says; delete none (write "not stated" instead).
3. Add its row to the table above and to the README's released-packs table, and update the README's
   "Run" command variables if the quick start changes.
4. Commit it in the `model/<model>` pull request (CONTRIBUTING section 3). A later correction to a
   sheet is a `DOCS:` pull request on an `engine/<topic>` branch; its description names the release tag
   and the head commit the sheet was checked against.
