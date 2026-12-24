# REXL3 v0.1.6 release notes

<!-- Template for tools/assemble_release_notes.py (docs/RELEASING.md). The placeholders are filled
     from changes/unreleased/<slug>.md fragments and releases/v<X.Y.Z>/manifest.json; a fragment uses
     only the headings it needs. Supported models, Assets and Provenance are generated from the
     manifest. -->

## Highlights

- **Three new DeepSeek-V4.1-Flash-1214 runtimes on canonical engine `0.1.6-9e66862c`:** Ships single-node 262K `1.55 bpw` (`deepseek-v4.1-flash-1214`, `34.68 tok/s` decode), single-node 262K `1.55 bpw` defused (`deepseek-v4.1-flash-1214-defused`, `35.34 tok/s` decode, fresh Q200 `91.5%` / BFCL `65.0%`), and two-node 1M `2.84 bpw` TP2 (`deepseek-v4.1-flash-1214-tp2`, `43.75 tok/s` decode, `2,681 tok/s` 50% / `2,339 tok/s` 100% 1M prefill).
- **+41% faster DeepSeek-V4.1 TP2 decode with 68/68 exactness:** Sharded NextN drafting, attention QKV/o-projection, shared expert, MoE, and LM head across two GB10 ranks with row-count-invariant `f16` partial exchange across `rows = 1..=16` (`drafted_cold == drafted_cached == serial_cached` verified at full 1M context) and 32 GiB disk-backed prefix snapshots.
- **Lean 8-asset public release:** All 16 GB10 runtimes (13 carried forward from `v0.1.5` plus 3 new `DeepSeek-V4.1-Flash-1214` runtimes) pack into one deterministic `rexl3-runtimes-v0.1.6.tar.gz` archive alongside the `0.1.6-9e66862c` and carried `0.1.5-5b710c61` engine binaries, corresponding source archives, and `rexl3-install.sh`.

## Supported models

| Model | Architecture | Pack | Context | Speculative decoding | Prefix cache | Vision | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| glm-5.3/glm-5.3-flash | Glm5NextForConditionalGeneration | EXL3 2.25 bpw; opt-in glm53-flash-2.48-dflash-single: EXL3 2.48 bpw + DFlash2 draft | 262,144 (single-node) | MTP (auto); DFlash2 draft in glm53-flash-2.48-dflash-single | on | on (image) | not a release asset; see Assets and checksums |
| glm-5.3/glm-5.3-flash-tp2 | Glm5NextForConditionalGeneration | EXL3 2.25 bpw | 1,048,576 (two-node) | MTP (auto) | on | on (image) | not a release asset; see Assets and checksums |
| nemotron-3.5/nemotron-3.5-super-vl | NemotronH_Omni_Reasoning_V3 | EXL3 3.85 bpw | 1,048,576 (single-node) | MTP (auto) | on | on (image) | not a release asset; see Assets and checksums |
| ling-3.1/ling-3.1-flash-1019 | BailingMoeV3ForCausalLM | EXL3 1.51 bpw | 262,144 (single-node) | MTP (mtp) | on (disk-backed) | off (declared: text-only model) | not a release asset; see Assets and checksums |
| qwen3.8/cyber-frost-3.8 | Qwen4ExpForConditionalGeneration | EXL3 3.35 bpw (+ DFlash2 4.00 bpw draft, opt-in profile) | 262,144 (single-node) | MTP (mtp); DFlash2 draft in cyberfrost-3.8-dflash-single-262k | on | off (declared: vision tower not built) | not a release asset; see Assets and checksums |
| inkling-2/inkling-2-mini | Inkling2LoopForConditionalGeneration | EXL3 4.23 bpw | 262,144 (single-node) | in-pack draft (auto) | on | on (image) | not a release asset; see Assets and checksums |
| qwen4/qwen4-35b-a3b | Qwen4MoeForConditionalGeneration | EXL3 5.89 bpw (+ DFlash2 4.00 bpw draft, qwen4-35b-a3b-single-262k) | 262,144 (single-node) | MTP (mtp, default); DFlash2 draft in qwen4-35b-a3b-single-262k | on | off (declared: vision tower not built) | not a release asset; see Assets and checksums |
| qwen3.8/qwen3.8-flash-next | Qwen4ExpForConditionalGeneration | EXL3 3.67 bpw (+ DFlash2 4.00 bpw draft, default) | 262,144 (single-node) | DFlash2 draft (auto, default); MTP in qwen38-flash-next-single-262k-mtp | on | off (declared: vision tower not built) | not a release asset; see Assets and checksums |
| minicpm-v-4.7/minicpm-v-4.7-35b-a3b | MiniCPMV4_7ForConditionalGeneration | EXL3 6.08 bpw + DSpark 6.00 bpw | 262,144 (single-node) | DSpark draft (auto) | on | on (image) | not a release asset; see Assets and checksums |
| qwen3.8/qwen3.8-27b | Qwen3_5ForConditionalGeneration | EXL3 4.00 bpw + DFlash2 4.00 bpw | 262,144 (single-node) | DFlash2 draft (auto) | on | on (image) | not a release asset; see Assets and checksums |
| deepseek-v4.1/deepseek-v4.1-flash-1017 | DeepseekV41ForCausalLM | EXL3 1.55 bpw | 262,144 (single-node, dsv41-single-262k) | MTP (auto) | on | off (declared in the recipe; see Known issues) | not a release asset; see Assets and checksums |
| deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 | DeepseekV41ForCausalLM | EXL3 1.55 bpw | 1,048,576 (two-node, dsv41-tp2-1m) | MTP (auto) | on | off (declared in the recipe; see Known issues) | not a release asset; see Assets and checksums |
| glm-5.3/red-snow-5.3-flash-tp2 | Glm5NextForConditionalGeneration | EXL3 4.91 bpw | 524,288 (two-node) | MTP (auto) | on (pool-page) | on (image) | not a release asset; see Assets and checksums |
| deepseek-v4.1/deepseek-v4.1-flash-1214 | DeepseekV41ForCausalLM | EXL3 1.55 bpw | 262,144 (single-node, dsv41-1214-single-262k) | MTP (auto) | on (disk-backed) | off (declared in the recipe; see Known issues) | not a release asset; see Assets and checksums |
| deepseek-v4.1/deepseek-v4.1-flash-1214-defused | DeepseekV41ForCausalLM | EXL3 1.55 bpw | 262,144 (single-node, dsv41-1214-defused-single-262k) | MTP (auto) | on (disk-backed) | off (declared in the recipe; see Known issues) | not a release asset; see Assets and checksums |
| deepseek-v4.1/deepseek-v4.1-flash-1214-tp2 | DeepseekV41ForCausalLM | EXL3 2.84 bpw | 1,048,576 (two-node, dsv41-1214-2.84-tp2-1m) | MTP (auto) | on (disk-backed) | off (declared in the recipe; see Known issues) | not a release asset; see Assets and checksums |

## New features and improvements

- **DeepSeek-V4.1-Flash-1214 runtimes (three new packs):** Added single-node 262K `1.55 bpw` (`deepseek-v4.1-flash-1214`), single-node 262K `1.55 bpw` defused (`deepseek-v4.1-flash-1214-defused`), and two-node 1M `2.84 bpw` TP2 (`deepseek-v4.1-flash-1214-tp2`) on canonical engine build `0.1.6-9e66862c`.
- **Sharded DeepSeek-V4.1 TP2 decode (+41% decode speed) and disk-backed prefix cache:** Sharded NextN drafting, QKV/o-projection, shared expert, MoE, and LM head across two GB10 ranks with row-count-invariant `f16` partial exchange across `rows = 1..=16`, lifting two-node `2.84 bpw` decode to `43.75 tok/s` (`2,681 tok/s` 50% / `2,339 tok/s` 100% 1M prefill) with `68/68` exactness (including 1M full-window `drafted_cold == drafted_cached == serial_cached`) and 32 GiB disk-backed prefix snapshots.
- **DeepSeek-V4.1 BF16 head, Flash-Next MTP, LFM3, and NemoChonk engine updates:** Included full 40-character engine commit stamps, BF16 head dispatch, Flash-Next in-chunk prefix snapshots and MTP restore fixes, and NemoChonk/LFM3 engine support.

- The `local-validation` check now requires the other maintainer's approval on every release and model pull request, and
  a review no longer turns it red on a pull request from a fork (#258).

- The intake check's limit on open pull requests per outside author is now 5; it was 3 (#244). Trusted testers with
  the contributor role stay exempt from it.

- The update check now holds a release pull request while a quality run of a merged change is still open.
  `updates/main.json` lists those runs, and a listed run can only be replaced by its report
  (#259).

- Added `tools/swarm_decision/`, a standard-library Python harness for Nemotron 3.5 Decision 8B on REXL3's
  `POST /v1/decisions`: 25 fixed routing, output-judging and guardrail cases, a golden generator that records the
  reference server's answers, a parity check that replays them against REXL3 and reports probability delta, argmax
  match and p50/p95 latency (near-tie argmax flips whose live selected label sits within 0.02 of the reference
  top label are reported separately and do not fail the gate), a decision regression gate with a 16-row
  AGPL-3.0-only synthetic router prompt fixture written for REXL3, and a small decision-routed swarm
  orchestrator. The 16-row fixture is a wiring and
  label smoke test, not evidence of router quality; with 16 rows the `0.90` and `0.95` agreement defaults allow
  one flip and zero flips. This is the tools half of the Nemotron 3.5 Decision series tracked in #239. The engine
  work it calls is #243 (part (a), shared decision-read) plus the upcoming part (b) `nemotron_decision` family
  and `/v1/decisions` endpoint pull request. Engine source and tools stay in separate pull requests.

- Pull requests to main now get a `tested-engine` check: engine code that merges must be exactly the code the GB10 gates
  were run on. It does nothing until main carries its first build record, `updates/main.json` (#255).

- Once tested updates are on, an outside contributor's engine pull request can merge here as their own: it needs the
  record of its tested build and a maintainer's approval of that exact commit. Until then it is imported as before. (#256)

- The contributing guide now describes how tested fixes and new models will reach users from main between releases. It
  takes effect with the first tested build (#257).

## Bug fixes

- `verify` and `model-completeness` now run on pull requests from forks. The pinned checkout action refuses a fork's
  head in a `pull_request_target` workflow unless the workflow opts in, so both required checks failed at checkout on
  every outside pull request. They opt in on the candidate checkout only, where the head is read as data and never run.
- `community-intake-labels` now applies labels when the intake check fails, and a failed `verify` prints its error
  line. Both steps captured the exit status after a failing command, which the step shell never reached.

- Two release-tooling tests that check the release-notes fragment parser no longer fail once a release cut has
  emptied `changes/unreleased/`. Each now parses a pinned copy of the fragment it checked before, so `verify` on pull
  requests to `main` passes again after a release.

## Breaking changes and upgrade notes

None.

## Known issues

None.

## Assets and checksums

- `rexl3-cluster-0.1.6-9e66862c-linux-aarch64-sm121` sha256 `da9660f685a24a830979328430018d7d1f762d2513798f359900b1a5426eca0a`
- `rexl3-install.sh` sha256 `5191e99989ca71892bb40fc88250dedb0c0280af679986acce8f9c37d3be0386`
- `rexl3-serve-0.1.6-9e66862c-linux-aarch64-sm121` sha256 `eb410d0f61911b25f48a6078076c3e32673ea31fd280816f50a18f8c19b263d1`
- `rexl3-engine-source-0.1.5-5b710c61.tar.gz` sha256 `78e81b2165ef59b038e0505b099d177b422b8a57f7232ea6b4d9c2ab50f1d56f` (14460183 bytes): engine corresponding source, published once for every model whose sealed approval names this digest
- `rexl3-engine-source-0.1.6-9e66862c.tar.gz` sha256 `16c677b6bdb6ad73e87e4e7cc45663be580bc5c81831e8e1c5a1d3abf4e4fa83` (15116444 bytes): engine corresponding source, published once for every model whose sealed approval names this digest
- `rexl3-runtimes-v0.1.6.tar.gz` sha256 `1b162b86c00895accc368845e9ab503b02d5b0f1309f3424d10140f1c7c84feb` (9913339 bytes): every model's sealed approval, runtime bundle and wrapper corresponding source, published as one release asset
- glm-5.3/glm-5.3-flash v5: approval sha256 `98c771333c43faa16584617be1fe6a8eb14fb9bd3d8369224d40ade492fd710c`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `glm53-flash-sage-2.25-v5-evidence.tar.gz` sha256 `d35c9a4d7d1b0642cd842be8c0c1311e35d09611147f4236b0efcfa864d3185a` (4319563 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- glm-5.3/glm-5.3-flash-tp2 v4: approval sha256 `b6f2d934d55f2babd76ad674d9b8508e5dd4e01a0144074fa035860bd63ad449`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `glm53-flash-tp2-sage-2.25-v4-evidence.tar.gz` sha256 `6fbb2d1ccf45a465c092a5e37a7cd0d1e7bd03a9f952b8779e788fff990cf2ed` (3973748 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- nemotron-3.5/nemotron-3.5-super-vl v5: approval sha256 `b013f55682db3d4219eb54462714c0bcd7336d0025b7dca3fc6acaeac4d57790`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `nemotron35-super-vl-sage-3.85-v5-evidence.tar.gz` sha256 `a4d15334f2bcec728d8f6495996730e24e4ce9645c327324f328bc59282a193b` (3657078 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- ling-3.1/ling-3.1-flash-1019 v4: approval sha256 `08781ab4f67ae2952e4424ec52add30433de446f4c5a0b514578d4a695186624`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `ling31-flash-1019-sage-1.51-v4-evidence.tar.gz` sha256 `4bf916717f17d477b1129318a15de484d71157c9da93e3b4a01c52567706c515` (2114807 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- qwen3.8/cyber-frost-3.8 v3: approval sha256 `7c0e148c4d5c2cb97afa0257a2698d10e12e2715b215d573a94d2cc62c28a222`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `cyberfrost-3.8-sage-rexl3-3.35-v3-evidence.tar.gz` sha256 `3213770fe1a41941a1ce67d7743587c1f8479af7a934ec3354f630c303907627` (4741412 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- inkling-2/inkling-2-mini v2: approval sha256 `185d75df717554175fab1dc12f7633dfdc625a3dba06dd6da7e00bc6da91bc28`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `inkling2-mini-sage-4.23-v2-evidence.tar.gz` sha256 `605b065e90a3150ad3f9c77ad445f4cbab14ada0ee7576b53b9d3d0b8be1a572` (2042125 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- qwen4/qwen4-35b-a3b v2: approval sha256 `855e9f0fa210ab04deca1851c4c0dcf8184290a311194396570dd40c2c408a59`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `qwen4-35b-a3b-sage-rexl3-5.89-v2-evidence.tar.gz` sha256 `26b2b7f76d7cb6ca93e9aa22130dbd623c9824d437f7b46e157c9d9ee24073ee` (3986649 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- qwen3.8/qwen3.8-flash-next v6: approval sha256 `bbe8b0f236457ec86a494437144dc26a901178634f242c9909bd335b1388fb64`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `qwen38-flash-next-sage-rexl3-3.67-v6-evidence.tar.gz` sha256 `a1016270844209e7075b3394e21e3a03597ed06a91e82adfee5ecf59708369cf` (4129414 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- minicpm-v-4.7/minicpm-v-4.7-35b-a3b v4: approval sha256 `e19f62482a3d4d3dbe37e90bb6ae455685f18cb5b92d0cb6907b6166ce95cf2c`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `minicpmv47-35b-a3b-rexl3-sage-6.08-v4-evidence.tar.gz` sha256 `d6baa075ae7974e15cf00cd832a80d36824f54f533e26bc1aac91641b60bc11f` (2079145 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- qwen3.8/qwen3.8-27b v7: approval sha256 `ba6708db9bec522590079b6504acb15a6aa04d4e8af46779307c51238c0d77e1`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `qwen38-27b-dflash2-exl3-4.00-v7-evidence.tar.gz` sha256 `fa185a06c749a5d285970372a993cdfe1a78f492b3de40d2d68fd8fd664c8bfb` (2170862 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- deepseek-v4.1/deepseek-v4.1-flash-1017 v4: approval sha256 `c3a21d48a8cc713b56d1307f9e0c38ce3ff0707039f6527ab2719e34e8d62145`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `dsv41-flash-1017-sage-1.55-v4-evidence.tar.gz` sha256 `dc2091d39549f45ff25016c5441ebcb944e789bc879bc28e0064ef067fa8dbdc` (1893620 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 v4: approval sha256 `e381f76f05a85a1f9200ee5fc4df58049eca2089ea8faefcf6100acd41c9210c`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `dsv41-flash-1017-sage-rexl3-1.55-v4-evidence.tar.gz` sha256 `07e600c528ff244a93d083b500b9317b68d31e0c986202ee7e072b689d0cc1da` (3481401 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- glm-5.3/red-snow-5.3-flash-tp2 v4: approval sha256 `c82922b4330ab90bed904fb0b0802497d73dae4b39e5411e31fbf10d729a0f8e`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `redsnow-5.3-flash-tp2-sage-4.91-v4-evidence.tar.gz` sha256 `c128ebe4ccb6e179a1175d4dfec3e468ca2a9321f067c8ef423e290bb9017be0` (2788456 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- deepseek-v4.1/deepseek-v4.1-flash-1214 v1: approval sha256 `c41a455c749de8243f61497e324901f70dec36a4c8f4cd9438ad06daf3a0fd0f`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `dsv41-flash-1214-sage-1.55-v1-evidence.tar.gz` sha256 `9fd4754299939c648b1809786fa7a4ba0d67afbfb5bee13832f0ee5b488cb311` (1022996 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.6-9e66862c`
- deepseek-v4.1/deepseek-v4.1-flash-1214-defused v1: approval sha256 `12491ea3a3790ff6f2d15dc08e59c24ce54f3699995de9ea9399b67542cee2ec`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `dsv41-flash-1214-defused-sage-1.55-v1-evidence.tar.gz` sha256 `6db692ccefaa0424772fcb07249b0ef27cb01ed145092d21968058058b6122b2` (1026252 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.6-9e66862c`
- deepseek-v4.1/deepseek-v4.1-flash-1214-tp2 v1: approval sha256 `d5d53ea5980df28b7cd9940c7dd50522eff1014f01254d565ed2b8180d499b96`, inside `rexl3-runtimes-v0.1.6.tar.gz`; qualification evidence `dsv41-flash-1214-sage-2.84-v1-evidence.tar.gz` sha256 `a25eda14b29f7080e8a46b27075975c7fc02357159118b05c7da59c94887a697` (1360409 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.6-9e66862c`
- The qualification evidence archives are not published with this release and cannot be downloaded from it. Each one is verified against its sealed approval when the release is cut, stays on the private development release and is available to the maintainers. The sealed approval records its name, sha256, size and file inventory.

## Provenance

- Engine dev commit `9e66862c5ddf02b030aecd1689170deab5e04c56` tree `407a0296d4d4ca623ee5201e84bc8bd198ece39b`; dev engine release tag `engine-v0.1.6-9e66862c`.
- Models sealed from the engine dev commit `9e66862c5ddf02b030aecd1689170deab5e04c56`: deepseek-v4.1/deepseek-v4.1-flash-1214 v1, deepseek-v4.1/deepseek-v4.1-flash-1214-defused v1, deepseek-v4.1/deepseek-v4.1-flash-1214-tp2 v1.
- glm-5.3/glm-5.3-flash v5 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
- glm-5.3/glm-5.3-flash-tp2 v4 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
- nemotron-3.5/nemotron-3.5-super-vl v5 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
- ling-3.1/ling-3.1-flash-1019 v4 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
- qwen3.8/cyber-frost-3.8 v3 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
- inkling-2/inkling-2-mini v2 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
- qwen4/qwen4-35b-a3b v2 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
- qwen3.8/qwen3.8-flash-next v6 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
- minicpm-v-4.7/minicpm-v-4.7-35b-a3b v4 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
- qwen3.8/qwen3.8-27b v7 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
- deepseek-v4.1/deepseek-v4.1-flash-1017 v4 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
- deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 v4 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
- glm-5.3/red-snow-5.3-flash-tp2 v4 carries forward its previously sealed approval at commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` (engine release `engine-v0.1.5-5b710c61`).
