# REXL3 v0.1.5 release notes

<!-- Template for tools/assemble_release_notes.py (docs/RELEASING.md). The placeholders are filled
     from changes/unreleased/<slug>.md fragments and releases/v<X.Y.Z>/manifest.json; a fragment uses
     only the headings it needs. Supported models, Assets and Provenance are generated from the
     manifest. -->

## Highlights

- **Unified 5-asset public release:** All 13 GB10 model runtimes ship inside one deterministic `rexl3-runtimes-v0.1.5.tar.gz` archive alongside `rexl3-serve`, `rexl3-cluster`, `rexl3-engine-source`, and `rexl3-install.sh`, collapsing the public release asset list from 40+ files to 5 shared assets (#224).
- **DeepSeek-V4.1 quality and kernel fixes (`1.55bpw` single-node 262K and two-node 1M):** Fixed MLA prefill chunk-invariance, Engram hash handling, and CUDA graph decode paths — verified at 100% GSM8K (80/80), 100% HumanEval (40/40), 100% Hard Reasoning (20/20), 92.5% IFEval (37/40), and 55% BFCL hard20 on both single-node 262K and two-node 1M topologies.
- **Full 13-runtime single-engine `0.1.5` (`5b710c61`) freeze:** All 13 GB10 runtimes (Qwen3.8, Qwen4, GLM-5.3, RedSnow-5.3, DeepSeek-V4.1, Ling-3.1, Nemotron-3.5, MiniCPM-V-4.7, CyberFrost-3.8, Inkling-2-Mini) verified on one canonical engine build.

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

## New features and improvements

- Pull requests that change the engine source are built and CPU-tested on a GitHub-hosted runner (`community-cpu`):
  `cargo fmt`, `clippy` and the CPU workspace tests, with no secrets and a read-only token. The toolchain, build
  settings and every existing test and fixture come from the protected base, so a pull request cannot replace the
  tests and fixtures it is judged by. Its code is tested merged into the current base.
- Tests that assert a wall-clock bound, or read a binary fixture the public tree leaves out, are skipped in that check
  (`tools/community_cpu_skips.txt`); they still run with every other engine test on maintainer hardware. The two
  absent fixtures the source includes at compile time get empty stand-ins so the code builds
  (`tools/community_cpu_absent_fixtures.txt`). Clippy findings are reported as warnings; the lint step fails only when
  the code does not compile.

- Pull requests from outside contributors get an intake check (`community-intake`): title, branch, template, a linked
  issue for large changes, maintainer-only paths, the no-ported-code attestation, licence headers and third-party
  notices, no edits to existing tests or fixtures, and an optional GPU receipt bound to the head commit. Size and
  scope labels are applied, and changes to build scripts, procedural macros or dependencies are flagged for a
  maintainer to read first. It runs from the protected base and never runs the pull request's code. The contributor
  licence agreement is not part of it: the CLA bot reports it as its own check (`license/cla`), which updates when
  the contributor signs.
- A separate check, `community-import-only`, fails by design on any outside pull request that changes engine source:
  engine source from outside is imported into the development repository and closed here as imported, never merged
  here. Maintainers' engine source updates and outside docs or tools changes pass it.
- The intake check enforces the limit of 3 open pull requests per outside author. Trusted testers hold the contributor
  role: they are outside collaborators on this repository with the Triage role (GitHub reports them as `COLLABORATOR`).
  They are exempt from that limit and from the linked issue rule for large changes. Every other repository rule still
  applies to them, including the CLA (`license/cla`), the intake and static checks, import-only for engine source
  and maintainer review.

- The runtime tree verifier has an explicit rule for the new top-level `experimental/` folder, where unsealed community
  recipes will live: it is never verified or released, it must be a real folder, and `runtimes/experimental` is
  refused so experimental recipes cannot sit among sealed trees. New tests prove that a sealed-tree violation beside an
  `experimental/` folder is still caught.

- Pull requests to `main` now also need `community-import-only` and `license/cla` to pass. The committed copy of the
  `main-guard` ruleset lists them beside `verify`, `pr-rules`, `model-completeness` and `local-validation`. Outside
  engine source changes are therefore imported into the development repository rather than merged here, and no
  pull request merges before its author has signed the contributor licence agreement.

- Accepted optional `choice_closure_sha256` and bound same-build `topology_carried_from` harness-gate provenance (`capability`, `doctor`, `lifecycle`) in `tools/release_evidence.py`, pinned end-to-end against the trusted approval registry while keeping `v0.1.0`–`v0.1.4` verification unchanged (#225).

- Added optional `runtime_assets` manifest support (`rexl3-runtimes-v<X.Y.Z>.tar.gz`) to collapse public GitHub Releases to 5 shared assets regardless of model count, verifying outer and every inner sealed member on publish and attestation while keeping `v0.1.0`–`v0.1.4` verification unchanged (#224).

## Bug fixes

- The `community-intake` licence-header check no longer fails a pull request because one of its files is too large
  for GitHub to return as a diff. Such a file now gets a FLAG for a maintainer to read for licence headers and
  third-party material. A readable file with a licence that is not accepted still fails, and so does a file list
  entry the API returns in an unexpected shape.

- Supported optional `additional_identity_receipts` on same-build multi-epoch qualification receipts in `tools/release_evidence.py`, requiring strict non-path identity equality and identical `path_normalised_profile_digest` against the primary launcher observation (#246).

## Breaking changes and upgrade notes

None.

## Known issues

None.

## Assets and checksums

- `rexl3-cluster-0.1.5-5b710c61-linux-aarch64-sm121` sha256 `a550a07e388cdd395e0a0d9e5eb63719b90d18cf510d23c5adae3a874bec1e5e`
- `rexl3-install.sh` sha256 `4e507ea3aa637aad03a25cc889b868a6c9a80da14aad18fc108cdb5aab696747`
- `rexl3-serve-0.1.5-5b710c61-linux-aarch64-sm121` sha256 `438ecd8692cec6884531afb6dcad00d0eb8a37810b3434ee687cad945bad2b5d`
- `rexl3-engine-source-0.1.5-5b710c61.tar.gz` sha256 `78e81b2165ef59b038e0505b099d177b422b8a57f7232ea6b4d9c2ab50f1d56f` (14460183 bytes): engine corresponding source, published once for every model whose sealed approval names this digest
- `rexl3-runtimes-v0.1.5.tar.gz` sha256 `ccc9ec4903f8a605b19aaebe5c47ddcdd1d54c6069f59335a7da824f0dd35916` (8160100 bytes): every model's sealed approval, runtime bundle and wrapper corresponding source, published as one release asset
- glm-5.3/glm-5.3-flash v5: approval sha256 `98c771333c43faa16584617be1fe6a8eb14fb9bd3d8369224d40ade492fd710c`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `glm53-flash-sage-2.25-v5-evidence.tar.gz` sha256 `d35c9a4d7d1b0642cd842be8c0c1311e35d09611147f4236b0efcfa864d3185a` (4319563 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- glm-5.3/glm-5.3-flash-tp2 v4: approval sha256 `b6f2d934d55f2babd76ad674d9b8508e5dd4e01a0144074fa035860bd63ad449`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `glm53-flash-tp2-sage-2.25-v4-evidence.tar.gz` sha256 `6fbb2d1ccf45a465c092a5e37a7cd0d1e7bd03a9f952b8779e788fff990cf2ed` (3973748 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- nemotron-3.5/nemotron-3.5-super-vl v5: approval sha256 `b013f55682db3d4219eb54462714c0bcd7336d0025b7dca3fc6acaeac4d57790`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `nemotron35-super-vl-sage-3.85-v5-evidence.tar.gz` sha256 `a4d15334f2bcec728d8f6495996730e24e4ce9645c327324f328bc59282a193b` (3657078 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- ling-3.1/ling-3.1-flash-1019 v4: approval sha256 `08781ab4f67ae2952e4424ec52add30433de446f4c5a0b514578d4a695186624`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `ling31-flash-1019-sage-1.51-v4-evidence.tar.gz` sha256 `4bf916717f17d477b1129318a15de484d71157c9da93e3b4a01c52567706c515` (2114807 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- qwen3.8/cyber-frost-3.8 v3: approval sha256 `7c0e148c4d5c2cb97afa0257a2698d10e12e2715b215d573a94d2cc62c28a222`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `cyberfrost-3.8-sage-rexl3-3.35-v3-evidence.tar.gz` sha256 `3213770fe1a41941a1ce67d7743587c1f8479af7a934ec3354f630c303907627` (4741412 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- inkling-2/inkling-2-mini v2: approval sha256 `185d75df717554175fab1dc12f7633dfdc625a3dba06dd6da7e00bc6da91bc28`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `inkling2-mini-sage-4.23-v2-evidence.tar.gz` sha256 `605b065e90a3150ad3f9c77ad445f4cbab14ada0ee7576b53b9d3d0b8be1a572` (2042125 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- qwen4/qwen4-35b-a3b v2: approval sha256 `855e9f0fa210ab04deca1851c4c0dcf8184290a311194396570dd40c2c408a59`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `qwen4-35b-a3b-sage-rexl3-5.89-v2-evidence.tar.gz` sha256 `26b2b7f76d7cb6ca93e9aa22130dbd623c9824d437f7b46e157c9d9ee24073ee` (3986649 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- qwen3.8/qwen3.8-flash-next v6: approval sha256 `bbe8b0f236457ec86a494437144dc26a901178634f242c9909bd335b1388fb64`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `qwen38-flash-next-sage-rexl3-3.67-v6-evidence.tar.gz` sha256 `a1016270844209e7075b3394e21e3a03597ed06a91e82adfee5ecf59708369cf` (4129414 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- minicpm-v-4.7/minicpm-v-4.7-35b-a3b v4: approval sha256 `e19f62482a3d4d3dbe37e90bb6ae455685f18cb5b92d0cb6907b6166ce95cf2c`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `minicpmv47-35b-a3b-rexl3-sage-6.08-v4-evidence.tar.gz` sha256 `d6baa075ae7974e15cf00cd832a80d36824f54f533e26bc1aac91641b60bc11f` (2079145 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- qwen3.8/qwen3.8-27b v7: approval sha256 `ba6708db9bec522590079b6504acb15a6aa04d4e8af46779307c51238c0d77e1`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `qwen38-27b-dflash2-exl3-4.00-v7-evidence.tar.gz` sha256 `fa185a06c749a5d285970372a993cdfe1a78f492b3de40d2d68fd8fd664c8bfb` (2170862 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- deepseek-v4.1/deepseek-v4.1-flash-1017 v4: approval sha256 `c3a21d48a8cc713b56d1307f9e0c38ce3ff0707039f6527ab2719e34e8d62145`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `dsv41-flash-1017-sage-1.55-v4-evidence.tar.gz` sha256 `dc2091d39549f45ff25016c5441ebcb944e789bc879bc28e0064ef067fa8dbdc` (1893620 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 v4: approval sha256 `e381f76f05a85a1f9200ee5fc4df58049eca2089ea8faefcf6100acd41c9210c`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `dsv41-flash-1017-sage-rexl3-1.55-v4-evidence.tar.gz` sha256 `07e600c528ff244a93d083b500b9317b68d31e0c986202ee7e072b689d0cc1da` (3481401 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- glm-5.3/red-snow-5.3-flash-tp2 v4: approval sha256 `c82922b4330ab90bed904fb0b0802497d73dae4b39e5411e31fbf10d729a0f8e`, inside `rexl3-runtimes-v0.1.5.tar.gz`; qualification evidence `redsnow-5.3-flash-tp2-sage-4.91-v4-evidence.tar.gz` sha256 `c128ebe4ccb6e179a1175d4dfec3e468ca2a9321f067c8ef423e290bb9017be0` (2788456 bytes), bound by the sealed approval and held on the private development release `engine-v0.1.5-5b710c61`
- The qualification evidence archives are not published with this release and cannot be downloaded from it. Each one is verified against its sealed approval when the release is cut, stays on the private development release and is available to the maintainers. The sealed approval records its name, sha256, size and file inventory.

## Provenance

- Engine dev commit `5b710c61554ea4a65ba798a32e3405a12ce3a9c1` tree `cccd4ba24b6092b664f4a546b70c036dac1c2dd1`; dev engine release tag `engine-v0.1.5-5b710c61`.
- All models are sealed from the same dev engine release commit.
