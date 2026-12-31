# Releasing REXL3

One product version for the engine and its recipes. Releases are cut only by maintainers personally —
never by agents, never by automation. Agents never create, edit, publish or delete releases or tags
(CONTRIBUTING.md section 7). After a release is published, a maintainer runs the `attest-release`
workflow, which signs attestations for its assets and changes nothing in the release ("Release
attestations" below).

## Versioning

- Semantic Versioning 0.x. The first release is `v0.1.0`.
  - MINOR: new models or architectures, new features, breaking changes (pre-1.0).
  - PATCH: fixes and performance work that keep recipes compatible.
- Prod tags: `v<X.Y.Z>` only. No per-runtime GitHub releases; `prod/<runtime>/v<N>` is retired.
- Dev releases `approve-*` and unified `engine-v<X.Y.Z>-<8hex>` releases are internal provenance,
  never product releases. In a unified tag, `<X.Y.Z>` is the native engine version and `<8hex>` is
  the first eight lowercase hex digits of the sealed approval's full source commit.
- No model ever gets its own release or release candidate.

## A release that copies the tested build on main

This is the normal release since v0.1.7 (`CONTRIBUTING.md` section 11.5). Every model on `main` was already tested on one engine
build and installs with `rexl3-update.sh install main`. The release gives that build a version number: it seals and tests nothing
again, and it needs no development release. The sections below on groups, tiers, freezes, sealed trees and registry anchors
describe releases up to v0.1.6 and do not apply to it. The ceremony does.

The manifest has the top-level key `main_build`, the SHA-256 of `updates/main.json`. With it:

- `engine` holds `dev_commit`, `dev_tree`, `artifacts` and the one entry of `source_archives`. There is no `engine_release_tag`.
- `artifacts` names every other file of the release with its SHA-256: the server, the cluster program, `rexl3-install.sh`,
  `rexl3-update.sh`, and the quantizer archive with its `.sha256` file.
- `runtime_assets` is the runtimes archive of the build under its release name, byte for byte. It holds each model's approval and
  bundle. A bundle holds the launcher as source, so there is no separate wrapper source.
- `models` lists the build's models with their versions and approval hashes. None is `carried_forward`, and there is no `evidence_assets`.

The release pull request changes only `releases/v<X.Y.Z>/`, `CHANGELOG.md` and the consumed fragments. It is opened when the last
change to `updates/main.json` has merged, because the manifest names that exact record.

`tools/cut_release.py` refuses unless all of this holds:

- The checkout is the merge commit of the release pull request, without local changes.
- `updates/main.json` there has the SHA-256 in the manifest, and owes no quality run.
- The engine source at that commit is the source that was tested, and every gate receipt passed on `dev_commit` and its server.
- The models, approvals and runtimes archive are the ones of the record, and both scripts are the ones in `tools/`.
- The folder given with `--files` holds exactly the files the manifest names, and every approval, bundle and server in the
  runtimes archive fits the others.

```bash
python3 tools/cut_release.py --version vX.Y.Z --files DIR            # dry run: checks everything, writes nothing
python3 tools/cut_release.py --version vX.Y.Z --files DIR --publish  # the maintainer's step 4 below
python3 tools/cut_release.py --version vX.Y.Z --verify               # afterwards, in a checkout of the tag
```

The other steps of "The cut_release ceremony" stay as they are: the other maintainer's approval of the exact head, the tag ruleset,
and the attestation.

## Grouped releases

Once `CONTRIBUTING.md` section 11 is in force, a release takes `main` as it stands and does not test again what its
recorded results still cover. The ceremony below does not change.

A release is cut from an explicitly agreed group of models listed in the release manifest
(`releases/v<X.Y.Z>/manifest.json`). v0.1.0's current manifest holds the five already-sealed
models: Qwen3.8-27B, Qwen3.8-Flash-Next, GLM-5.3-Flash, Nemotron-3.5-Super-VL and
DeepSeek-V4.1-Flash-1017.

- The normal cut is one maintainer-opened `release/v<X.Y.Z>` PR containing the engine source, all
  promoted model trees, their modular registry anchors and pack docs, and the release manifest,
  notes and CHANGELOG. One sealed-receipt LOCAL-VALIDATION v1 review covers every changed model at
  the exact PR head, and the other maintainer approves that head before merge.
- The legacy standalone two-PR route (`model/<model>-approval`, then `model/<model>`) cannot add a
  new version today: `verify` refuses a new anchor whose tree is not in the same run. A single-model
  hotfix that needs a new anchor is a one-model `release/v<X.Y.Z>` patch release PR
  (docs/PROMOTION.md).
- No model gets its own product release or release candidate. A patch product release may contain a
  single newly validated model as a new version; it is still a normal `v<X.Y.Z>` product release.
- Change-scoped qualification tiers:
  - **T0** (untouched scope): the model's family/kernel scope is untouched by the newer engine
    commits, so its prior sealed approval travels as-is in the release manifest
    (`carried_forward: true`, `qualification_tier: "T0"`).
  - **T1 / T2** (shared-glue smoke / gate-scoped re-run): the required gates re-run on the new
    engine binary, unaffected gate receipts carry forward (`carried_gates`), and a NEW approval is
    sealed on the new engine build. A carried gate's evidence keeps its source build's engine
    commit, tree, binary, release lock and run paths; it must match the new build's model pack,
    profile choice, capabilities, topology and context, and its source approval must be pinned in
    the registry with `binary_sha256` and the profile's receipt digest. `exactness` and
    `prefix_cache` always re-run. Instead of a sealed approval, the source may be a complete,
    `all_pass` qualification bundle of the earlier build, shipped whole in the evidence with a
    bit-identity record: the new build answers that bundle binary's requests with token-identical
    outputs, a full-window request included. An entry sealed before carry-forward gets its pins
    once with `tools/pin_carry_source.py`, which derives them from its verified sealed evidence.
  - **T3** (new model, or pack weight/sampling/chat-template change): the full nine-gate chain plus
    `Q200` runs again; nothing carries forward.
- As the first release, v0.1.0 has no earlier engine release to carry from. The four originally
  sealed v0.1.0 models (Qwen3.8-27B, Qwen3.8-Flash-Next, GLM-5.3-Flash and
  Nemotron-3.5-Super-VL) were sealed on the `799fa750` freeze engine; DeepSeek-V4.1-Flash-1017
  seals fresh on the release engine `E = afc9b5df`. T0/T1/T2 change-scoped carry-forward applies
  WHENEVER a release manifest carries forward an approval sealed on an earlier freeze commit
  (`799fa750`) onto the release engine (`E = afc9b5df`), including within v0.1.0 itself. GLM's
  v0.1.0 approval is its
  already-sealed combined approval 1
  (`glm53-flash-2.25bpw-sm121`), covering both `glm53-flash-single` and
  `glm53-flash-tp2-1m`; the `<model>` (`tp1`) / `<model>-tp2` (`tp2`) split applies to models
  added after v0.1.0 and to subsequent GLM versions.
- Runtime units: single-node (`tp1`) and two-node (`tp2`) profiles are independent runtime units —
  `<model>` for `tp1`, `<model>-tp2` for `tp2` — packaged, sealed and promoted separately, so a
  `tp1` release never waits on its `tp2` sibling. Each unit seals its own qualification receipts on
  its own runtime id and topology; a receipt is never reused across runtime ids or topologies.
  While a source tree still packages both profiles in one `profile.json`, the sealed approval names the
  profiles it qualified (a non-empty subset of the packaged profiles that includes the default profile);
  a packaged profile without a receipt in the approval is not approved, is not judged by the model-branch
  check, and is not part of the release.

## The group freeze on dev

- Dev uses a release branch `release/v<X.Y.Z>`; there are no release-candidate tags. The only
  tags are the final `v<X.Y.Z>` tags (the prod release through the maintainer ceremony, and the
  matching dev source tag), created by maintainers after all in-scope model PRs are validated by
  the non-submitting maintainer and merged.
- The dev freeze commit exists only so the whole group is validated on one engine build; it is never
  a release and is never per model. Every model is either sealed on the freeze commit, or carries
  forward a previously sealed approval whose newer engine commits do not touch its scope (T0), or
  re-seals on the new engine build with carried gate receipts (T1/T2).
- The dev workspace version is set to `<X.Y.Z>` at the freeze; the next dev cycle uses
  `<X.(Y+1).0>-dev`. Earlier 0.1.1/0.1.2 labels were internal builds.

## The release PR

A `release/v<X.Y.Z>` branch is opened by a maintainer only (CONTRIBUTING.md section 3), and contains:

- `releases/v<X.Y.Z>/manifest.json` — schema `rexl3.release-manifest.v1`: `version`, `engine`
  {`dev_commit`, `dev_tree`, `engine_release_tag`, artifact digests}, `models` [{`family`, `model`,
  `version` (v<N>), `runtime_id`, `approval_sha256`, and for a carried-forward model
  `carried_forward`, `qualified_engine_release_tag`, `qualification_tier`, `scope_diff_base`}],
  `notes`. Three keys are optional: `engine.source_archives` ("Shared engine source archive" below),
  the top-level `evidence_assets` ("Evidence archives kept on the development release" below) and the
  top-level `runtime_assets` ("Unified runtime assets" below). The
  release PR attaches the release-scope classification (`tools/release_scope.py
  classify` output) for each model, naming its tier and its scope base (the exact commit the tier
  was assessed against).
- `releases/v<X.Y.Z>/NOTES.md` — the assembled release notes.
- The `CHANGELOG.md` entry.
- Every promoted `runtimes/<family>/<model>/v<N>/` tree with its `MODEL.json` and `LATEST`, plus
  `docs/packs/<model>.md` for each promoted model.
- Registry anchors in `runtimes/templates/approvals/<family>/<model>.json` (the top-level
  `APPROVALS.json` remains supported for legacy entries). Existing base entries are immutable; new
  entries must name trees fully authenticated in this PR's verification run.
- The corresponding engine snapshot and build identity (`crates/`, `testdata/`, `Cargo.toml`,
  `Cargo.lock`, `SOURCE_BUILD.md`, `SOURCE_IDENTITY.json` and the related source metadata) for the
  unified `engine-v<X.Y.Z>-<8hex>` dev release, with the `NOTICE` and `THIRD_PARTY_NOTICES.md` of that source.
- It deletes the consumed `changes/unreleased/*.md` fragments. `runtimes/templates/APPROVED.json`
  and unrelated tool/workflow changes are outside release scope.

### Tester credit in the release PR

A tester whose fix or finding ships in the cut is credited in the release PR itself:

- the commit that brings their change in carries `Co-authored-by: Name <id+login@users.noreply.github.com>`.
  For a promoted model, pass `--co-author "Name <id+login@users.noreply.github.com>"` (repeatable) to
  `tools/promote_runtime.py`, which adds the trailer to that model's promotion commit. For engine
  source or other release content, add the trailer to the commit that carries it, or to a dedicated
  commit on `release/v<X.Y.Z>`;
- the PR body credits them and links the issue they reported;
- the PR is squash-merged with the commits' messages kept (the repository's squash setting uses the
  commit messages), so the trailers reach main. Check the merged commit before cutting.

Only GitHub noreply addresses are used (CONTRIBUTING.md section 8).

Diff-scoped verification compares the candidate with the protected base. A byte-identical,
already-anchored tree may skip its remote archive download, but never its `MODEL.json`, `LATEST`,
approval or registry checks. Changed and newly anchored trees always download and pass full asset
verification; carried-gate sources must be pinned by the protected base registry.

## Notes assembly

- Each change contributes a fragment `changes/unreleased/<slug>.md` (rules in
  `changes/unreleased/README.md`).
- Fragments are assembled by `tools/assemble_release_notes.py` into the template
  `docs/templates/RELEASE_NOTES.md`:

  ```bash
  python3 tools/assemble_release_notes.py --repo-root PATH --version vX.Y.Z
  ```

  (`--repo-root` defaults to `.`.) The template sections are: Highlights; Supported models (table:
  model, architecture, pack, context, speculative decoding, prefix cache, vision, evidence); New
  features and improvements; Bug fixes; Breaking changes and upgrade notes; Known issues; Assets and
  checksums; Provenance. A fragment uses only the headings it needs (Highlights; New features and
  improvements; Bug fixes; Breaking changes and upgrade notes; Known issues); the Supported models,
  Assets and Provenance sections are generated from `releases/v<X.Y.Z>/manifest.json`. The tool writes
  `releases/v<X.Y.Z>/NOTES.md` and prepends the `CHANGELOG.md` entry. `changes/unreleased/README.md`
  holds the fragment rules and is skipped; any other file not named `<slug>.md` (lowercase kebab-case),
  unknown headings, empty fragments and duplicate slugs are refused (`NOTES_REFUSED: ...` on stderr,
  exit 2).

## Shared engine source archive

Every sealed approval names its own engine corresponding-source archive (`engine_source_asset`, with
its sha256 and size). When several models are sealed from one engine build those archives are the
same bytes, and a release that lists them per model publishes the same archive once per model.

A manifest may carry the optional key `engine.source_archives` to publish each distinct archive once:

```json
"source_archives": {
  "rexl3-engine-source-<X.Y.Z>-<8hex>.tar.gz": {"sha256": "<64 hex>", "bytes": <size>}
}
```

- The name is the unified engine-source name of the dev engine release the approval was built on
  (`engine-v<X.Y.Z>-<8hex>`: the approval's unified tag, or the release its `engine_binaries` name).
  A later unified seal on the same engine release names the same asset.
- Print the block for the models a manifest lists (read-only; it reads the sealed approvals on the
  checkout and refuses two approvals that give one name different bytes):

  ```bash
  python3 tools/release_manifest.py --repo-root PATH --version vX.Y.Z --source-archives
  ```

- With the key, `tools/cut_release.py` requires every model's sealed `engine_source_asset` sha256
  and size to equal exactly one entry, and every entry to be used. The approval is not changed: it
  still names its own digest, and the tool maps it to the shared asset by that digest. `--publish`
  downloads each model's archive from its dev release, verifies it against the approval as before,
  and writes the shared asset once; a second archive for the same name with other bytes, or bytes
  that differ from the manifest, is refused. `--verify` also compares the published asset's size and
  digest with the manifest. An approval sealed with its own bundled executables and a legacy tag
  names no engine release and cannot share; a manifest that lists such a model omits the key.
- The expected asset set is then four assets per model (approval, bundle, wrapper source, evidence),
  one shared engine-source asset per distinct digest, and the engine artifacts. It is three assets
  per model (approval, bundle, wrapper source) when the manifest also keeps the evidence archives on
  the development release (next section), and only the engine-source asset per model when it also
  publishes unified runtime assets ("Unified runtime assets" below).
- Without the key nothing changes: `v0.1.0` and `v0.1.1` keep their per-model
  `<runtime-id>-v<N>-engine-source.tar.gz` assets and verify as published. To verify an older
  release, run `--verify` with `--repo-root` at an export of that release's tag when main has since
  moved a model's `MODEL.json` on.
- `tools/assemble_release_notes.py` lists each shared archive with its sha256 and size under "Assets
  and checksums".

A release that ships already-sealed approvals again on the same engine build (a packaging release)
lists the same models, versions and approval hashes, and the same `engine` block, plus
`engine.source_archives`. Its models are not `carried_forward` (that names an earlier engine release
than the manifest's). Its release PR changes only `releases/v<X.Y.Z>/`, `CHANGELOG.md` and the
consumed fragments: no tree and no registry anchor changes, so nothing is resealed or requalified.

## Unified runtime assets

A model's published runtime is its sealed approval, its runtime bundle and its wrapper corresponding
source. A release that lists them per model publishes three assets for every model, so a group of
models makes a long, repetitive asset list. A manifest may carry the optional top-level key
`runtime_assets` to publish exactly one deterministic archive of those files instead:

```json
"runtime_assets": {
  "archive": "rexl3-runtimes-v<X.Y.Z>.tar.gz",
  "sha256": "<64 hex>",
  "bytes": <size>
}
```

- `archive` is bound to the manifest's `version` (`rexl3-runtimes-v<X.Y.Z>.tar.gz`) and must not
  collide with an engine artifact or a shared engine-source archive. `sha256` is 64 lowercase hex and
  `bytes` a positive integer. Any other shape is refused, and the key inside `engine` or a model entry
  is refused: it is a top-level key like `evidence_assets`.
- The archive is deterministic. Members are flat release asset basenames
  (`<runtime-id>-v<N>-approval.json`, `-bundle.tar.gz`, `-source.tar.gz`), sorted; every tar header
  is fixed (mtime 0, root ownership, mode 0644) and the gzip stream carries no name and no time. The
  same files always give the same sha256, so the block can be computed before the cut and re-checked
  after it.
- Compute and print the `runtime_assets` block directly from the sealed dev release (the same download
  and verification path `--publish` runs, before tagging):

  ```bash
  python3 tools/cut_release.py --version vX.Y.Z --stage-runtime-assets
  ```

  Or pack a local directory of already-staged assets verified against `releases/vX.Y.Z/manifest.json`
  (pass `--unverified-dir` only when intentionally packing without a manifest):

  ```bash
  python3 tools/release_manifest.py --version vX.Y.Z --runtime-assets-dir DIR
  ```

- `validate_manifest` requires `rexl3-install.sh` in `engine.artifacts` whenever `runtime_assets` is
  present, so a unified release always ships an install script alongside the archive. Confirm before
  cutting that the `rexl3-install.sh` asset on `engine.engine_release_tag` includes `runtime_assets`
  support.

- `tools/cut_release.py --publish` runs every verification it runs today for every model: each
  dev-release approval is downloaded and checked against its pinned registry anchor, every bundle,
  source, engine source and evidence archive is verified against that sealed approval, and the
  evidence receipts and raw files are re-validated. What changes is only where the verified approval,
  bundle and wrapper source go: the tool packs them into the unified archive and refuses the cut
  unless that archive's sha256 and size equal the manifest's block. Evidence archives are still
  downloaded and verified; `evidence_assets: "dev-release"` still keeps them off the release.
- The expected asset set is then the engine artifacts, the engine source (shared with
  `engine.source_archives` or per model), the evidence archives when the manifest publishes them, and
  this one archive. With `engine.source_archives` and `evidence_assets: "dev-release"` a release of
  any number of models has exactly five assets: `rexl3-serve`, `rexl3-cluster`,
  `rexl3-install.sh`, the shared `rexl3-engine-source-*.tar.gz` and `rexl3-runtimes-v<X.Y.Z>.tar.gz`.
- `--verify` downloads the published archive and re-checks its outer size and sha256 against the
  manifest, then every member against the sealed approvals on the checkout: a member that is missing,
  extra, duplicated, not a regular file (symlink, hardlink, directory, device, FIFO), named with a
  path or `..`, or differs in size or sha256 is refused.
- `tools/attest_release.py` adds one subject for the archive instead of the per-model files, and
  performs the same member verification on the bytes it downloaded, so a release whose archive holds
  a member the sealed approvals do not name gets no attestation.
- `tools/assemble_release_notes.py` lists the archive with its sha256 and size, and still prints each
  model's sealed `approval_sha256` (naming the archive that carries it); it does not claim per-model
  downloads that the release page does not have.
- Without the key nothing changes: `v0.1.0` to `v0.1.4` keep their per-model assets and verify as
  published.

## Evidence archives kept on the development release

Every sealed approval binds one evidence archive (`evidence_asset`: its name, sha256, size and the
sha256 of every file in it). The archive holds the qualification receipts and the raw run files they
reference, and those run files can include details of the hosts the qualification ran on. By
default a release publishes one `<runtime-id>-v<N>-evidence.tar.gz` per model.

A manifest may carry the optional top-level key `evidence_assets` to keep those archives on the
development release instead of publishing them:

```json
"evidence_assets": "dev-release"
```

- `"dev-release"` is the only accepted value. Any other value and the key inside `engine` or a
  model entry are refused. The manifest's top-level keys are a closed set (`schema`, `version`,
  `engine`, `models`, `notes`, `evidence_assets`; `tools/release_manifest.py`), so a misspelt
  switch is refused instead of ignored. Check the mode before `--publish` all the same: the dry run
  and the assembled notes both state it (below), and a published release cannot be changed.
- Verification does not change. `tools/cut_release.py --publish` still downloads every model's
  evidence archive from its development release, unpacks it in that model's own stage and verifies
  it against the sealed approval with every other asset (archive digest, size and file inventory,
  every receipt and every raw file a receipt references). A missing or altered archive refuses the
  cut before the tag or the draft release exists.
- What changes is the published asset set: the verified evidence archive is not uploaded, and it is
  not expected on the release. The expected set is then the approval, the bundle and the wrapper
  source per model, the engine source (per model, or shared with `engine.source_archives`) and the
  engine artifacts. `--publish` and `--verify` both require exactly that set, so `--verify` refuses a
  release of such a manifest that carries an evidence archive. The dry run prints an
  `EVIDENCE_ON_DEV_RELEASE` line before `DRY_RUN_OK`, so the mode is visible before `--publish`.
- Nothing sealed changes. The approval, its registry anchor and the promoted tree are the same bytes
  either way, and the approval still names the evidence archive and its digest. The pull-request
  checks (`verify`, `model-completeness`) read the development release, not the product release, and
  authenticate each tree against the full evidence exactly as before.
- `tools/assemble_release_notes.py` reads each model's sealed approval from the checkout (pinned to
  the manifest's `approval_sha256`). The "Evidence" column then says the archive is not a release
  asset, and "Assets and checksums" lists each archive's name, sha256 and size with the development
  release that holds it, and states that the archives are not published with the release and are
  available to the maintainers. A model's free-text `evidence` field is not shown for such a
  manifest.
- What a reader of the product release gives up: the published approval lists the digest of the
  evidence archive and of every file in it, but the files themselves cannot be downloaded, so the
  receipts cannot be re-checked from the product release alone. The bundle, the wrapper source and
  the engine source are still published and still match the digests in the published approval. The
  pack sheets (`docs/packs/`) for such a release must not point readers to an evidence release asset.
- Without the key nothing changes: `v0.1.0`, `v0.1.1` and `v0.1.2` published their evidence
  archives and verify as published.

The switch is per release and is decided by the maintainers in the release PR, where the manifest
is reviewed. It has to be on `main` in the tools before the ceremony: an older `cut_release.py`
does not know the key and would publish the archives.

## The cut_release ceremony (maintainers only)

No GitHub App. The ceremony is run by a maintainer personally on their own machine with an
authenticated `gh`; `tools/cut_release.py` requires `GH_TOKEN` in the environment (it never edits
rulesets or settings):

1. **Release PR approved by the other CODEOWNERS maintainer at the exact PR head and merged.**
2. `python3 tools/cut_release.py --version vX.Y.Z` — dry run (the default) verifies: release PR
   merged with an APPROVED review whose author is a non-author CODEOWNERS maintainer and whose
   `commit_id` equals the PR head (all review pages are checked), manifest valid and consistent with
   main, notes present, tag absent, immutable releases enabled.
3. A maintainer temporarily allows creation of exactly that tag in the tag ruleset.
4. `python3 tools/cut_release.py --version vX.Y.Z --publish` — creates the tag at the release PR's
   merge commit, a draft release with the notes and assets, verifies uploaded digests, then publishes.
5. The maintainer restores the tag ruleset; `python3 tools/cut_release.py --version vX.Y.Z --verify`
   confirms the lock is restored and the published release matches the manifest.
6. The maintainer runs the `attest-release` workflow from `main` for the tag and checks one asset
   ("Release attestations" below):

   ```bash
   gh workflow run attest-release.yml -R REXL3/REXL3 --ref main -f tag=vX.Y.Z
   ```

### Agents and the ceremony

An agent that prepares a release runs only the read-only steps: the dry run (step 2) and, after the maintainer has
published, `--verify`. For each write step (3, 4, 5 and 6) it posts a decision packet (AGENTS.md, Always 9) with the exact
command, the tag, the release PR merge commit printed in the `DRY_RUN_OK` line, the checkout whose
`releases/<version>/NOTES.md` becomes the release body, and what is restored afterwards. `cut_release.py` tags the
release PR's merge commit but reads `NOTES.md` from the checkout it runs in, so the packet names that checkout and the
two must not be allowed to drift apart unnoticed. The maintainer runs exactly what the packet states; a different
command, tag or checkout needs a new packet.

`--publish` and `--verify` are mutually exclusive; `--repo` defaults to `REXL3/REXL3` and
`--repo-root` to `.`; refusals print `CUT_REFUSED: ...` on stderr and exit 2.

## Release attestations

Every asset of a published release (approvals, bundles, wrapper and engine source archives, evidence
archives when published, engine binaries, the unified runtime archive when the manifest carries one)
gets a GitHub artifact attestation: a SLSA build-provenance
statement signed through Sigstore and stored with this repository. The `attest-release` workflow
(`.github/workflows/attest-release.yml`) makes it. A maintainer runs the workflow from `main` after
the ceremony (step 6); it refuses any other branch.

- Its first job has a read-only token. It runs `tools/attest_release.py` from `main` with the release
  tag checked out as data, and refuses unless the release is published and immutable, the tag points
  at a commit that `main` contains, the manifest, notes and registry at that commit agree, the
  published asset names equal the expected set, and every asset's downloaded bytes have the SHA-256
  the release commit names for it (the manifest's approval hash and engine artifacts, and each sealed
  approval's bundle, source, engine-source, evidence and engine-binary records). It passes only
  `<sha256>  <name>` lines on.
- Its second job alone can mint the OIDC token and write attestations. It runs no repository code: it
  checks the line format and calls `actions/attest-build-provenance`, pinned by commit, with those
  lines as subjects.
- It can be re-run, and run for a release published before it existed (v0.1.0 to v0.1.3). A second run
  adds another attestation for the same digests.

What an attestation proves: this repository's `attest-release` workflow, from `main`, on a GitHub-hosted
runner, found these exact bytes on the release and matched each one to the digest that the reviewed
release commit names. A replaced or extra asset, a release cut from a commit outside `main`, or bytes
the sealed approvals do not name gets no attestation.

What it does not prove: how the bytes were built. The engine binaries and archives are built and sealed
on maintainer-operated GB10 hosts in the development repository and reach this release through the
ceremony; no GitHub-hosted runner builds them. The attestation's "build" is this check, not a
compilation. Trust in the build itself still rests on the maintainers' hosts and on the
corresponding source published with the release.

Users verify a downloaded asset with GitHub CLI 2.51.0 or later (the `gh` in Ubuntu 24.04's own
archive is older; install a current release from cli.github.com):

```bash
gh attestation verify <asset> -R REXL3/REXL3 \
  --signer-workflow REXL3/REXL3/.github/workflows/attest-release.yml \
  --source-ref refs/heads/main --deny-self-hosted-runners
```

It passes only for an attestation signed by this workflow, run from `main` of this repository on a
GitHub-hosted runner, for exactly those bytes. Without `--signer-workflow` and `--source-ref` it would
also accept an attestation from any other workflow or branch of the repository.

Separately, GitHub itself signs a release attestation for every immutable release (all published
releases have one). It binds the tag, its commit and every asset digest; `gh release verify vX.Y.Z -R
REXL3/REXL3` and `gh release verify-asset vX.Y.Z <asset> -R REXL3/REXL3` (GitHub CLI 2.75.0 or later)
check it. It proves the bytes are that release's assets, not which commit named them.

## Immutability

- Releases are immutable. A bad release is superseded by a patch release and marked in its notes and
  `CHANGELOG.md`; deletion needs both maintainers.

## Release checklist

Before the release:

- [ ] Every first-release model meets the definition of done in `docs/PROMOTION.md` (final runtime
      entry, capability contract proven, exactness, long context, GB10 receipts on the build its
      approval was sealed from, `KNOWN_ISSUES`, and an approval sealed from that build — or a
      registry-pinned prior approval carried forward under T0).
- [ ] Dev workspace version set to `<X.Y.Z>`; release branch `release/v<X.Y.Z>` cut at the merged
      bump (no release-candidate tags).
- [ ] Every model is sealed on the dev freeze commit, or carries forward a previously sealed approval
      whose newer engine commits do not touch its scope (T0), or re-seals on the new engine build
      with carried gate receipts (T1/T2); GB10 receipts exist for every sealed build. The freeze
      exists only so the whole group is validated on one engine build; it is never a release and is
      never per model.

At the release PR:

- [ ] `releases/v<X.Y.Z>/manifest.json` is schema-valid (`rexl3.release-manifest.v1`) and consistent
      with main (engine dev commit/tree/tag/digests; every model entry matches the registry).
- [ ] The single PR contains every promoted tree, its modular registry anchor and pack doc, and the
      corresponding engine source; diff-scoped verification fully authenticated every new/changed tree.
- [ ] The manifest lists the agreed release group (all in-scope models; no model outside the group).
- [ ] If the manifest carries `engine.source_archives`, the block equals the output of
      `tools/release_manifest.py --source-archives` for this manifest.
- [ ] If the release keeps its evidence archives on the development release, the manifest carries
      `"evidence_assets": "dev-release"`, the dry run prints `EVIDENCE_ON_DEV_RELEASE`, and no pack
      sheet or note points to an evidence release asset.
- [ ] If the release publishes unified runtime assets, `engine.artifacts` includes `rexl3-install.sh`
      from an engine release whose installer supports `runtime_assets`, the manifest's `runtime_assets`
      block matches `tools/cut_release.py --version vX.Y.Z --stage-runtime-assets`, the release notes
      list that archive, and `docs/USER_GUIDE.md`, `README.md` and `docs/SECURITY_NOTES.md` match the
      layout.
- [ ] `releases/v<X.Y.Z>/NOTES.md` assembled from fragments via
      `tools/assemble_release_notes.py`; `CHANGELOG.md` entry added; consumed
      `changes/unreleased/*.md` fragments deleted.
- [ ] Release PR approved by the other CODEOWNERS maintainer at the exact PR head and merged (squash).

At the ceremony:

- [ ] `python3 tools/cut_release.py --version vX.Y.Z` (dry run) passes.
- [ ] Maintainer temporarily allows creation of exactly that tag in the tag ruleset.
- [ ] `python3 tools/cut_release.py --version vX.Y.Z --publish` publishes tag + draft release, verifies
      uploaded digests, publishes.
- [ ] Maintainer restores the tag ruleset; `python3 tools/cut_release.py --version vX.Y.Z --verify` confirms the
      lock is restored and the release matches the manifest.
- [ ] Maintainer runs `gh workflow run attest-release.yml -R REXL3/REXL3 --ref main -f tag=vX.Y.Z`; the run
      prints `SUBJECTS_OK` with the release's asset count and both jobs pass; `gh attestation verify` (above)
      passes on one downloaded asset.

After the release:

- [ ] Notes and changelog mark any superseded release; `governance-audit` stays green.
