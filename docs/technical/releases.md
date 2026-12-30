# Releases

This page says what a REXL3 release is, what it holds, how to check what you downloaded, and how a model's runtime
version relates to the engine version. The maintainers' full procedure is in the public repository
(`REXL3/REXL3`), in the release and promotion documents of its docs folder; this page is the user's summary of it.

## One versioned release

| Rule | Detail |
| --- | --- |
| One product version | The engine and every model it serves ship together under one tag `v<X.Y.Z>` (Semantic Versioning 0.x). |
| No per-model releases | No model gets its own release or release candidate. A fix for one model ships as a patch release `v<X.Y.<Z+1>>`. |
| Minor and patch | Before 1.0, a minor version (`v0.2.0`) brings new models, new features or breaking changes. A patch version (`v0.1.4`) brings fixes and speed work that keep the runtimes compatible. |
| Where | Releases are published only on the public repository's releases page. Internal development releases (tags `engine-v<X.Y.Z>-<8hex>`) are provenance, not products. |
| Who | A maintainer cuts each release by hand. No automation and no agent creates, edits or deletes a release or a tag. |

A release covers an agreed group of models, listed in `releases/v<X.Y.Z>/manifest.json` in the public repository.
That manifest also names the engine build (its development commit, source tree and binary digests). The release notes
in `releases/v<X.Y.Z>/NOTES.md` are generated from it and from the change notes of the cycle.

## Immutable

A published release does not change. Its tag, notes and assets stay as they were published. The public repository
has GitHub's immutable releases turned on, and the cut refuses to run when they are off.

A bad release is not edited or replaced. It is superseded by a patch release, and the new release's notes and the
changelog say which release it supersedes. Deleting a release needs both maintainers.

What this means for you: the digests you check today are the digests the release will have tomorrow, and a version
number always means the same bytes.

## What a release holds

Each model in a release has its own assets, named after its runtime id and runtime version:

| Asset | What it is |
| --- | --- |
| `<runtime-id>-v<N>-approval.json` | The sealed approval (schema `rexl3.profile-approval.v2`): which engine commit, which profiles and which bytes were qualified, with the SHA-256 and size of every other asset of that model. |
| `<runtime-id>-v<N>-bundle.tar.gz` | The runnable bundle: launcher, profiles, model and release locks, notices and the bundle's own docs. No engine binaries and no model weights. |
| `<runtime-id>-v<N>-source.tar.gz` | The source of the runtime wrapper (the bundle's scripts and their inputs). |

Once per release, shared by every model:

| Asset | What it is |
| --- | --- |
| `rexl3-serve-<X.Y.Z>-<8hex>-linux-aarch64-sm121` | The server binary. |
| `rexl3-cluster-<X.Y.Z>-<8hex>-linux-aarch64-sm121` | The launcher of a tensor-parallel group (two-node profiles). |
| `rexl3-engine-source-<X.Y.Z>-<8hex>.tar.gz` | The engine's complete corresponding source for those binaries. |

`<8hex>` is the first eight hex digits of the engine commit the approvals were sealed from. Releases up to `v0.1.1`
published one engine source archive per model (`<runtime-id>-v<N>-engine-source.tar.gz`) instead of a shared one.

Model weights are never release assets. The bundle's `model.lock.json` pins each weight pack by repository, revision
and file digests, and the launcher downloads them from Hugging Face only when you ask it to.

### Qualification evidence

Each approval also binds an evidence archive: the qualification receipts of that model and the raw run files they
reference. Releases up to `v0.1.2` published it as `<runtime-id>-v<N>-evidence.tar.gz`. From `v0.1.3`, the evidence
archives stay on the internal development release, because their run files can carry details of the machines the
qualification ran on.

The cut still downloads every evidence archive and verifies it against its approval before the release exists; a
missing or altered archive stops the cut. The published approval still lists the archive's name, SHA-256, size and
the digest of every file in it, and the release notes list each archive with its digest under "Assets and checksums".
What you cannot do from such a release is download the receipts and check them yourself.

## Verify what you downloaded

The approval is the record every other asset is checked against. Check the approval first, then each asset against
the approval.

1. Check the approval. Its SHA-256 is printed in the release notes under "Assets and checksums" (`approval sha256`)
   and recorded in the public repository as `approval_sha256` in `runtimes/templates/approvals/<family>/<model>.json`
   at the release tag.

    ```bash
    sha256sum <runtime-id>-v<N>-approval.json
    ```

    The output must equal that value.

2. Check the bundle against `bundle.sha256` in the approval:

    ```bash
    python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["bundle"]["sha256"])' <runtime-id>-v<N>-approval.json
    sha256sum <runtime-id>-v<N>-bundle.tar.gz
    ```

    The two hex strings must be equal.

3. Check each engine binary against its entry under `engine_binaries` in the approval. Each entry names the release
   asset (`asset`), its `sha256`, `bytes` and file mode.

4. Optionally, check the source archives the same way: `source_asset.sha256` for the wrapper source and
   `engine_source_asset.sha256` for the engine source.

If a digest differs, stop. Download the asset again from the release page, and report it if it still differs. The
install page has the full download and extract commands.

## Runtime versions and engine versions

Two version numbers appear in a release, and they move independently.

| Version | Example | What it counts |
| --- | --- | --- |
| Engine version | `v0.1.3` | The product release: one engine build and the agreed group of models. |
| Runtime version | `v5` in `<runtime-id>-v5-bundle.tar.gz` | One model's sealed runtime: its profiles, locks and launcher, as qualified. It goes up by one each time that model is re-sealed. |

A sealed runtime lives in the public repository under `runtimes/<family>/<model>/v<N>/`, beside a `LATEST` file that
names the newest version. Each version is sealed once and never changed; a fix lands as a new `v<N+1>`.

A runtime version is tied to one engine build: its approval names the engine's source commit and source tree, and the
SHA-256 of the server binary it was qualified with. The bundle's `release.lock.json` pins the digest, size and mode of
every file the launcher runs, the engine binaries included, and the launcher checks them before it installs or runs
anything: a binary from another build is refused with `BUNDLE_INTEGRITY_FAILED: bin/rexl3-serve`. Use the engine
binaries from the same release as the bundle.

When a new release ships, a model that was not touched can keep its runtime version. What happens depends on what
changed since its last seal:

| Change since the model's last seal | What the release does |
| --- | --- |
| Nothing in the model's family or kernels | The earlier approval is carried forward unchanged. The runtime version stays the same. |
| Shared engine code the model uses | The gates that the change can affect run again on the new engine build, and a new approval is sealed. Exactness and the prefix cache are always re-run. |
| A new model, or a change to its weights, sampling or chat template | Every gate runs again. Nothing is carried forward. |

The release manifest records which of these applied to each model.
