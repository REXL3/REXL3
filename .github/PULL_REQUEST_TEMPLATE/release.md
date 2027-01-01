## Purpose

<!-- One sentence, no "and": cut the product release v<X.Y.Z>. This PR is opened by a maintainer only (CONTRIBUTING.md section 3). The PR title is `TYPE: Past-tense summary`. -->

## What and why

<!-- The release contents: `releases/v<X.Y.Z>/manifest.json`, `releases/v<X.Y.Z>/NOTES.md`, the `CHANGELOG.md` entry, and the consumed `changes/unreleased/*.md` fragments (docs/RELEASING.md). -->

## How it was checked

Run on this head commit (SHA: ), with `umask 022`; paste the output:

- [ ] `git diff --check`
- [ ] `python3 -m unittest discover -s tools -p 'test_*.py'`
- [ ] Manifest validated against schema `rexl3.release-manifest.v1` and checked for consistency with main (engine dev commit, tree and digests; every model entry)
- [ ] Notes assembled via `python3 tools/assemble_release_notes.py --repo-root . --version vX.Y.Z` into `docs/templates/RELEASE_NOTES.md`; `CHANGELOG.md` entry present
- [ ] After the merge: `python3 tools/cut_release.py --version vX.Y.Z --files DIR` (dry run) passes on the merge commit
- [ ] Rebased on `origin/main` (commit: ); one commit; the subject equals the PR title

## Manifest and checklist

- [ ] `version` = `vX.Y.Z`; tag `v<X.Y.Z>` absent; immutable releases enabled
- [ ] A copy of the tested build on `main`: `main_build` is the SHA-256 of `updates/main.json`, and the next two lines are held to that record (docs/RELEASING.md)
- [ ] `engine` block: `dev_commit`, `dev_tree`, artifact digests, the engine source archive
- [ ] `models`: every model of the build with `family`, `model`, `version` (v<N>), `runtime_id`, `approval_sha256`
- [ ] `notes` present; `releases/v<X.Y.Z>/NOTES.md` present; consumed `changes/unreleased/*.md` fragments deleted
- [ ] Approved by the other maintainer (squash merge); the cut_release ceremony then runs per docs/RELEASING.md

## Release notes fragment

- [ ] Not needed: this PR's notes live in `releases/v<X.Y.Z>/NOTES.md` and `CHANGELOG.md`
