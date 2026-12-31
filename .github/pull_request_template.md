## Purpose

<!-- One sentence, no "and". The PR title is `TYPE: Past-tense summary` (CONTRIBUTING.md section 5). Branch: `engine/<topic>`. -->

## What and why

<!-- What changes, why, and which part it touches: engine source (crates/, testdata/, third_party/, Cargo files),
     docs, tools, templates, policy, or a model tree. The changed paths must match the branch type's scope
     (CONTRIBUTING.md section 3). Outside contributors: section 10 says what happens to each kind of change. -->

Issue: <!-- `#N` of the issue this addresses; required when the diff is larger than 400 changed lines or 20 files -->

## Contributor attestations

<!-- Required on every PR. The intake check reads the line below; keep its wording and tick it. -->

- [ ] No ported code: nothing in this PR is copied, ported or translated from another project, except files listed in `THIRD_PARTY_NOTICES.md` under MIT, Apache-2.0, BSD-3-Clause or OpenMDW-1.1 with their attribution

<!-- The contributor licence agreement is signed once, through the bot comment on your first PR; the check reports it. -->

## How it was checked

Run on this head commit (SHA: ), with `umask 022`; paste the output:

- [ ] `git diff --check`
- [ ] `python3 -m unittest discover -s tools -p 'test_*.py'`
- [ ] Engine source changes: `REXL3_NO_CUDA=1 cargo +1.89.0 test --locked --workspace`, `cargo +1.89.0 fmt --all --check` and `cargo +1.89.0 clippy --locked --workspace --all-targets -- -D warnings`; GPU evidence, if you have it, at the profile's full context window (`AGENTS.md` section 3)
- [ ] Runtime trees, tools or workflows: `python3 -B -E -s tools/verify_runtime_tree.py --root . --base "$BASE" --approved "$BASE/runtimes/templates/APPROVED.json" --trusted-approvals "$BASE/runtimes/templates/APPROVALS.json" --assets-dir "$(mktemp -d)"`, where `$BASE` is a clean checkout of `origin/main` (for example `BASE="$(mktemp -d)" && git worktree add --detach "$BASE" origin/main`) and both checkouts were made under `umask 022`; expected last line on a PR that changes no runtime tree: `N tree(s), 0 problem(s); N unchanged/skipped`
- [ ] Rebased on `origin/main` (commit: ); one commit; the subject equals the PR title

## Contracts

- [ ] The title, branch name and changed paths match the branch type's scope (CONTRIBUTING.md section 3)
- [ ] No file under `runtimes/*/*/v*/` is edited
- [ ] Registry files (`runtimes/templates/APPROVALS.json`, `runtimes/templates/approvals/<family>/<model>.json`) change only in a PR whose purpose is that change
- [ ] No existing test, fixture, gate or check was changed or weakened in this PR (that is its own TEST PR)
- [ ] Workflow changes keep the security model: code and policy read from the protected base, nothing executes PR-head code with secrets or write access, read-only permissions unless a narrow write is justified, actions pinned by full commit SHA
- [ ] No secrets, tokens, personal email addresses, internal project names or quantization-method internals
- [ ] Docs updated: what was checked, how, and what is not done

## Release notes fragment

- [ ] `model/*` PR or behavior-changing `engine/*` PR: add `changes/unreleased/<slug>.md` (rules in `changes/unreleased/README.md`); not needed for DOCS-only PRs
