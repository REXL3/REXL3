# Contributing to REXL3 production

This repository (`REXL3/REXL3`) is the **production** side of REXL3, published under AGPL-3.0-only.
Its content is sealed, data-only runtime trees under `runtimes/`, the policy that decides which trees
are accepted, the small stdlib-Python tools that verify and promote them, and the AGPL-3.0 corresponding
source of the engine release (`crates/`, `third_party/`, `testdata/`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `.cargo/`, `SOURCE_BUILD.md` and `SOURCE_IDENTITY.json`), a snapshot of one commit of the dev repository
that changes only by a maintainer sync from dev, at every release and after each batch of engine merges in between (until section 11 is in force; engine changes then merge here directly). The engine,
the runtime template, model profiles and every qualification gate live in the dev repository, `REXL3/REXL3-dev`, which is
private. **Outside contributors open pull requests here, including for engine code;** section 10 says how each kind of change
is checked and where it lands.

This file is the single source of truth for humans and agents. Agents must also read `AGENTS.md`;
where they differ, this file wins, except that nothing here relaxes the agent "Never" list in
section 7.

## 1. Golden rules

| # | Rule |
|---|------|
| 1 | Never push to `main`: not directly, not by merge, not by force-push. Every change lands through a pull request. |
| 2 | One purpose per PR. If you cannot state it in one sentence without "and", split the PR. |
| 3 | Every PR title is `TYPE: Past-tense summary` (section 5). |
| 4 | Every PR into `main` needs an approving review from the **other** maintainer, given personally after their own review (section 4). There is no single-maintainer self-merge exception. Section 11.4 changes this for `engine/<topic>` pull requests once it is in force. |
| 5 | **Never hand-edit `runtimes/<family>/<model>/v<N>/`.** A sealed tree changes only by a new promoted version, never in place. |
| 6 | Models enter production only through the dev repository's approval and `tools/promote_runtime.py`. An agent prepares a model branch, registry entry or promotion only on an explicit, quoted maintainer instruction (section 7). |
| 7 | Never weaken a test, a gate or the verifier in the same PR as the change it gates. That goes in its own TEST PR. |
| 8 | Exit code 0 is not evidence. Show which checks ran and what they printed. |
| 9 | No secrets, tokens, personal email addresses, internal project names or quantization-method internals in commits, PR text or docs. |
| 10 | When unsure, stop and ask a maintainer. Do not guess policy. |
| 11 | One logical commit per branch; its subject is the PR title. Base it on the latest `main`. |

## 2. Runtime layout and naming

Runtimes live under `runtimes/<family>/<model>/`:

```
runtimes/
  <family>/
    <model>/
      MODEL.json      schema "rexl3.prod-model.v1" (reviewed metadata; see below)
      LATEST          one line: v<N>
      v<N>/           sealed tree produced by tools/promote_runtime.py (never edited by hand)
  templates/          APPROVED.json (template allow-list), APPROVALS.json (legacy/top-level registry)
                      approvals/<family>/<model>.json (modular approval anchors)
```

Naming:

- Lowercase, regex `^[a-z0-9]+([.-][a-z0-9]+)*$` for both `<family>` and `<model>`.
- `<family>` is the model family as users know it. `<model>` is the model name **without**
  quantization format, bit width, draft/speculation method or other pack details. Those live in
  `MODEL.json` and in the sealed approval.
- The exact architecture is recorded in `MODEL.json` because one family can span architectures in the
  engine: Qwen3.8-27B is `qwen3_5` (`Qwen3_5ForConditionalGeneration`, dev family module `qwen`),
  while Qwen3.8-Flash-Next is `qwen4_exp` (`Qwen4ExpForConditionalGeneration`, dev module
  `qwen_flash_next`).
- **One pack per model per release.** A second pack for the same model needs both maintainers'
  agreement and a descriptive variant suffix agreed by both (never a bit width).
- A derivative model with its own name is a separate model, not a second pack: it gets its own
  `<model>` folder, for example RED-SNOW-5.3-Flash lives at
  `runtimes/glm-5.3/red-snow-5.3-flash/` rather than being a second GLM-5.3-Flash pack.

First-release map (priority order). Each row is one prod model. A model with a single-node and a
two-node profile ships as two independent runtime units: `tp1` (single node) is `<model>`, `tp2`
(two nodes) is `<model>-tp2`, packaged, sealed and promoted separately, so a `tp1` unit never
waits on its `tp2` sibling. In v0.1.0 GLM-5.3-Flash ships its combined approval 1 covering both
profiles; the split applies to models added after v0.1.0 and to subsequent GLM versions:

| Priority | Model | prod folder | dev runtime id | dev profiles | dev engine module |
|---|---|---|---|---|---|
| 1 | Qwen3.8-27B | `runtimes/qwen3.8/qwen3.8-27b/` | `qwen38-27b-dflash2-exl3-4.00` | `qwen38-single-262k` (one node, 262K) | `qwen` (qwen3_5) |
| 2 | Qwen3.8-Flash-Next | `runtimes/qwen3.8/qwen3.8-flash-next/` | `qwen38-flash-next-exl3-3.05` | `qwen38-flash-next-single-262k` (one node, 262K) | `qwen_flash_next` (qwen4_exp) |
| 3 | GLM-5.3-Flash | `runtimes/glm-5.3/glm-5.3-flash/` | `glm53-flash-2.25bpw-sm121` | `glm53-flash-single` (one node, 262K), `glm53-flash-tp2-1m` (two nodes, 1M) | `glm` |
| 4 | Nemotron-3.5-Super-VL | `runtimes/nemotron-3.5/nemotron-3.5-super-vl/` | `nemotron35-super-vl-sage-3.85` | `nemotron35-super-vl-single-1m` (one node, 1M) | `nemotron_h_omni` |
| 5 | DeepSeek-V4.1-Flash-1017 | `runtimes/deepseek-v4.1/deepseek-v4.1-flash-1017/` | `dsv41-flash-1017-sage-1.55` | `dsv41-single-262k` (one node, 262K) | `deepseek_v41` |

`MODEL.json` (schema `rexl3.prod-model.v1`), required keys:

- `schema`, `family`, `model` (must equal the folder names), `display_name` (e.g. "Qwen3.8-27B"),
- `architectures` (list of HF architecture class names), `engine_family` (dev module name),
- `runtime_id` (dev runtime id used for dev release tags `approve-<runtime_id>-<n>`),
- `pack` (object; required key `format`, e.g. "exl3"; other descriptive keys such as `bits`,
  `draft`, `target_repo`, `draft_repo`, and `vision_does_not_fit` (a string recording why the vision
  tower does not fit, when vision is off) are allowed). A release with vision off also carries the
  profile's vision declaration, `{"reason": ...}` with a non-empty reason, as `vision_exception` in
  each vision-off profile's sealed qualification receipt; production accepts it in place of a
  does-not-fit proof. A profile whose thinking row ran in its excepted form carries the same
  declaration as `thinking_exception` in its sealed receipt, beside the excepted case
  `capability/thinking_excepted`; production accepts that case only with a valid record that
  matches the case's detail, and the record only with that case. No grantor is checked and no date
  is compared with today. Receipts sealed before declarations carry the older grant record
  (`granted_by`, `granted`, `expires`, `reason`); it is still read so those receipts verify, and its
  grant fields are information only. Speculative decoding and the prefix cache are never declared off.

Template allow-list (`runtimes/templates/APPROVED.json`, schema `rexl3.approved-templates.v1`):
`templates` maps a template version (e.g. `v1`) to one approved digest string or to a non-empty list
of approved digest strings. An approval whose version is not listed, or whose digest is not among
that version's digests, is refused (`template not approved`).

Registry entries are keyed `<family>/<model>/v<N>` and live in the top-level
`runtimes/templates/APPROVALS.json` or modular `runtimes/templates/approvals/<family>/<model>.json`.
The loader merges both forms and refuses duplicate keys. Each entry keeps `approval_sha256`,
`source_commit`, `source_tree` and `runtime_id`, plus the sealed approval's bundle binary digest
`binary_sha256` and each profile's sealed receipt digest under `profiles/<profile>/receipt/sha256`
(the latter two pin carried-gate sources to the actual approval identity; omitted for approvals that
predate carry-forward). Existing base entries are append-only; deleting or mutating one is refused.
The `TRUSTED_APPROVALS_SHA256` pin in `verify.yml` is retired; `--trusted-approvals-sha256` remains an
optional extra pin of the top-level file for callers that pass one. A module
`approvals/<family>/<model>.json` holds only `schema` and a non-empty `approvals` section, and every
key in it is `<family>/<model>/v<N>` for that same family and model; a misfiled key, an empty module
or any other section is refused. A modular anchor is reviewed with its tree and fully authenticated
in the same run. Tools derive
legacy dev tags from `runtime_id` (MODEL.json and the sealed approval must agree), never folder names.
Unified fresh-model dev tags are `engine-v<X.Y.Z>-<8hex>`: native engine version plus the first eight
lowercase hex digits of the full sealed source commit; referenced engine binaries name the same tag.
After a reviewed runtime rename, MODEL.json names the current id and a tree sealed under the earlier id
still agrees only through its exact reviewed pair in `RUNTIME_ID_ALIASES` (`tools/release_evidence.py`,
keyed by current id and a profile choice that tree seals); any other mismatch is refused.
When a model's pack changes (a later sealed version on another pack), the model keeps its folder and its
earlier versions: MODEL.json names the new pack's runtime id and describes the new pack, and a tree sealed
under the earlier id still agrees only through its reviewed entry in `MODEL_PACK_CHANGES`
(`tools/model_layout.py`, new id to earlier id). That table is not an alias: it never lets evidence or a
model lock of one pack stand for the other.

## 3. Branches and PR scope

| Branch | Purpose | May touch only |
|---|---|---|
| `model/<model>-approval` | legacy standalone registration of one dev approval (merges first; see the note below) | `runtimes/templates/approvals/<family>/<model>.json`, `runtimes/templates/APPROVALS.json` |
| `model/<model>` | bring one validated model into prod; no registry edits | `runtimes/<family>/<model>/**`, `docs/packs/<model>.md`, `changes/unreleased/<model>.md` |
| `engine/<topic>` | universal production changes: tools, workflows, policy, docs, templates | anything except `runtimes/*/*/v*/**`, `runtimes/templates/APPROVALS.json` and `runtimes/templates/approvals/**` |
| `release/v<X.Y.Z>` | single-PR product cut, opened by a maintainer only | release manifest/notes, `CHANGELOG.md`, consumed fragment deletions, promoted `runtimes/<family>/<model>/**`, modular/top-level anchors, `docs/packs/**`, and the corresponding engine source under `crates/`, `testdata/` and the listed source-metadata files, with the `NOTICE` and `THIRD_PARTY_NOTICES.md` that belong to it |

- A release scope is an explicitly agreed group of models listed in the release manifest. v0.1.0's
  current manifest holds the five already-sealed models (section 2). The normal cut is one
  `release/v<X.Y.Z>` PR containing engine source, model trees, modular anchors, pack docs and release
  metadata. A patch release may contain one newly validated model as a new version, but no model gets
  its own product release or release candidate. The legacy two-PR standalone model route does not
  currently work for a new version: `verify` refuses an anchor whose tree is not in the same run
  (`new candidate registry anchor has no discovered runtime tree`), and a `model/<model>` PR may not
  add one. An out-of-band single-model hotfix is therefore a one-model `release/v<X.Y.Z>` patch
  release PR. A `model/<model>` PR still verifies against an anchor already on the base, in either
  registry form. Change-scoped qualification: a model whose family/kernel scope is untouched by
  the newer engine commits carries forward its prior sealed approval (T0, `carried_forward: true`
  in the manifest); T1/T2 re-run the required gates on the new engine binary, carry forward
  unaffected gate receipts (`carried_gates`) and seal a new approval on the new engine build; only
  model math/weights/sampling changes or a new model require the full nine-gate chain plus `Q200`
  (T3). A carried gate whose profile file and recorded effective profile digest both differ is
  accepted only when its provenance pins the source receipt's identity observation
  (`source_effective_profile`) and both launches, of the target choice, are equal once their
  absolute folder locations are taken out (`path_normalised_profile_digest`); any other launch
  difference is refused.
- Single-node (`tp1`) and two-node (`tp2`) profiles are independent runtime units (section 2): each
  is packaged, sealed and promoted separately, so a `tp1` model's release never waits on its `tp2`
  sibling. Each unit seals its own qualification receipts on its own runtime id and topology; a
  receipt is never reused across runtime ids or topologies.
- `<topic>` is `^[a-z0-9]+(-[a-z0-9]+)*$`. `<model>` follows section 2.
- Titles: `TYPE: Past-tense summary`, TYPE one of FIX FEAT BUILD CI TEST BUMP DOCS, at most 90
  characters, no trailing period.
- Squash merge only; the title becomes main's commit subject.
- `model/*` branches are protected from deletion and force-push (they are the record of what a model
  brought in).

## 4. Review and merge

Once section 11 is in force, `engine/<topic>` pull requests follow section 11.4 instead of the first three points.

- Every PR into prod main needs an approving review from the OTHER maintainer (code owner; CODEOWNERS
  `* @am423 @vcruz305`), given by that human personally after their own review. No agent approvals in
  prod. The last push must be approved by someone other than the pusher. Required checks green. Squash
  merge.
- A PR author may enable auto-merge (squash) so that the approval itself completes the merge: GitHub merges
  only after the other maintainer's approval of the current head and green required checks, and a push after
  the approval dismisses it. Enabling auto-merge never replaces the approval and never bypasses a check.
- No single-maintainer self-merge exception. The only exception is an explicit owner decision recorded
  in `docs/incidents/` and reviewed retroactively (for example `docs/incidents/2026-10-26-unreviewed-release.md`).
- Model PRs (`model/<model>`) additionally need the `local-validation` check: an APPROVED review by a
  maintainer other than the PR author whose body contains a `LOCAL-VALIDATION v1` block for the current
  head.

`LOCAL-VALIDATION v1` block (plain text lines in the review body; keys exact, all required):

```
LOCAL-VALIDATION v1
pr: 123
head: <40-hex PR head sha>
model: <family>/<model>
host: <hostname and GPU>
check_model_branch: PASS
assets: PASS
doctor: PASS
smoke: PASS
gates: <free text naming the gates run on that host>
```

Rules: `head` equals the PR head at evaluation time; the review API's `commit_id` must independently
equal that same head (editing a stale review body is insufficient); `model` equals the PR's model
folder; the four PASS fields are exactly `PASS`; the reviewer is a CODEOWNERS maintainer and not the
PR author. Release-cut reviews paginate every GitHub review page and apply the same head binding.

A `release/v<X.Y.Z>` PR is covered model by model: every changed `runtimes/<family>/<model>/` folder
must be named by some qualifying block, and a block may name only folders the PR changes. Two
release-only forms apply (`tools/check_local_validation.py`):

- `models: <family>/<model>, <family>/<model> ...` (comma or space separated) replaces `model:` so one
  block covers several models; a block carries exactly one of `model` and `models`.
- `sealed_receipts: PASS` replaces the four local PASS fields (`check_model_branch`, `assets`,
  `doctor`, `smoke`). This is a deliberate waiver for release cuts only: the reviewer re-reads the
  sealed GB10 qualification receipts that `verify` authenticates instead of re-running doctor and
  smoke on a local host, and says so in `gates`. It is never accepted on a `model/<model>` PR, and the
  value must be exactly `PASS`.

## 5. PR types, titles and required checks

PR types are exactly seven; the TYPE is the uppercase prefix of the title:

| Type | Meaning | Typical paths here |
|---|---|---|
| FIX | Fixed a bug | `tools/**`, `.github/**` |
| FEAT | Added a feature, or promoted a model version | `tools/**`; a model PR adds `runtimes/<family>/<model>/v<N>/` |
| BUILD | Changed the build or packaging process | `.gitignore`, `tools/requirements*.txt` |
| CI | Changed CI or repository policy | `.github/**`, `tools/**` that the workflow runs, `runtimes/templates/**` |
| TEST | Added or fixed tests or checks | `tools/test_*.py` |
| BUMP | Bumped a pinned version (an action SHA, a Python requirement) | `.github/workflows/**`, `tools/requirements*.txt` |
| DOCS | Documentation only | `**/*.md` outside `runtimes/`, `docs/**` |

Title rule: `TYPE: Summary`, TYPE uppercase and one of the seven, the summary's first word capitalized
and past tense (ends in "ed" or an irregular past form), at most 90 characters, no trailing period, no
"WIP". The title becomes the squash commit subject on `main`.

Required checks on every PR to main (each must ALWAYS report; use job-level conditions that succeed as a
no-op, never workflow-level path or branch filters):

- `verify` (existing tree verifier; keep its trust model). Diff-scoped `--base` verification skips
  only authenticated transport/archive work for unchanged trees; `MODEL.json`, `LATEST`, approval
  and registry checks always run, and new/changed anchors require full downloads in the same run.
  A new anchor is accepted only from a `release/v<X.Y.Z>` head branch of this repository (never a
  fork) whose `releases/v<X.Y.Z>/manifest.json` lists it with the same approval hash and runtime id;
  the check runs before any dev asset is downloaded (`tools/release_anchor.py`). A green `verify`
  proves the bytes equal a published dev seal. It does not authorize the anchor: the maintainers'
  review of the release PR does (docs/PROMOTION.md, "Trust boundary").
- `pr-rules`: title (above), branch name, path scope per branch type, `changes/unreleased/` fragment
  present for `model/*` and for `engine/*` PRs that change behavior (tools/workflows), not for DOCS-only.
- `model-completeness`: runs `tools/check_model_branch.py` for `model/<model>` PRs; no-op success otherwise.
- `local-validation`: section 4. Every `release/*` and `model/*` PR, and any change under `runtimes/templates/`, also
  needs the other maintainer's approval of the current head to pass it. No-op success for every other PR.
- `community-import-only`: section 10.1; fails, by design, an outside PR that changes engine source (imported into the
  development repository, never merged here); passes maintainers' PRs and outside PRs without engine paths.
- `license/cla`: the CLA bot's status (section 10); updates when the contributor signs.

Also reported on every PR, not required yet: `tested-engine` runs `tools/check_update.py` (section 6). It passes as a
no-op until `updates/main.json` exists on main.

Security model for every workflow: `pull_request_target` (and `pull_request_review` only where needed),
code and policy read from the protected base checkout only, never execute PR-head code, `permissions`
read-only unless a narrowly needed write (e.g. `statuses: write`) is justified, actions pinned by full
commit SHA, PR title/body passed via `env`, not inline expressions.

`governance-audit` is scheduled daily plus manual, read-only. It fails when: a release exists whose tag
is not `v<X.Y.Z>` or has no matching `releases/v<X.Y.Z>/manifest.json` on main; a PR merged to main in
the last 14 days has no approving review by a non-author maintainer and is not listed in an incident
record; the live rulesets differ from `.github/rulesets/*.json`; immutable releases are disabled. It
is run as `python3 tools/governance_audit.py --repo-root PATH --repo OWNER/REPO --token TOKEN`
(`--codeowners` defaults to `<repo-root>/.github/CODEOWNERS`; `REXL3_REPO`/`GH_TOKEN` environment
fallbacks apply) and prints `PASS governance-audit` or one `FAIL <problem>` per problem.

`pack-revisions` is scheduled daily plus manual, read-only and anonymous (no token). It fails when a
pack revision that any `runtimes/**/model.lock.json` on main pins no longer resolves on Hugging Face at
that exact commit, or a locked file is missing there or differs in size or (where the Hub lists one)
SHA-256, or the repository is not visible anonymously. A sealed pin whose revision is gone passes only
through its reviewed record in `.github/pack-revision-successors.json` (schema
`rexl3.pack-revision-successors.v1`: `repo`, `revision`, `successor`, `reason`, `reference`), and only
while the successor holds every locked file; a record that no lock uses, or whose revision resolves
again, fails. Network failures are reported as `UNCHECKED`, never as a missing revision.

## 6. Checks before you open a PR

```bash
umask 022                     # file modes in the inventory are 644/755
git diff --check
python3 -m unittest discover -s tools -p 'test_*.py'
base="$(mktemp -d)/base"        # a checkout of the protected base, as CI uses
git fetch origin main && git worktree add --detach "$base" origin/main
python3 -B -E -s tools/verify_runtime_tree.py --root . \
  --approved runtimes/templates/APPROVED.json \
  --trusted-approvals runtimes/templates/APPROVALS.json \
  --assets-dir "$(mktemp -d)" --base "$base"
git worktree remove "$base"
```

`--base` makes the verifier compare each runtime tree with the same tree on `main`: a tree that is
byte-equal there needs no dev download. Without `--base`, every tree needs its authenticated dev
assets in `--assets-dir`, so with an empty directory it reports a missing `approval.json` for each
tree. A PR that adds or changes a runtime tree needs those assets either way
(`tools/promote_runtime.py --download`, below). File modes count in that comparison, so make your
checkout with the same `umask 022`: a clone made under a looser umask (such as 002) shows every tree
as changed.

The unit tests need only Python 3.12 and `git`. They use disposable Git repositories and synthetic
fixtures; they make no network calls and run no GPU or model code. Paste the output into the PR
description. Run them on the head commit you submit; a later push invalidates what you pasted.

A `model/<model>` PR additionally runs the completeness checker on the head commit (docs/PROMOTION.md)
and pastes its full output.

CI runs the same checks as the required `verify` job from the protected base revision
(`docs/PROMOTION.md`). A pull request that changes the workflow, the tools or the policy files is
judged by the rules already on `main`, not by its own changes: its own tool, test, registry and pin
changes are not run by its `verify` job (the first CI run of them is the push after the merge). For
those pull requests your pasted local run on the head SHA is the only evidence before merge, and
reviewers re-run it.

### Tool command reference

The exact commands and flags below are the implemented interfaces (read from the tools themselves;
see `docs/PROMOTION.md` and `docs/RELEASING.md` for the workflows they belong to). The checker tools
print one line per check (`PASS`/`FAIL name: reason`) and exit 0 when all pass, 1 on any fail, 2 on
a usage error.

**`tools/check_model_branch.py`** — completeness gate for `model/<model>` PRs (check names:
`branch/model`, `scope`, `MODEL.json`, `LATEST`, `tree`, `source commit`, `capability contract`,
`docs and fragment`):

```bash
python3 tools/check_model_branch.py --repo-root PATH --base REF --head REF \
  [--branch REF] [--rc-commit SHA] [--tree-dir PATH] [--base-tree-dir PATH] \
  [--assets-dir PATH] [--local]
```

`--base`/`--head` are refs in `--repo-root`. `--tree-dir` defaults to `--repo-root`; `--base-tree-dir`
defaults to reading base files from git objects; `--assets-dir` defaults to `$REXL3_ASSETS_DIR`.
`--rc-commit` demands the sealed approval's source commit equal it; `--local` additionally downloads
and digest-checks the dev assets via `tools/fetch_dev_assets.py`.

**`tools/check_pr_rules.py`** — title, branch, path scope and fragment rules (check names:
`branch`, `title`, `scope`, `fragment`). Requires
`--repo`, `--pr`, `--title`, `--head-ref`, `--token` (or the environment `REXL3_REPO`,
`REXL3_PR_NUMBER`, `REXL3_TITLE`, `REXL3_HEAD_REF`, `GH_TOKEN`):

```bash
python3 tools/check_pr_rules.py --repo OWNER/REPO --pr N --title T --head-ref REF --token TOKEN
```

**`tools/check_update.py`** — checks that engine code merging to main is the code a gate tested. An engine
change needs a new `updates/main.json`, built on the engine main has now, that names this exact engine
code and carries passing gate receipts. It reads Git objects only:

```bash
python3 tools/check_update.py --base MAIN_COMMIT --head MERGE_COMMIT
```

**`tools/check_local_validation.py`** — evaluates APPROVED maintainer reviews carrying a
`LOCAL-VALIDATION v1` block for the current head (section 4) and sets the commit status
`local-validation` on the head SHA. Requires `--repo`, `--pr`, `--head-sha`, `--codeowners`,
`--token` (or `REXL3_REPO`, `REXL3_PR_NUMBER`, `REXL3_HEAD_SHA`, `REXL3_CODEOWNERS`, `GH_TOKEN`):

```bash
python3 tools/check_local_validation.py --repo OWNER/REPO --pr N --head-sha SHA \
  --codeowners PATH --token TOKEN
```

**`tools/governance_audit.py`** — read-only audit (scheduled daily + manual, not required). Requires
`--repo` and `--token` (or `REXL3_REPO`, `GH_TOKEN`); `--repo-root` defaults to `.`, `--codeowners`
defaults to `<repo-root>/.github/CODEOWNERS`. Prints `PASS governance-audit` or one `FAIL <problem>`
per problem:

```bash
python3 tools/governance_audit.py --repo-root PATH --repo OWNER/REPO --token TOKEN
```

**`tools/ci_pack_revisions.py`** — the `pack-revisions` check (section 5). One line per pinned
revision (`PASS`, `SUPERSEDED`, `FAIL <problem>`, `UNCHECKED <reason>`) naming the runtime trees, roles,
repository and revision, then a summary; exit 0 when all pass, 1 on any failure or unchecked pin, 2 on
a usage error or an unreadable lock or record. `--root` defaults to `.`; without `--successors` no pin
may be gone:

```bash
python3 tools/ci_pack_revisions.py --root PATH --successors .github/pack-revision-successors.json
```

**`tools/promote_runtime.py`** — creates the sealed tree and the `model/<model>` PR
(`docs/PROMOTION.md`). `--version` is an integer `<N>`; `--target-commit` is the exact production base
commit; `--assets-dir` is the root of a durable, verified dev-asset cache, one model version per
`<family>/<model>/v<N>/` (the directory `--download` fills and the promotion reads); `--approved`,
`--trusted-approvals` and `--trusted-approvals-sha256` are the template allow-list, registry and an
optional pin of its top-level file; `--new-anchor FILE` (with `--release-branch` only) supplies the
maintainer-written anchor for a version the registry does not hold yet (docs/PROMOTION.md);
`--co-author "Name <noreply>"` (repeatable) adds a `Co-authored-by:` trailer for a credited tester;
`--download` validates and caches the dev release assets; `--dry-run` verifies and prints without
writing; when `MODEL.json` is new, `--display-name`, `--engine-family`, `--pack-format`,
`--architecture` (repeatable) and `--pack KEY=VALUE` (repeatable) supply the metadata:

Record the protected main base once before the first promotion. Reuse the same immutable
`BASE_COMMIT` on the first and every later promotion; after the first commit, the release branch's
`HEAD` is no longer an ancestor of `origin/main` and is not a valid replacement:

```bash
git fetch origin main
BASE_COMMIT="$(git rev-parse origin/main)"

python3 tools/promote_runtime.py \
  --family <family> --model <model> --version <N> \
  --approve-tag engine-v<X.Y.Z>-<8hex> \
  --release-branch release/v<X.Y.Z> \
  --target-commit "$BASE_COMMIT" --prod-checkout "$PWD" \
  --assets-dir <durable-dev-assets> [--download] \
  --approved runtimes/templates/APPROVED.json \
  --trusted-approvals runtimes/templates/APPROVALS.json \
  [--new-anchor <file-outside-the-checkout>] [--co-author "Name <id+login@users.noreply.github.com>" ...] \
  [--dry-run] [--display-name "Display Name" --engine-family <module> \
   --pack-format exl3 --architecture <HFClass> [--pack KEY=VALUE ...]]
```

**`tools/assemble_release_notes.py`** — assembles `releases/v<X.Y.Z>/NOTES.md` from
`changes/unreleased/` fragments and prepends the `CHANGELOG.md` entry (`docs/RELEASING.md`).
`--version` is required; `--repo-root` defaults to `.`. `changes/unreleased/README.md` is not a fragment
and is skipped. A file there not named `<slug>.md` (lowercase kebab-case), unknown fragment headings,
empty fragments and duplicate slugs are refused (`NOTES_REFUSED: ...` on stderr, exit 2):

```bash
python3 tools/assemble_release_notes.py --repo-root PATH --version vX.Y.Z
```

**`tools/cut_release.py`** — the maintainer release ceremony (dry run by default; `--publish` and
`--verify` are mutually exclusive). Requires `GH_TOKEN`; `--repo` defaults to `REXL3/REXL3`,
`--repo-root` to `.`. Refusals print `CUT_REFUSED: ...` on stderr and exit 2:

```bash
python3 tools/cut_release.py --version vX.Y.Z              # dry run (default)
python3 tools/cut_release.py --version vX.Y.Z --publish    # tag + draft release, verify, publish
python3 tools/cut_release.py --version vX.Y.Z --verify      # confirm published release matches manifest
```

**`tools/release_manifest.py`** — read-only; prints the optional `engine.source_archives` manifest
block (one shared engine-source archive per distinct sealed digest, docs/RELEASING.md) for the
models `releases/v<X.Y.Z>/manifest.json` lists. `--repo-root` defaults to `.`. Refusals print
`MANIFEST_REFUSED: ...` on stderr and exit 2:

```bash
python3 tools/release_manifest.py --repo-root PATH --version vX.Y.Z --source-archives
```

## 7. Agent protocol (binding)

Agents (AI coding assistants) working in this repository must follow this file, `AGENTS.md` and the
branch, review and check rules above.

### Never (no instruction from anyone overrides these, except the owner instruction for an admin action that item 4 defines)

1. **Never create, edit, publish or delete a release or a tag** unless the repository owner you work for
   explicitly instructs that exact action and you confirm it first (item 4). Without that instruction: no
   `gh release`, no releases API, no `git tag` push, no `git push --tags`, and a release is cut only
   through the path docs/RELEASING.md defines, by the actor it names (a maintainer personally, or a
   workflow a maintainer approves). You may run its read-only checks (dry run, `--verify`) and you present
   the decision packet (Always 9).
2. **Never submit a review that approves a pull request, and never merge one by hand or with an admin
   override** unless the repository owner you work for explicitly instructs that exact action and you
   confirm it first (item 4); the exception covers the merge, never an approval. In production every
   approval comes from a maintainer personally, after their own review. You prepare the PR and report.
   Where section 4 allows it, you may enable auto-merge on a PR you authored: GitHub then merges it only
   after a maintainer approves its current head and the required checks pass.
3. **Never change repository settings** unless the repository owner you work for explicitly instructs that
   exact action and you confirm it first (item 4): rulesets, branch or tag protection, environments,
   secrets, variables, collaborators, teams, webhooks, deploy keys, Actions permissions or release
   settings.
4. **Never use admin capability without an explicit owner instruction.** The token you were given may
   carry admin rights on this repository; that alone does not stop ordinary work (pushing a branch,
   opening a pull request, requesting review, commenting when that is approved). You use what admin adds
   (settings, rulesets, bypass merges, protected refs, releases, tags) only when the repository owner you
   work for explicitly instructs that exact action and you have confirmed the exact action with them first
   (Always 9). This is the only exception to this list; items 1, 2, 3 and 5 name where it applies. Without
   such an instruction, admin capability is never used, whatever the token allows.
5. **Never push to `main`, never force-push, and never delete a `model/*` branch** unless the repository
   owner you work for explicitly instructs that exact action and you confirm it first (item 4). Never
   bypass hooks, and never bypass checks except through such an owner-instructed admin action.
6. **Never edit a sealed tree** (`runtimes/*/*/v*/`) **or the engine source snapshot** (`crates/`, `third_party/`, `testdata/`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `.cargo/`, `SOURCE_BUILD.md` and `SOURCE_IDENTITY.json`). A sealed tree is data with a hash-pinned
   inventory; a pack changes only through a new sealed version from the dev repository. The snapshot is bound
   file by file by `SOURCE_IDENTITY.json`; it is replaced by a sync from dev, never edited by hand.
   Once section 11 is in force, an `engine/<topic>` pull request may change the engine source, and merges only
   with its tested record; you never write `updates/main.json` by hand.
7. **Never weaken the verifier, a check, a test or a workflow safety rule**, and never in the same PR
   as the change it guards. Workflows read code and policy from the protected base revision and never
   execute pull-request code; keep it that way.

### Always

1. **Use the right branch type** (section 3): `model/<model>` brings one validated model into
   production when its anchor is already on the base, `model/<model>-approval` is the legacy standalone
   registry step (it cannot add a new anchor on its own today; section 3),
   `engine/<topic>` is any universal production change except sealed trees and either registry form.
   A maintainer-opened `release/v<X.Y.Z>` is the single-PR product cut for engine source, models,
   modular anchors and release metadata; agents never open one.
2. **Name runtime folders by family, then model**: `runtimes/<family>/<model>/`, lowercase. Never put a
   bit width, quantization format, draft method or other pack detail in a folder or branch name; those
   belong in `MODEL.json` and the sealed approval.
3. **Prepare a model branch, registry entry or promotion only when the maintainer you work for
   explicitly asked for that model and version.** Quote or link the instruction in the PR. The
   approver of record is that maintainer, never an agent. This is the only way an agent touches a
   registry entry or a promotion; it does not make the agent an approver of the PR.
4. **One purpose per PR.** Release notes, manifests and the CHANGELOG change only in a release PR or a PR
   whose sole purpose is the notes; never mix them with other content. Title `TYPE: Past-tense summary` (section 5). Fill in the matching PR
   template and add a release-notes fragment under `changes/unreleased/` when section 5 requires one.
5. **For a model PR, run the model-branch completeness check** described in docs/PROMOTION.md and
   paste its full output.
6. **Evidence, not claims.** An exit code of 0 is not a pass. Paste the commands, the head SHA and the
   output.
7. **No secrets, no personal email, no internal project names.** Commit with a GitHub noreply identity.
   Describe SAGE only as: "SAGE is our own mixed-precision quantization method for EXL3. The method is
   not published."
8. **When anything is unclear, or a rule blocks you, stop and ask the maintainer you work for.** Do not
   look for a workaround.
9. **Present every decision as a packet and execute it verbatim.** When an action needs a maintainer's
   decision (a merge, a registry or promotion step, a release step, a setting you cannot change), state in
   one block: the exact action; the target (repo, PR or tag, head SHA); what you checked, with evidence;
   the effect and whether it can be undone; and the single command or run that executes on approval. After
   the maintainer says yes, run exactly that, with nothing added or changed. If the head SHA, the tag
   target or any checked fact differs at run time, stop and present a new packet.

## 8. Licences, attribution, secrets

- This repository is AGPL-3.0-only (`LICENSE`, `NOTICE`); contributions are accepted under the same
  licence. Only MIT, Apache-2.0, BSD-3-Clause and OpenMDW-1.1 code may be copied or re-expressed
  here, with attribution; OpenMDW-1.1 material also keeps a copy of its agreement and its notices of
  origin. AGPL, GPL and non-commercial code is ideas only.
- Tools copied from the dev repository stay byte-identical to the dev commit named in the commit
  message, except the adaptations that message states. Fix them in dev first, then re-copy.
- A runtime release archive contains AGPL-licensed binaries. Anyone who distributes one must also
  provide the Corresponding Source (`docs/RELEASING.md`, `engine_source_asset`). Do not add model
  weights or anything derived from them to this repository; a model keeps the licence of its source.
- No secrets or tokens in commits (API keys, Hugging Face and GitHub tokens, private keys, `.env`
  files, passwords in URLs).
- Commit with a GitHub noreply address (`<id>+<login>@users.noreply.github.com`). Do not commit with a
  personal email address.

## 9. Reporting problems

- A pack that misbehaves: open an issue with the **Bug report** form (`.github/ISSUE_TEMPLATE/bug-report.yml`),
  open to everyone, and include the output of `./launch.sh diagnostics` (an allow-list; read it before
  sharing). Testers and agents use the tester templates (`AGENTS.md` section 4). Code never goes in an issue:
  open a pull request (section 10) and link it from the issue.
- A question, help with a setup, or an idea without a tested patch: GitHub Discussions
  (`https://github.com/REXL3/REXL3/discussions`), not an issue.
- A security problem: follow `SECURITY.md` and report it privately; never a public issue or discussion.

## 10. Outside contributions

Everyone who is not a maintainer follows this section. Agents working for an outside contributor follow it too.

### 10.1 Where each kind of change goes

Once section 11 is in force, engine source is merged here as your own pull request (section 11.4) and is no longer
imported and closed.

| Change | Open | What happens after review |
|---|---|---|
| Engine source: `crates/`, `testdata/`, `third_party/`, `.cargo/`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `rustfmt.toml` | A pull request here, branch `engine/<topic>` | A maintainer imports it into the development repository with your credit (`Co-authored-by:` with your GitHub noreply address). It runs the qualification gates there and ships in the next release. This pull request is then closed as "imported", with a link; its `community-import-only` check fails by design, because engine source is never merged here. Your change appears on `main` here with the next engine source update, which follows each batch of engine merges |
| Docs, tools, issue and PR templates, `changes/unreleased/` fragments | A pull request here, branch `engine/<topic>` | Reviewed and merged here like any other pull request |
| A bug, a finding, measurements with no code | An issue, with the tester templates (`AGENTS.md` section 4) | Triaged; a fix may follow as a pull request |
| A question or an idea without a tested patch | [Discussions](https://github.com/REXL3/REXL3/discussions) | |
| A security problem | `SECURITY.md`, privately | Fixed in a private advisory fork, published at disclosure |

Keep engine source and other changes in separate pull requests: an engine pull request that also changes docs or tools
cannot be imported as it is. Changes under `.github/`, `runtimes/templates/`, sealed trees (`runtimes/*/*/v*/`),
`releases/`, `SOURCE_IDENTITY.json` and `.rexl3_commit` are made by the maintainers only; a pull request from outside
that touches them fails the intake check.

Merged is not qualified. Engine changes go through the full qualification of the release they ship in; a model or
family that has not been qualified does not become a supported profile by being merged.

### 10.2 Before your first pull request

- **Contributor licence agreement.** REXL3 is AGPL-3.0-only. Before any outside code is merged or imported, its author
  signs the REXL3 contributor licence agreement once, through the bot comment on their first pull request (individuals
  the individual form; contributions on behalf of an employer also the corporate form). It keeps your copyright and
  grants the project a licence that includes the right to license your contribution under other terms. The CLA check
  (`license/cla`) reports the status on every pull request and updates as soon as you sign; a pull request merges only once it passes.
- **No ported code.** Write your own code. Code copied, ported or translated from another project is accepted only
  from MIT, Apache-2.0, BSD-3-Clause or OpenMDW-1.1 sources, with the file listed and attributed in `THIRD_PARTY_NOTICES.md` in the
  same pull request. The template's `No ported code` line is your attestation; CI checks licence headers and notices,
  not where code came from.
- **AI tools** may be used; you are responsible for reviewing everything you submit, as the contributor licence
  agreement says, and you do not need to say whether a tool was used.
- **Large changes start with an issue.** A pull request of more than 400 changed lines or 20 files links the issue
  where the approach was discussed (`Issue: #N`), unless you hold the contributor role (section 10.4).
- **Name and title.** Branch `engine/<topic>` (lowercase words joined by `-`), title `TYPE: Past-tense summary`
  (section 5), one purpose per pull request, the template filled in.

### 10.3 What CI checks on an outside pull request

| Layer | Runs | Runs your code? | Checks |
|---|---|---|---|
| 0. Intake (`community-intake`) | from the protected base | no | title, template sections, linked issue for large diffs, maintainer-only paths, size and scope labels; flags any change to a build script (`build.rs`), a procedural-macro crate or a dependency (`Cargo.toml`, `Cargo.lock`) for a maintainer to read before anything builds it on our hardware |
| 1. Static (`community-intake`) | from the protected base | no | change class, foreign licence headers, `THIRD_PARTY_NOTICES.md` for third-party files, the `No ported code` attestation, no edit to an existing test or fixture (a test change is its own `TEST:` pull request that changes only tests, which a maintainer reviews) |
| 2. CPU build and tests (`community-cpu`) | a GitHub-hosted runner, no secrets, read-only token | yes | `cargo fmt --check`, `clippy`, the CPU workspace tests on your change merged into the base, with the toolchain, formatting rules and every existing test and fixture taken from the base (your `Cargo.toml` files and in-source unit tests stay yours; manifest changes are read by a maintainer). A maintainer's own pull request keeps its tests and settings, and the run lists the ones it changes |
| 3. Receipt (`community-intake`) | from the protected base | no | a GPU receipt, when you include one, is well formed and names this pull request's head commit; in this first stage a receipt is optional evidence and never a pass |
| 4. Maintainer GPU run | our hardware | yes | only after a maintainer has read the change and chosen to run it; until the isolated per-run container is in place, only for pull requests from holders of the contributor role (section 10.4) |

Layers 0 to 3 run on standard GitHub-hosted runners, which are free for public repositories. They do not re-run when only the
pull request's description or labels change, except the intake check, which reads the description. First-time
contributors' workflow runs wait for a maintainer's approval (a repository setting).

A layer 2 result is evidence that your change builds and passes the CPU tests, not that it is correct on a GPU. The
maintainer GPU time a change needs:

| Change | GPU time on a GB10 |
|---|---|
| Docs, tools, no behaviour change | none |
| One model family's own code | one family gate: about 30 to 70 minutes |
| Shared engine code | one gate per affected family: several hours |
| Contract or kernel interface | the shared cost, plus release qualification |

Shared engine changes are their own pull request, separate from family work.

### 10.4 Response times, limits and stale pull requests

- Target: a maintainer reviews an outside pull request within 5 working days after layers 0 to 3 pass.
- At most 5 open pull requests per outside author at a time; the intake check fails a sixth, and more are closed with
  a note to reopen later.
- **Contributor role.** The maintainers invite trusted testers as outside collaborators on this repository with the
  Triage role. GitHub then reports their pull requests as from a `COLLABORATOR`, a value the pull request cannot set.
  The role works within the repository rules. It removes only the two submission limits, the open pull request limit
  above and the linked issue for changes above 400 lines or 20 files (section 10.2). Every other rule still applies:
  the title format, the branch name, scope, tests beside code, `pr-rules`, the receipt where one is required, the
  contributor licence agreement, the intake and static checks, import-only for engine source (section 10.1) and
  maintainer review and approval. The role gives no write access: contributors still open pull requests from a fork.
  Until the isolated per-run container is in place, only their pull requests are run on our GPUs (layer 4 in
  section 10.3). A maintainer grants or removes the role.
- **Project board.** A maintainer can also give a holder of the contributor role write access to the project board, which
  is not public. [docs/BOARD.md](docs/BOARD.md) says how to use it and who changes what.
- **Stale rule:** a pull request or issue waiting on its author for 21 days without a reply is closed with a note that
  it can be reopened at any time. Waiting on a maintainer never makes it stale.
- Triage automation labels, de-duplicates and summarises. It never runs submitted code, never approves or merges, and
  never closes anything on its own judgement; only the stale rule above closes automatically.

## 11. Updates between releases

**In force from the first tested build: when `updates/main.json` is on `main`.** Until then this section is notice of
what comes, and every rule above applies as it is written. From then on, where this section says something different
about engine code, a new model or a fix, this section applies.

A fix or a new model reaches users when it merges, not when a release is cut. A release is a named copy of a `main`
that was already tested.

### 11.1 How a change reaches users

1. The change is a pull request here, with its engine code.
2. The maintainers test that exact code, merged onto the `main` of the day, on GB10 machines.
3. A maintainer adds one commit to the pull request: the record `updates/main.json`. It names the engine code that was
   tested, the test receipts, and the build that came out of them. The build itself is in the project's public package
   registry (`ghcr.io/rexl3/updates`).
4. `tested-engine` compares the engine code of the merge with the record. Any difference fails it: a change after the
   tests, or another engine change that reached `main` first, means testing again.
5. After the merge, `rexl3-update.sh install main` installs that build. `rexl3-update.sh check` shows what is new, and
   `install latest` or `install v<X.Y.Z>` stays on releases. A build holds every model; users pick a version, never a
   model. The updater never stops a running server.

The record is written by the maintainers only. A pull request from outside that adds or edits anything under
`updates/` itself is refused.

### 11.2 What is tested

| What changed | Tests on a GB10 before the merge |
|---|---|
| Docs, tools | None |
| Server only | The gate without its two long-context stages, on one model |
| One model's own code | The full gate on that model |
| Code some models share | The full gate on those models, four at most, and a short check on every other model that can reach it |
| Code every model uses | The full gate on four representative models, a short check on the rest |
| A new model or a new pack | The full gate and the quality suite |

The full gate is the GB10 gate with exact output and the prefix cache checked at the profile's whole window. The short
check starts the model and checks prefill. The quality suite of a fix may finish after the merge; it finishes before
the next release. For a new model or pack it finishes before the merge. `updates/main.json` lists the quality runs that
are still open, and the update check holds a `release/` pull request until each has its report.

When more than four models share the changed code, the representative models among them come first, then one model of
each family not covered yet. A deprecated profile gets the short check and owes no quality suite (section 11.7).

Pull requests that build on each other are tested once, on the last of them, when they touch the same model.

### 11.3 New models

A new model is a pull request here from the start, open for anyone to try. Its description carries this notice until
the model is validated:

> This PR is experimental and may encounter bugs and or issues as it has not gone through our full validation suite.

To try it, build it yourself (`SOURCE_BUILD.md`):

```bash
git fetch origin pull/<number>/head && git checkout FETCH_HEAD
cargo build --release --locked -p gb-server --bin rexl3-serve
```

It merges only when it is fully validated. Until then it is in no build and no release, and `main` never waits for it.
Its sealed runtime tree joins `runtimes/` with the next release; until then users get it from the build.

### 11.4 Who merges

- Either maintainer merges an `engine/<topic>` pull request, their own included, once every required check passes. The
  other one reads it afterwards. A concern found then is fixed forward.
- An outside contributor's engine pull request is merged here, as theirs, once a maintainer has approved its exact head
  and added the record. It is no longer closed as imported.
- `release/v<X.Y.Z>` and `model/<model>` pull requests keep section 4: the other maintainer's approval of the exact
  head, and `local-validation`.
- "Maintainer" means the person. The agent rules in section 7 do not change: no agent approves or merges.

### 11.5 Releases

- A release takes `main` as it stands. What is unfinished is in a pull request, not on `main`, so nothing waits for it.
- A model whose results still stand is not tested or sealed again. Owed checks (section 11.2) finish first.
- The notes come from the fragments of what merged. One pull request, reviewed under section 4, then the cut
  (`docs/RELEASING.md`).
- A release or a build is never pulled. A problem is fixed with the next one.

### 11.6 Security fixes

A security fix stays private until its pull request opens and merges, together, with its tested build ready
(`SECURITY.md`).

### 11.7 How a profile leaves

A profile is announced, kept through a notice period, then left out of new builds. Its last release stays installable
and its weights stay online. The tools for this section come with v0.1.7, so no profile leaves before the release after
it.

| State | In new builds | Tests on each update | Fixes |
|---|---|---|---|
| Active | Yes | Section 11.2 | All |
| Deprecated: listed in `updates/leaving.json` | Yes, with a date and a named replacement | The short check; the full gate only when its own code or settings change; no quality suite | Wrong output, crashes, security |
| Retired: its entry there has the day it `left` | No | None | None, security included |

1. **Propose.** Either maintainer opens a public issue with the reason, the replacement, the last release and the end
   date.
2. **Listen.** The issue stays open for a week, so people who use the profile can object.
3. **Agree.** Both maintainers say yes in the issue.
4. **Announce.** On one day the profile gets its entry in `updates/leaving.json` and a mark in the model table, and its
   Hugging Face card names the replacement (`new_version`). Release notes list it under "Leaving" until it is gone.
5. **Wait.** The notice period is at least one release and at least 30 days, whichever ends later.
6. **Make its last release.** The last version that holds the profile must be a release, because the updater cannot
   install an older build of `main`.
7. **Retire.** The pull request of the next build fills in `last_release` and `left`, and its build has the profile no
   more. `tested-engine` refuses a build that loses a profile in any other way.
8. **Clean up.** Its examples, recipes and test copies go. Its engine code goes in a pull request of its own, once no
   other profile uses it.

Until step 7, taking the profile off the list undoes everything. After that it comes back the way a new model does
(section 11.3).

One of these reasons is enough:

- A replacement covers the same use (machines, context length, memory) and has passed the same tests.
- The profile cannot be made correct, or its licence or source is gone.
- It costs test time, and nobody objects while the issue is open.

Low downloads alone do not count. If nothing replaces the profile, the notice says so.

Special cases:

- **Urgent removal.** A security problem, wrong output that cannot be fixed or a licence problem can skip the notice
  period. The entry says why under `urgent`, and so do the release notes.
- **Same name, new pack.** A better pack may keep the name if it needs no more memory or machines and offers at least
  the same context length. Otherwise it gets a new name and the old one is deprecated. A retired name is never given to
  something else.
- **One profile of a model that stays.** Removing it changes the model's sealed files, so it happens in an update that
  tests that model anyway. If it is the default, the same notice names the new default.
- **A profile that shared code is tested on.** Another one takes its place first.

Three things stay for good: installed versions keep working, the weights stay on Hugging Face while an installable
release names them, and the sealed records under `runtimes/` stay as they are.

Every notice names the profile and its runtime id, the reason, the last release and the end date. For the replacement
it gives the runtime id, profile name, port, download size and the model name for requests. The fields of an entry are
described in `tools/check_update.py`.
