# Contributing

This page summarises how a change to REXL3 is verified before it lands, and what makes a contribution easy to accept.
`CONTRIBUTING.md` at the repository root is the binding text; where this page and that file differ, the file wins.

## How a change is verified

Every change lands through a pull request that a maintainer reviews. Nothing is pushed to `main` directly.

| Step | What it checks |
| --- | --- |
| Title and type | One purpose per pull request, titled `TYPE: Past-tense summary`, where the type is one of `FIX`, `FEAT`, `BUILD`, `CI`, `TEST`, `BUMP` or `DOCS`. Some types may touch only certain paths (a `DOCS` change touches only documentation) |
| CPU gate | Formatting, the CPU test suites, whitespace and repository hygiene; CI also checks documentation links and the flag and environment-variable registry |
| GB10 build gate | On a GB10 machine: the release build and the CUDA test suites, on the exact commit submitted |
| GB10 baseline gate | One reference profile booted from that build and taken through boot, speculation, tools, edge cases, the prefix cache, vision, needle retrieval at half and full window, and speed against its floors |
| Receipt | A `FIX`, `FEAT`, `BUILD`, `BUMP` or `TEST` change carries the receipt of those two gates in its description. A change that provably cannot alter the binary or the served contract carries a shorter scope block instead. `DOCS` and `CI` changes need neither |
| Review | A maintainer reads the change and its evidence, and merges it |

Reading a receipt shows the receipt block field by field.

## Rules a change must keep

- **Exactness.** Drafted output equals serial output. Cached equals cold. A new kernel has a test that its output rows
  do not depend on batch composition, and a comparison against a reference with stated tolerances.
- **Memory.** The memory plan equals what is allocated, and admission refuses what does not fit; it never degrades
  silently.
- **Tests with code.** A fix or feature ships with at least one test that fails without it. A test or gate is never
  weakened in the same change as the code it guards.
- **Flags.** Every flag and environment variable is registered, validated and documented. No duplicates, no no-ops, no
  value equal to the default.
- **Always on.** Speculative decoding and the prefix cache are always on. Vision is on unless it is proven not to fit.
- **Evidence, not claims.** An exit code of 0 is not a pass: show that the checks ran and what they found. Every speed
  figure carries its method: the command, the commit, the data and the number of runs.
- **Licences.** REXL3 is AGPL-3.0-only, and contributions are accepted under the same licence. Only MIT, Apache-2.0,
  BSD-3-Clause and OpenMDW-1.1 code may be ported or re-expressed, with attribution in `THIRD_PARTY_NOTICES.md`.
- **No secrets** in commits, descriptions or documents.

## What a good report or proposal contains

For a problem:

1. The release tag, the bundle asset name and its SHA-256, and the profile.
2. The server's start line (`./launch.sh logs --lines 1000 --no-follow | grep 'rexl3 event=start'`).
3. The command, its exit code and the refusal line.
4. The output of `./launch.sh diagnostics`, after you have read it.
5. What you expected, what happened, and the steps to repeat it.
6. What you could and could not check on your machine.

For a fix or an improvement: a pull request against `main`, and measured evidence from before and after on your own
hardware, at the profile's full context window, with the method of every figure.

Report a security problem privately, as the repository's security policy says, never in a public issue.

Anyone may open an issue or a pull request on the public repository. Section 10 of `CONTRIBUTING.md` there has the
rules. In short:

- **Issues** use one of three forms: a bug report, a tester's report, or a finding with its evidence.
- **Pull requests** come from a branch `engine/<topic>`, serve one purpose and fill in the template. Engine source and
  other changes go in separate pull requests.
- **Contributor licence agreement.** You sign it once, through the bot's comment on your first pull request. A pull
  request merges only after that.
- **Large changes start with an issue:** more than 400 changed lines or 20 files.
- **Checks.** A build and the CPU tests run on GitHub's machines. A maintainer runs the GPU tests after reading the
  change.
