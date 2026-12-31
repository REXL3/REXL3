# Qualification

Every runtime in a release is qualified on the hardware it ships for, with the exact binary, profile and model files the
release contains, before it is sealed. This page lists what each profile must prove and how the proof is recorded.
Reading a receipt explains how to read and check the records yourself.

## Two kinds of evidence

| Evidence | When | What it covers |
| --- | --- | --- |
| The pull-request gate receipt | Before a change to the engine merges | The change builds, the CUDA and unit tests pass, and one reference profile still meets its baseline (speed, exactness, prefix cache) on a GB10 |
| The release qualification receipt | Before a runtime is sealed into a release | Every gate below, on the released binary, with the released profile and model files |

A release never relies on the pull-request receipts. Every required gate is measured again on each new release binary.

## What every released profile must prove

The qualification receipt holds nine gates. Each gate is a list of named cases. A gate passes only when every case
passed: no case failed, none was skipped, and there was at least one. A missing file, a count that does not add up or a
case marked as not run fails the gate.

| Gate | What it proves |
| --- | --- |
| `doctor` | The host checks pass for this runtime on the qualification machine, and every check `doctor` reports is present |
| `lifecycle` | The runtime booted twice with the exact command line and environment it ships, was ready each time, served a request, stopped cleanly on `SIGTERM` and left nothing running. The boot time is recorded |
| `capability` | Each capability the profile declares works, and each one it does not declare is refused cleanly. Text, streaming and the prefix cache are required for every profile. Reasoning and tools add their own cases. Audio, video and constrained JSON can only be declared off, and are checked as refusals. A request over the window is refused, and the server answers normally after a refusal |
| `vision` | A profile with images on answers real image questions correctly. A profile with images off refuses a valid image with an HTTP 4xx and stays healthy |
| `context` | Retrieval through the window: a needle at 10%, 50% and 90% depth, and three needles at 33%, 66% and 90%, at each of 128K, 256K, 512K and 1M tokens that fits the window, and at the window itself. |
| `exactness` | Drafted output equals serial output for every case, and speculation really ran (accepted draft tokens were counted). Seeded replies equal a pinned set byte for byte. Cached output equals output with the cache off. Chunked prefill equals whole prefill |
| `prefix_cache` | The same request sent cold and then again with its prefix cached gives the same output |
| `performance` | Over several independent runs, the median of each speed metric the recipe pins (decode speed, and prefill speed at half and full window, at least) is at or above its floor, within the recipe's tolerance (5% when it names none) |
| `quality` | The Q200 suite, run on this exact pack: accuracy in each task family is at or above the runtime's floor |

Each case is tied to the files it was computed from by their SHA-256, and those files are sealed into the evidence
archive.

### Speed floors

A runtime's speed floors are set from measured runs of that runtime on the qualification hardware. The performance gate
does not prove a speed; it proves the released build did not fall below the recorded floor. Measured speed for each
profile, with its method, is in each release's notes.

### The quality bar

Q200 is a fixed set of prompts across task families (math, code, instruction following, hard reasoning, and tool
calls). The quality gate compares each family's accuracy with a floor it is given when it runs: one bar for every
family (`--min-accuracy-pct`, required, no default) and, optionally, per-family floors (`--category-min NAME=PCT`,
repeatable) that replace the bar for those families (`tools/release_qualification/receipts.py`, `quality_cases`).
Each case records the floor it was held to. A family passes only when its lane completed, it has no ungraded rows and
no grader errors, and its accuracy is at or above its floor; a missing or incomplete family fails whatever its score.

The gate does not compute the floors: the maintainers supply the bar and any per-family floors for each runtime when
they qualify it.

## Identity: what binds the evidence to the release

Every receipt and every gate summary repeats the same identity fields:

- `engine_commit` and `engine_tree`: the source the binary was built from;
- `binary_sha256`: the bytes of the installed `rexl3-serve`;
- `profile_sha256`, `model_lock_sha256`, `release_lock_sha256`: the bytes of the runtime's files;
- `effective_profile_digest`: a hash of the command line and environment the launcher actually started, observed on
  the running process, so a test command line cannot stand in for the shipped one;
- `effective_max_context`, `capabilities`, `topology` (one rank or two).

A receipt whose identity differs from the runtime being sealed is refused.

## Sealing and approval

When every gate passes, the runtime is sealed: its files are packed into the bundle, and an approval record is written
that binds, by SHA-256:

- the bundle archive and each of its files;
- the engine binaries;
- the runtime's source archive and the engine's corresponding source archive;
- the evidence archive, which holds every receipt and the files each case was computed from;
- the runtime template the launcher was built from;
- each profile's identity and the path and hash of its qualification receipt.

A maintainer approves it. A release is immutable once published: a fix is a new version.

## Two-node profiles

A two-node profile is qualified on two machines with the same gates. Its exactness gate compares the group's output with
the single-machine engine. Its topology field is `{"ranks": 2}`.

## Other architectures

Releases are qualified on the GB10 alone. No runtime in a release has a receipt from another GPU.

A receipt from other hardware has its own form, `REXL3-GATE v2`. It holds the fields of the GB10 receipt and three more:
`class` (the hardware class, for example `sm86-24g-discrete`), `arch` (the CUDA architecture the binary was built for)
and `choice` (the profile). It runs the same build gate and baseline gate. It is extra evidence that a profile works on
that class: it is never required, and it never replaces the GB10 receipt or a release gate. Only a maintainer records
one today.
