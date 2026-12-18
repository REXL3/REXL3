# Contributing a model family

> **Skeleton.** This page sets out the shape of the family contribution process so contributors and maintainers can
> review it before it is complete. Sections marked *To be written* depend on the conformance kit, which does not exist
> yet. Until then, a family port follows `CONTRIBUTING.md` section 10 and the maintainers' review.

A model family is the engine code that runs one architecture: its configuration, weights layout, forward pass, cache
plan and any kernels only it uses. This page is for contributors who want REXL3 to serve an architecture it does not
serve yet.

## 1. What "merged" means for a family

A contributed family lands as **experimental**. It is not a supported profile:

- its code lives under `crates/model/src/families/<name>/`, behind the family seam, and registers itself the same way
  the existing families do;
- any new GPU kernel goes in a **new** file under `crates/cuda/csrc/` that only this family uses; editing an existing
  kernel file is a shared-engine change and takes the full review and GPU budget (`CONTRIBUTING.md` section 10.3);
- its launch recipe lives under the top-level `experimental/` folder, never under `runtimes/`, which holds sealed and
  qualified trees only;
- it is left out of the release manifest, the qualification gates, the quality set and every speed floor;
- it starts only with an explicit opt-in switch, and the server banner and `doctor` say it is experimental;
- it names a community maintainer for its directory, and it is removed, with notice, after two releases of not
  building.

Promotion to a supported profile is the maintainers' existing qualification process, on their schedule.

## 2. Before you start

- Open an issue naming the architecture, the model card and its licence, and the sizes you can test. A model whose
  weights you cannot share still works: the tests in section 4 use toy weights.
- Read `CONTRIBUTING.md` sections 8 and 10: the contributor licence agreement, the no-ported-code attestation, and how
  a pull request is checked and imported.
- One pull request per family. Changes to shared engine code (anything outside the family directory and its new
  kernel files) go in their own pull request first.

## 3. The family seam checklist

*To be written with the conformance kit.* It will list every hook a family implements (configuration parsing, the
tensor inventory, the memory plan, the forward pass, speculative decoding, the prefix cache, vision where the model has
it), each as a test that fails until the hook is in place.

## 4. Proving it works

| Evidence | Where it runs | Status |
|---|---|---|
| Builds, `fmt`, `clippy`, CPU workspace tests | CI layer 2 on every push | available |
| Toy-weight conformance tests per architecture component, against seeded fixtures | CI layer 2 | *to be written* |
| Reference comparison against the model's own implementation, with a pinned environment and dump scripts that take a model path | your machine | *to be written* |
| A GPU receipt for your hardware class (`docs/HARDWARE_CLASSES.md`) | your GPU | *to be written*; community receipts are evidence, never a pass |

Always validate at the profile's full context window, with speculative decoding and the prefix cache on
(`AGENTS.md` section 3).

## 5. After review

A maintainer imports the pull request into the development repository with your credit, runs one family gate on our
hardware when they choose to (`CONTRIBUTING.md` section 10.3), and closes your pull request as imported. The family
appears on `main` here with the next engine source update.

## 6. Multi-node families

Ports that span several machines are accepted as experimental on single-machine evidence; the maintainers qualify the
multi-machine part. A community receipt format for multi-machine runs is not designed yet.
