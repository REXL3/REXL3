# Hardware classes

> **Skeleton.** The class registry and the receipt format exist in the development repository today; the public
> registry file, the `submitter` receipt role and the community gate described here are *to be written*. This page
> fixes their shape for review.

A hardware class names a kind of GPU machine that results can be compared across: the GPU architecture and how much
memory the model can use. Every receipt (a gate run's summary) names its class, so a result from one class is never
read as a result for another.

## 1. The registry

One JSON file lists the classes. CI always reads it from the protected base, never from the pull request being checked.

```json
{
  "schema": "rexl3.hardware-classes.v1",
  "reference": "sm121-128g-unified",
  "classes": {
    "sm121-128g-unified": {"arch": "sm_121", "memory": "unified", "notes": "NVIDIA GB10 (DGX Spark). The reference class."},
    "sm86-24g-discrete": {"arch": "sm_86", "memory": "discrete", "notes": "GeForce RTX 3090 class, 24 GiB."}
  }
}
```

| Field | Meaning |
|---|---|
| class id | `sm<NN>-<memory GiB>g-<unified or discrete>`, lowercase |
| `arch` | the CUDA architecture the engine is built for (`sm_<NN>`) |
| `memory` | `unified` (CPU and GPU share memory) or `discrete` |
| `notes` | the products the class covers, in plain words |

The reference class is the hardware every supported profile is qualified on. A profile for another class says so in its
recipe.

## 2. Adding a class

Open a pull request that adds one entry, with a link to the product's specification and, if you have one, a receipt
from that hardware. *To be written:* the public location of the registry file and its check.

## 3. Receipts from your hardware

*To be written with the community gate.* The shape decided so far:

- a receipt from an outside contributor carries `submitter: <GitHub login>`; it is community evidence only, raises a
  pull request's review priority and feeds a compatibility table labelled community-reported, and never satisfies a
  required check for a supported profile, a speed floor, a model card or a release gate;
- the community gate derives its prompts and seeds from the pull request's head commit, so a result cannot be copied
  from another run, and a maintainer run of the same head exposes a mismatch;
- receipts without code arrive through an issue form, are validated by a workflow, and are added to the table in
  batches;
- receipts for runs across several machines are not designed yet.
