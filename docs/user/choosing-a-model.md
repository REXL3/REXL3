# Choosing a model and profile

A **runtime** is one model, packed and sealed for REXL3. A runtime offers one or more **profiles**: approved ways to run
it, each with a fixed context window, number of slots, topology (one node or two) and serving flags. You pick a runtime,
then a profile. You do not edit a profile's flags.

The models reference page lists every runtime and profile with its window, slots, speculation, image input, default
reasoning, download size and port. It is generated from the runtime trees, and the same data is in `models.json` beside
it.

The reference page belongs to the version of this guide you are reading. For a release it lists what that release's
source holds; for the main branch it can include profiles that are not released yet. The notes of each release are the
record of what it shipped.

## 1. One node or two

| You have | Choose |
| --- | --- |
| One GB10 | A profile with one node. Every runtime has at least one, except the two-node runtimes |
| Two GB10s with a direct network link | A two-node profile, for a larger window or a model that needs both machines' memory |

A two-node profile needs a site file that names both machines, the model staged on both, and the same driver and
package versions on both. See the two-node setup page before you choose one.

## 2. Context window

The window is the most tokens a request may use: prompt, thinking and answer together. Profiles offer 262,144,
524,288 or 1,048,576 tokens.

- Pick the smallest window that fits your longest conversation. A request that does not fit is refused with
  `context_length_exceeded`; it is never truncated.
- A long prompt is read in full before the first token, so the first token of a very long prompt takes a long time.
  The prefix cache makes a follow-up turn that repeats the same beginning much cheaper.
- `/v1/models` reports the effective window (`max_model_len`) of the running server.

## 3. Image input

The reference page's `Images` column says whether a profile accepts images. A profile without images refuses image
parts. Images are sent inline as base64 data URIs. No profile accepts video or audio.

## 4. Thinking

Most runtimes reason ("think") before they answer, and return the thinking in `reasoning_content`, separate from the
answer. What a request gets when it names no thinking control depends on the profile:

| `Default reasoning` on the reference page | A request that names neither `enable_thinking` nor `reasoning_effort` |
| --- | --- |
| `off` | Does not think, unless the model's chat template always thinks |
| `template` | Thinks as the model's chat template does by default |
| `effort:<level>` | Thinks at that effort level |

Thinking uses tokens from `max_tokens` and from the window, and takes time before the answer starts. If you want
short, fast answers, prefer a profile whose default is `off`, or turn thinking off per request where the model allows
it. The API reference's reasoning page lists the controls and levels of each model.

## 5. Slots and concurrency

A profile runs a fixed number of slots: requests processed at the same time. Requests beyond the slots wait in a queue.
More slots does not make one answer faster; they share the GPU.

## 6. Disk and memory

- **Disk:** the reference page gives each profile's download size, the sum of the files its lock pins. You need that
  much free space under the state directory, plus a 1 GiB reserve. `./launch.sh doctor` reports the size and the free
  space before you download.
- **Memory:** each profile is sized to the memory of one GB10 (or two, for a two-node profile). Do not run another
  large workload on the same machine. A profile's slots and window are fixed because they were qualified at that size.

## 7. The pack's licence

The model weights are not part of REXL3 and keep their own licence. The reference page's "Model packs" table gives the
licence text each runtime's `model.lock.json` records. Where it points to the upstream model card, read that card
before you redistribute the weights or use them commercially. REXL3 itself is AGPL-3.0-only.

## 8. Speed

Measured speed depends on the model, the profile, the prompt and the machine. Each release's notes and the pack sheet of
each model give the figures measured for that release, with the method behind each one. This page gives none, because a
figure without its method and release is not a fair guide.

## Quick decision table

| If you need | Look for |
| --- | --- |
| The smallest download on one GB10 | The smallest `Download` on the reference page among one-node profiles |
| Images | `Images: yes` |
| A window above 262,144 tokens | A 524,288 or 1,048,576 window: one node for some models, two nodes for others |
| Short answers without thinking by default | `Default reasoning: off`, and a model whose template does not always think |
| Several users at once | More slots |
| Weights you may redistribute | The pack licence, read in full |

Then follow the quick start with that runtime's assets and, if it is not the default, `--profile <name>`.
