# Notice: test data taken from mistralai/NemoChonk-Nano-95B-A7B-Preview and mistralai/NemoChonk-Flash-422B-A24B-Preview

Two data files in this directory are taken from model repositories. The first is
[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) at revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`; the second is
[`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) at revision
`5941d164`. Both are released by Mistral under the Mistral 5 Ecosystem
Open-Weight License, a modified MIT licence: it permits copying and distribution of the model's files, configuration files
included, provided its notice travels with them, and it requires a separate commercial licence for model-as-a-service
businesses and for groups above a revenue threshold before they use the model. A verbatim copy of the repositories'
`LICENSE.md` (the same file in both) is `LICENSE.mistral-5-ecosystem.md` in this directory (SHA-256
`6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b`).

The files keep that licence, not this repository's. No model weights are in this directory.

| File | Taken from | What was changed |
|---|---|---|
| `params.json` | `params.json` of the repository at the revision above (SHA-256 `71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297`) | Nothing: the file is the repository's own. |
| `params_flash.json` | `params.json` of the Flash repository at the revision above (SHA-256 `3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65`) | Nothing but its name: the file is the repository's own. |
| `config.json` | Not taken from the repository: written for this project (the architecture and model type a pack's `config.json` names). | - |
