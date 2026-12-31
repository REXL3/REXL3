# Notice: test data taken from the OpenBMB MiniCPM5 repository

Files in this directory are taken from, or read out of, `openbmb/MiniCPM5-15B-A2.5B` on Hugging Face at revision
`060a32668a2363f99451509bac436c103e7c5268`. OpenBMB releases it under the Apache License 2.0 (the `license` field of its model card; the
repository has no licence file). A copy of the licence is `LICENSE.apache-2.0` in this directory.

The files keep that licence, not this repository's. No model weights are in this directory.

| File | Taken from | What was changed |
|---|---|---|
| `config.json` | The same file | A `quantization_config` block was added, as a quantized pack has it |
| `chat_template.jinja` | The same file | Blanks at the ends of lines were removed |
| `chat_template_cases.json` | `chat_template.jinja`, unchanged, with 17 conversations of our own | Rendered with Jinja2 3.1.6 in the environment `transformers` uses |
| `tensor_inventory.tsv` | The tensor names, types and shapes in the headers of the safetensors files | Written as a table |
