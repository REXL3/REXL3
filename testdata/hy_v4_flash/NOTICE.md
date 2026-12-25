# Notice: test data derived from tencent/Hy4-flash and tencent/Hy4.1-flash

The five data files in this directory come from two model repositories released by Tencent under the
**Tencent Hy License, Version 1.0** (<https://huggingface.co/tencent/Hy4-flash/blob/main/LICENSE>):
`config.json`, `chat_template.jinja`, `generation_config.json` and `source_tensors.tsv` from
[`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) at revision
`d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959`, and `config_hy41.json` from
[`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash) at revision
`0db369642c550cab91645d0c4a6bc1739da2ac0c`. A verbatim copy of that licence is
`LICENSE.tencent-hy-1.0.txt` in this directory (SHA-256
`52755a6786f2f4b83b48cd7246aa9e34f7aac98563e4e60808ab02390799fdbd`, the `LICENSE` file of
`tencent/Hy4-flash` at revision `d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959`).

These files are not under REXL3's AGPL-3.0-only licence. They stay under the Tencent Hy License,
Version 1.0, including its additional commercial terms (Section 10). No model weights are in this
repository.

| File | Taken from | What was changed |
|---|---|---|
| `config.json` | `config.json` of `tencent/Hy4-flash` at revision `d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959` | Nothing: the file as published. |
| `generation_config.json` | `generation_config.json` of `tencent/Hy4-flash` at the same revision | Nothing: the file as published. |
| `chat_template.jinja` | `chat_template.jinja` of `tencent/Hy4-flash` at the same revision | Nothing: the file as published. |
| `config_hy41.json` | `config.json` of `tencent/Hy4.1-flash` at revision `0db369642c550cab91645d0c4a6bc1739da2ac0c` | Nothing in the content: the unchanged upstream `config.json`, renamed to `config_hy41.json`. |
| `source_tensors.tsv` | The safetensors headers of the 148 weight shards of `tencent/Hy4-flash` at revision `d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959` | A compact manifest derived from the upstream safetensors header index: tensor names, dtypes and shapes only, with per-layer names folded into one `{L}` pattern and a layer list. No tensor data. |

The derived file states its source and revision in its own header. It was derived by the REXL3
contributors on 2026-11-18 as described above.
